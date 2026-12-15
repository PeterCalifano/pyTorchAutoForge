"""Show the progress of a training run on standard output.

``TrainingConsole`` writes a header when the run starts, one line when a stage starts, one
summary line per epoch and one final line with the outcome. In ``ConsoleMode.LIVE`` a
transient progress bar follows the batches of each training and validation phase. The bar
uses ``tqdm``, which Optuna installs, and this module imports it only for that mode.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import astuple, dataclass
from enum import Enum
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from pyTorchAutoForge.optimization.training.step_protocols import BatchProgress, TrainingPhase

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.training_plan import RunResult


class ConsoleMode(Enum):
    """Choose what a training run writes to standard output.

    Attributes:
        AUTO: ``LIVE`` when standard output is a terminal and the run is on the main
            thread, ``PLAIN`` otherwise, as for a log file or a parallel Optuna trial.
        LIVE: Progress bars and colored summary lines. Set the ``NO_COLOR`` environment
            variable to remove the colors.
        PLAIN: Summary lines without progress bars or ANSI escape codes.
        QUIET: No output.

    Example:
        >>> ConsoleMode("plain") is ConsoleMode.PLAIN
        True
    """

    AUTO = "auto"
    LIVE = "live"
    PLAIN = "plain"
    QUIET = "quiet"


class _Ansi(Enum):
    """SGR parameters of the ANSI escape codes used in LIVE mode."""

    BOLD = "1"
    DIM = "2"
    RED = "31"
    GREEN = "32"
    YELLOW = "33"
    BLUE = "34"
    CYAN = "36"
    BOLD_GREEN = "1;32"


@dataclass(frozen=True)
class _Symbols:
    """Characters of the console lines and of the progress bar."""

    separator: str
    best: str
    done: str
    failed: str
    branch: str
    times: str
    bar: str


# Use the ASCII set when the stream encoding cannot hold the box-drawing characters, as
# for a redirected Windows stream in a legacy code page.
_UNICODE_SYMBOLS = _Symbols("│", "★", "✔", "✘", "└", "×", "─━")
_ASCII_SYMBOLS = _Symbols("|", "*", "OK", "X", "`-", "x", "-=")

# The bar formats read the running loss through the extra field that _PhaseBar adds. A
# phase of unknown length shows a count in place of the bar.
_BAR_FORMAT = "{desc} {bar} {n_fmt}/{total_fmt} batches {elapsed}<{remaining}{loss}"
_COUNT_FORMAT = "{desc} {n_fmt} batches {elapsed}{loss}"

# Score names published by TrainingPlanRunner for the default selection rules.
_TRAINING_LOSS = "train/loss"
_VALIDATION_LOSS = "valid/loss"
_VALIDATION_PREFIX = "valid/"
_CUSTOM_WITH_VALIDATION = "custom_with_validation"
_CUSTOM_TRAINING = "custom_training"


class TrainingConsole:
    """Report a training run on standard output.

    Call ``start_run`` before the run, ``start_stage`` when each stage starts and
    ``finish_epoch`` with the payload of each ``epoch_finished`` journal event. End with
    ``finish_run`` or ``stop_run``. Pass ``on_batch_end`` and ``on_step_end`` to
    ``TrainingEngine`` for the progress bar and the update counter.
    ``ModelTrainingManager`` makes these calls for its ``console`` setting.

    Args:
        mode: Output mode. ``start_run`` resolves ``ConsoleMode.AUTO``.
        log_every_n_steps: In ``PLAIN`` mode, write a line every this many optimizer
            updates. Zero writes none.
        stream: Text stream for the output. ``None`` uses ``sys.stdout`` as it is when
            the run starts.

    Raises:
        TypeError: If ``mode`` is not a ``ConsoleMode``.
        ValueError: If ``log_every_n_steps`` is not a nonnegative integer.

    Example:
        >>> import io
        >>> stream = io.StringIO()
        >>> console = TrainingConsole(ConsoleMode.PLAIN, stream=stream)
        >>> console.start_run(title="line", device="cpu", stages=1, epochs=2, run_dir=Path("runs"))
        >>> console.start_stage(name="fit", trainable_parameters=2, optimizer="SGD",
        ...                     learning_rate=0.1, loss="MSELoss")
        >>> print(stream.getvalue(), end="")
        PTAF training  line  │  cpu  │  2 trainable parameters  │  1 stage, 2 epochs
        run folder runs
        stage fit  MSELoss, SGD, lr 1.0e-01
    """

    def __init__(
        self,
        mode: ConsoleMode = ConsoleMode.AUTO,
        *,
        log_every_n_steps: int = 0,
        stream: TextIO | None = None,
    ) -> None:
        """Keep the settings. The stream and the mode are resolved by ``start_run``."""
        if not isinstance(mode, ConsoleMode):
            raise TypeError("Use a ConsoleMode member for mode.")
        if type(log_every_n_steps) is not int or log_every_n_steps < 0:
            raise ValueError("log_every_n_steps must be a nonnegative integer.")
        self.mode = mode
        self.log_every_n_steps = log_every_n_steps
        self._stream = stream

        # Output settings. start_run sets them in the thread that runs the training.
        self._active: ConsoleMode | None = None
        self._out: TextIO = sys.stdout
        self._colors = False
        self._symbols = _UNICODE_SYMBOLS

        # Run description. The header waits for the first stage and its trainable layers.
        self._header: tuple[str, str, int, Path] | None = None
        self._started_at = 0.0
        self._total_epochs = 0

        # Position in the run, kept also in QUIET mode.
        self._stage_name = ""
        self._completed_epochs = 0
        self._trained_this_epoch = False
        self._score_name: str | None = None

        # Open tqdm bar of the current phase. tqdm has no type information.
        self._bar: Any = None

    def start_run(
        self, *, title: str, device: str, stages: int, epochs: int, run_dir: Path
    ) -> None:
        """Choose the output mode, start the clock and keep the header for the first stage.

        Args:
            title: Name of the run, such as the model name.
            device: Device of the model.
            stages: Number of stages in the plan.
            epochs: Epoch budget of the whole plan.
            run_dir: Folder of the run.
        """
        # Resolve the stream and the mode in the thread that runs the training.
        self._out = self._stream if self._stream is not None else sys.stdout
        self._active = _Resolve_mode(self.mode, self._out)
        self._symbols = _Symbols_for(self._out)

        # Follow https://no-color.org: a nonempty NO_COLOR turns the colors off.
        self._colors = self._active is ConsoleMode.LIVE and not os.environ.get("NO_COLOR")
        if self._colors and sys.platform == "win32":
            _Enable_windows_ansi()

        self._header = (title, device, stages, run_dir)
        self._started_at = time.monotonic()
        self._total_epochs = epochs

    def start_stage(
        self,
        *,
        name: str,
        trainable_parameters: int,
        optimizer: str,
        learning_rate: float | None = None,
        loss: str | None = None,
        completed_epochs: int = 0,
    ) -> None:
        """Write the run header before the first stage, then one line for the stage.

        Args:
            name: Stage name.
            trainable_parameters: Parameters with ``requires_grad`` in the stage model.
                The header shows the number of the first stage.
            optimizer: Class name of the optimizer.
            learning_rate: Learning rate of the first parameter group.
            loss: Name of the loss, when known.
            completed_epochs: Global epochs completed before the stage.
        """
        self._stage_name = name
        self._completed_epochs = completed_epochs
        if self._active in (None, ConsoleMode.QUIET):
            return

        # Write the header once, with the trainable parameters of the first stage.
        if self._header is not None:
            self._write_header(trainable_parameters)
            self._header = None

        # List the settings that are known, in a fixed order.
        rate_ = f"lr {learning_rate:.1e}" if learning_rate is not None else None
        details_ = ", ".join(part_ for part_ in (loss, optimizer, rate_) if part_)
        self._write(f"{self._dim('stage')} {self._paint(name, _Ansi.BOLD)}  {details_}")

    def on_batch_end(self, progress: BatchProgress) -> None:
        """Advance the progress bar of the current phase in ``LIVE`` mode.

        Args:
            progress: Position and loss sums of the phase after one batch.
        """
        if self._active is not ConsoleMode.LIVE:
            return

        # The first batch of a phase replaces the bar of the previous phase.
        first_batch_ = progress.batches_done == 1
        if first_batch_:
            self._close_bar()
            self._bar = self._open_bar(progress)
        if self._bar is None:
            return

        # The bar reads the running loss only when it redraws, at most every 0.1 s. Draw
        # the first batch at once, so that a slow phase does not show zero batches.
        self._bar.progress = progress
        self._bar.update(progress.batches_done - self._bar.n)
        if first_batch_:
            self._bar.refresh()

        # Clear the bar as soon as a phase of known length ends.
        total_ = progress.total_batches
        if total_ is not None and progress.batches_done >= total_:
            self._close_bar()

    def on_step_end(self, updates: int) -> None:
        """Write the update count every ``log_every_n_steps`` updates in ``PLAIN`` mode.

        Args:
            updates: Optimizer updates applied so far in the run.
        """
        every_ = self.log_every_n_steps
        if self._active is ConsoleMode.PLAIN and every_ and updates % every_ == 0:
            counted_ = _Count(updates, "optimizer update")
            self._write(f"{self._stage_name} {self._symbols.separator} {counted_}")

    def finish_epoch(self, summary: Mapping[str, Any]) -> None:
        """Clear the bar and write the summary line of a completed epoch.

        Args:
            summary: Payload of the ``epoch_finished`` journal event.
        """
        # Number the next bars after this epoch.
        epoch_ = int(summary["global_epoch"])
        self._completed_epochs = epoch_
        self._trained_this_epoch = False
        self._score_name = summary.get("score_name")
        if self._active in (None, ConsoleMode.QUIET):
            return

        self._close_bar()
        self._write(self._epoch_line(summary))

        # Show how the loss terms add up to the training loss.
        terms_ = summary.get("train_loss_terms") or {}
        if len(terms_) > 1:
            self._write(self._terms_line(epoch_, terms_))

    def finish_run(self, result: RunResult) -> None:
        """Clear the bar and write the duration, the best score and the saved model.

        Args:
            result: Result returned by ``TrainingPlanRunner.run``.
        """
        self._close_bar()
        if self._active in (None, ConsoleMode.QUIET):
            return

        # Report the best score of the final stage under the name of its quantity.
        parts_ = [f"{self._symbols.done} done in {time.monotonic() - self._started_at:.1f} s"]
        if result.best_score is not None and result.best_epoch is not None:
            score_name_ = result.history[-1].score_name if result.history else self._score_name
            parts_.append(
                f"best {_Score_label(score_name_)} {result.best_score:.4g} "
                f"at epoch {result.best_epoch}"
            )
        parts_.append(f"saved {result.model_path}")

        separator_ = f"  {self._symbols.separator}  "
        self._write(self._paint(separator_.join(parts_), _Ansi.GREEN))

    def stop_run(self, error: BaseException) -> None:
        """Clear the bar and report a failed or interrupted run. The caller re-raises.

        Args:
            error: Error that stopped the run. ``KeyboardInterrupt`` and other
                exceptions that are not an ``Exception`` count as an interruption.
        """
        self._close_bar()
        if self._active in (None, ConsoleMode.QUIET):
            return

        failed_ = self._symbols.failed
        if isinstance(error, Exception):
            text_ = f"{failed_} failed: {type(error).__name__}"
        else:
            text_ = f"{failed_} interrupted"
        self._write(self._paint(text_, _Ansi.RED))

    def _write_header(self, trainable_parameters: int) -> None:
        """Write the run description and the run folder."""
        assert self._header is not None
        title_, device_, stages_, run_dir_ = self._header
        epochs_ = self._total_epochs

        fields_ = [
            f"{self._paint('PTAF training', _Ansi.BOLD)}  {title_}",
            device_,
            _Count(trainable_parameters, "trainable parameter"),
            f"{_Count(stages_, 'stage')}, {_Count(epochs_, 'epoch')}",
        ]
        self._write(self._dim(f"  {self._symbols.separator}  ").join(fields_))
        self._write(f"{self._dim('run folder')} {run_dir_}")

    def _epoch_line(self, summary: Mapping[str, Any]) -> str:
        """Format the losses, the selection, the metrics, the rate and the time of an epoch."""
        score_name_ = summary.get("score_name")
        improved_ = bool(summary.get("improved"))
        marker_ = self._best_marker(summary)

        # The selection score names the phases that ran. Mark the score that selects.
        train_ = self._field("train", _Format_value(summary["train_loss"]), _Ansi.CYAN)
        fields_ = [self._epoch_label(int(summary["global_epoch"])), train_]
        if score_name_ == _TRAINING_LOSS:
            fields_[-1] += marker_

        # Color the validation loss by whether this epoch set a new best score.
        validated_ = score_name_ is not None and (
            score_name_.startswith(_VALIDATION_PREFIX) or score_name_ == _CUSTOM_WITH_VALIDATION
        )
        if validated_:
            color_ = _Ansi.BOLD_GREEN if improved_ else _Ansi.YELLOW
            fields_.append(self._field("valid", _Format_value(summary["validation_loss"]), color_))
            if score_name_ == _VALIDATION_LOSS:
                fields_[-1] += marker_

        # Add each validation metric, such as accuracy.
        metrics_: Mapping[str, Any] = summary.get("validation_metrics") or {}
        for name_, value_ in metrics_.items():
            fields_.append(self._field(name_, _Format_value(value_), _Ansi.BLUE))
            if score_name_ == f"{_VALIDATION_PREFIX}{name_}":
                fields_[-1] += marker_

        # A callback score has no logged quantity, so show it on its own.
        if score_name_ in (_CUSTOM_WITH_VALIDATION, _CUSTOM_TRAINING):
            fields_.append(self._field("score", _Format_value(summary.get("score")), None))
            fields_[-1] += marker_

        # End with the rate of the first parameter group and the epoch time.
        rates_ = summary.get("learning_rates") or []
        if rates_:
            fields_.append(self._field("lr", f"{rates_[0]:.1e}", None))
        fields_.append(f"{summary['seconds']:.2f} s")
        return self._dim(f" {self._symbols.separator} ").join(fields_)

    def _terms_line(self, epoch: int, terms: Mapping[str, Mapping[str, Any]]) -> str:
        """Write the training loss as the weighted sum of its terms, under the epoch line."""
        parts_: list[str] = []
        for name_, term_ in terms.items():
            coefficient_ = term_.get("coefficient")

            # A weight that changed during the epoch has no single value to show.
            if coefficient_ is None:
                value_ = _Format_value(term_.get("contribution"))
                parts_.append(f"{self._dim('weighted ' + name_)} {value_}")
            elif coefficient_ == 1:
                parts_.append(f"{self._dim(name_)} {_Format_value(term_.get('mean'))}")
            else:
                weight_ = f"{coefficient_:.4g} {self._symbols.times}"
                parts_.append(f"{weight_} {self._dim(name_)} {_Format_value(term_.get('mean'))}")

        # Start under the first separator of the epoch line.
        indent_ = " " * (len(self._epoch_label(epoch)) + 1)
        start_ = self._dim(f"{self._symbols.branch} train =")
        return f"{indent_}{start_} " + self._dim(" + ").join(parts_)

    def _best_marker(self, summary: Mapping[str, Any]) -> str:
        """Mark a new best score, or note that an earlier epoch keeps the best."""
        if summary.get("improved"):
            return " " + self._paint(f"{self._symbols.best} best", _Ansi.GREEN)
        if summary.get("best_score") is not None:
            return " " + self._dim("best kept")
        return ""

    def _epoch_label(self, epoch: int) -> str:
        """Number an epoch against the epoch budget of the run, with aligned widths."""
        width_ = len(str(self._total_epochs))
        return f"epoch {epoch:>{width_}}/{self._total_epochs}"

    def _field(self, label: str, value: str, color: _Ansi | None) -> str:
        """Join a dim label and its value."""
        shown_ = self._paint(value, color) if color is not None else value
        return f"{self._dim(label)} {shown_}"

    def _open_bar(self, progress: BatchProgress) -> Any:
        """Open a transient bar for the phase that starts with this batch."""
        # Validation follows its training epoch. An initial evaluation has none.
        training_ = progress.phase is TrainingPhase.TRAIN
        if training_:
            self._trained_this_epoch = True
        epoch_ = self._completed_epochs + (1 if self._trained_this_epoch else 0)
        label_ = "training" if training_ else "validating"
        separator_ = self._dim(self._symbols.separator)

        # Show a bar only for a known length. Otherwise count the batches.
        format_ = _BAR_FORMAT if progress.total_batches is not None else _COUNT_FORMAT
        bar_ = _Phase_bar_type()(
            total=progress.total_batches,
            desc=f"{self._epoch_label(epoch_)} {separator_} {label_}",
            leave=False,
            dynamic_ncols=True,
            ascii=self._symbols.bar,
            colour="cyan" if self._colors else None,
            mininterval=0.1,
            file=self._out,
            bar_format=format_,
        )
        bar_.loss_separator = separator_
        return bar_

    def _close_bar(self) -> None:
        """Remove the open bar from the terminal."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def _write(self, line: str) -> None:
        """Write one line above any open bar and flush it, so that a log file stays current."""
        if self._active is ConsoleMode.LIVE:
            _Phase_bar_type().write(line, file=self._out)
        else:
            self._out.write(line + "\n")
        self._out.flush()

    def _paint(self, text: str, style: _Ansi) -> str:
        """Wrap the text in an ANSI escape code when colors are on."""
        return f"\033[{style.value}m{text}\033[0m" if self._colors else text

    def _dim(self, text: str) -> str:
        """Show labels and separators dimmed."""
        return self._paint(text, _Ansi.DIM)


def _Resolve_mode(mode: ConsoleMode, stream: TextIO) -> ConsoleMode:
    """Choose LIVE for a terminal on the main thread and PLAIN otherwise."""
    if mode is not ConsoleMode.AUTO:
        return mode

    # Parallel Optuna trials run on worker threads, where several bars would overlap.
    if threading.current_thread() is not threading.main_thread():
        return ConsoleMode.PLAIN

    # A closed stream raises ValueError and is not a terminal.
    isatty_ = getattr(stream, "isatty", None)
    try:
        interactive_ = callable(isatty_) and bool(isatty_())
    except ValueError:
        interactive_ = False
    return ConsoleMode.LIVE if interactive_ else ConsoleMode.PLAIN


def _Symbols_for(stream: TextIO) -> _Symbols:
    """Use the box-drawing symbols when the stream can encode them, else ASCII."""
    # A stream without an encoding, such as io.StringIO, holds any text.
    encoding_ = getattr(stream, "encoding", None)
    if encoding_ is None:
        return _UNICODE_SYMBOLS

    try:
        "".join(astuple(_UNICODE_SYMBOLS)).encode(encoding_)
    except (UnicodeEncodeError, LookupError):
        return _ASCII_SYMBOLS
    return _UNICODE_SYMBOLS


def _Count(number: int, noun: str) -> str:
    """Write a count with thousands separators and the noun in the singular or the plural."""
    return f"{number:,} {noun}" if number == 1 else f"{number:,} {noun}s"


def _Format_value(value: object) -> str:
    """Show a number with four significant digits, or n/a when it is missing."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.4g}"
    return "n/a"


def _Score_label(score_name: str | None) -> str:
    """Name a selection score in words, such as valid, train or valid accuracy."""
    if score_name == _VALIDATION_LOSS:
        return "valid"
    if score_name == _TRAINING_LOSS:
        return "train"
    if score_name is not None and score_name.startswith(_VALIDATION_PREFIX):
        return f"valid {score_name.removeprefix(_VALIDATION_PREFIX)}"
    return "score"


@cache
def _Enable_windows_ansi() -> None:
    """Let the Windows console interpret ANSI codes, once per process."""
    import colorama

    # Releases before colorama 0.4.6 lack this function. Their consoles show plain codes.
    fix_console_ = getattr(colorama, "just_fix_windows_console", None)
    if fix_console_ is not None:
        fix_console_()


@cache
def _Phase_bar_type() -> type[Any]:
    """Return a tqdm bar class that adds the running loss to the bar format."""
    from tqdm.auto import tqdm

    class _PhaseBar(tqdm):
        """Read the running loss of the phase only when tqdm redraws the bar."""

        progress: BatchProgress | None = None
        loss_separator: str = _UNICODE_SYMBOLS.separator

        @property
        def format_dict(self) -> dict[str, Any]:
            """Add the field ``loss`` to the values of the bar format."""
            values_: dict[str, Any] = super().format_dict

            # tqdm ignores the bar format at width zero, which a terminal without a size
            # reports. An unknown width keeps the format with the default bar length.
            if values_.get("ncols") == 0:
                values_["ncols"] = None

            loss_ = self.progress.running_loss() if self.progress is not None else None
            values_["loss"] = "" if loss_ is None else f" {self.loss_separator} loss {loss_:.4g}"
            return values_

    return _PhaseBar
