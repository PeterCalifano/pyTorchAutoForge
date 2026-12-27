"""Exception annotations that preserve primary control-flow and training failures.

A cleanup step can fail while another exception is already propagating. The engine keeps the
first exception and records the cleanup failure on it as a note, so that no failure is lost.
"""

from typing import cast


def attach_cleanup_note(error: BaseException, message: str) -> None:
    """Record a cleanup failure on the exception that is already propagating.

    Args:
        error: The primary exception. It is re-raised unchanged by the caller.
        message: Text that describes the cleanup failure.
    """
    # Python 3.11 and later store the message in ``__notes__``, which tracebacks print.
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(message)
    else:
        # Python 3.10 has no notes. Append the message to a tuple attribute instead. The write
        # goes through ``__dict__``, so a custom ``__setattr__`` of the exception is not called.
        previous = cast(tuple[str, ...], getattr(error, "training_cleanup_errors", ()))
        error.__dict__["training_cleanup_errors"] = (*previous, message)
