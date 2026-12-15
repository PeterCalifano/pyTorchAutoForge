"""ONNX Runtime inference API.

Example:
    >>> import onnx
    >>> import torch
    >>> from pyTorchAutoForge.api.onnx import OnnxRuntimeApi
    >>> runtime_api = OnnxRuntimeApi(onnx_model=onnx.ModelProto())
    >>> # runtime_api.forward(model_inputs=torch.randn(1, 3))  # Requires valid ONNX graph.
"""

import os
import warnings
from dataclasses import dataclass
from typing import Any

import numpy
import onnx

from pyTorchAutoForge.api.runtime._inputs import _Bind_model_inputs, ModelInputs, _Source_cache_key

_UNSET_SOURCE = object()


@dataclass(frozen=True)
class SessionProviderInfo:
    """Read-only provider record of one cached ONNX Runtime session.

    Attributes:
        source_kind: ``"proto"`` (in-memory model) or ``"file"``.
        source: SHA-256 of the serialized proto, or the ONNX file path.
        requested_providers: Requested providers that were available, in the order
            passed to ONNX Runtime.
        providers: ``session.get_providers()`` of the created session.

    ``providers`` lists the providers ONNX Runtime registered for the session;
    it does not prove that every graph node runs on the first one (unsupported nodes
    may be placed on a later provider such as ``CPUExecutionProvider``).

    Example:
        >>> from dataclasses import asdict
        >>> info = SessionProviderInfo("file", "m.onnx", ("CPUExecutionProvider",),
        ...     ("CPUExecutionProvider",))
        >>> asdict(info)["providers"]
        ('CPUExecutionProvider',)
    """

    source_kind: str
    source: str
    requested_providers: tuple[str, ...]
    providers: tuple[str, ...]

# TODO use typing types instead of very long lists in signatures


class OnnxRuntimeApi:
    """Runtime helper for ONNX inference through ONNX Runtime.

    This class encapsulates ONNX Runtime provider selection, session creation,
    session caching, and input/output normalization.

    Notes:
        Source resolution order for :meth:`forward` is:
        1. Explicit ``onnx_model`` argument.
        2. Stored ``self.onnx_model``.
        3. Explicit ``onnx_filepath`` argument.
        4. Stored ``self.onnx_filepath``.
    """

    def __init__(self,
                 onnx_model: onnx.ModelProto | None = None,
                 onnx_filepath: str | None = None,
                 default_providers: list[str] | tuple[str, ...] | None = None,
                 ) -> None:
        """Initialize ONNX runtime API.

        Args:
            onnx_model: Optional in-memory ONNX model source.
            onnx_filepath: Optional path-based ONNX source.
            default_providers: Default execution providers order. If omitted,
                uses `["CPUExecutionProvider"]`.

        Notes:
            Session cache keys include source identity, providers, provider
            options, and session options signature.
        """
        self.onnx_model = onnx_model
        self.onnx_filepath = onnx_filepath
        self.default_providers = list(default_providers) if default_providers is not None else [
            "CPUExecutionProvider"
        ]
        self._session_cache: dict[tuple[Any, ...], Any] = {}
        self._session_meta: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _resolve_source_payload(self,
                                onnx_model: onnx.ModelProto | None = None,
                                onnx_filepath: str | None = None,
                                ) -> tuple[str, bytes | str]:
        """Resolve inference source payload in priority order.

        Priority:
            1. Explicit `onnx_model` argument.
            2. Stored `self.onnx_model`.
            3. Explicit `onnx_filepath` argument.
            4. Stored `self.onnx_filepath`.

        Args:
            onnx_model: Optional model override.
            onnx_filepath: Optional filepath override.

        Returns:
            Tuple of `(source_kind, source_payload)`, where `source_kind` is
            `"proto"` or `"file"`.

        Raises:
            ValueError: If no usable ONNX source is available.
        """
        model_source = onnx_model if onnx_model is not None else self.onnx_model
        if model_source is not None:
            return "proto", model_source.SerializeToString()

        filepath_source = onnx_filepath if onnx_filepath is not None else self.onnx_filepath
        if filepath_source is not None and os.path.isfile(filepath_source):
            return "file", os.path.abspath(filepath_source)

        raise ValueError(
            "No ONNX source available for runtime inference. Provide onnx_model or a valid onnx_filepath."
        )

    def _resolve_requested_providers(self,
                                     providers: list[str] | tuple[str, ...] | None,
                                     ) -> tuple[list[str], tuple[str, ...]]:
        """Resolve ordered execution providers with availability filtering.

        Args:
            providers: Requested providers priority list.

        Returns:
            Tuple `(active_providers, available_providers)`.

        Raises:
            ValueError: If none of the requested providers are available.
        """
        import onnxruntime as ort

        available = tuple(ort.get_available_providers())
        requested = list(providers) if providers is not None else list(
            self.default_providers)
        if len(requested) == 0:
            requested = ["CPUExecutionProvider"]

        missing = [
            provider for provider in requested if provider not in available]
        if missing:
            warnings.warn(
                f"Requested providers not available and will be skipped: {missing}",
                RuntimeWarning,
                stacklevel=2,
            )

        active = [provider for provider in requested if provider in available]
        if len(active) == 0:
            raise ValueError(
                f"No usable execution providers found. Requested={requested}, available={list(available)}"
            )
        return active, available

    def _resolve_provider_options(self,
                                  active_providers: list[str],
                                  provider_options: dict[str, dict[str, Any]] | None,
                                  ) -> list[dict[str, Any]] | None:
        """Build provider-options list aligned to active providers.

        Args:
            active_providers: Ordered provider list selected for inference.
            provider_options: Mapping provider -> provider options.

        Returns:
            Provider options list aligned with providers, or `None` if empty.

        Raises:
            TypeError: If provider_options is not a dictionary.
        """
        if provider_options is None:
            return None
        if not isinstance(provider_options, dict):
            raise TypeError(
                "provider_options must be a dictionary when provided.")

        aligned_options: list[dict[str, Any]] = []
        any_non_empty = False
        for provider in active_providers:
            options = provider_options.get(provider, {})
            if not isinstance(options, dict):
                raise TypeError(
                    f"provider_options['{provider}'] must be a dictionary.")
            if len(options) > 0:
                any_non_empty = True
            aligned_options.append(options)

        return aligned_options if any_non_empty else None

    def _provider_options_signature(self,
                                    active_providers: list[str],
                                    aligned_provider_options: list[dict[str, Any]] | None,
                                    ) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
        """Build hashable provider options signature for session cache keys."""
        if aligned_provider_options is None:
            return tuple((provider, tuple()) for provider in active_providers)

        signature_items = []
        for provider, options in zip(active_providers, aligned_provider_options):
            option_items = tuple(sorted((str(key), repr(value))
                                 for key, value in options.items()))
            signature_items.append((provider, option_items))
        return tuple(signature_items)

    def _build_session_cache_key(self,
                                 source_kind: str,
                                 source_payload: bytes | str,
                                 active_providers: list[str],
                                 aligned_provider_options: list[dict[str, Any]] | None,
                                 ) -> tuple[Any, ...]:
        """Build deterministic cache key for runtime session reuse."""
        source_identity = _Source_cache_key(source_kind, source_payload)
        provider_signature = tuple(active_providers)
        options_signature = self._provider_options_signature(
            active_providers, aligned_provider_options
        )
        return source_identity, provider_signature, options_signature

    def _create_session(self,
                        source_payload: bytes | str,
                        active_providers: list[str],
                        aligned_provider_options: list[dict[str, Any]] | None,
                        session_options: Any | None,
                        ):
        """Instantiate ONNX Runtime session from resolved source."""
        import onnxruntime as ort

        session_kwargs: dict[str, Any] = {
            "providers": active_providers,
        }
        if aligned_provider_options is not None:
            session_kwargs["provider_options"] = aligned_provider_options
        if session_options is not None:
            session_kwargs["sess_options"] = session_options

        return ort.InferenceSession(source_payload, **session_kwargs)

    def set_onnx_source(self,
                        onnx_model: onnx.ModelProto | None | object = _UNSET_SOURCE,
                        onnx_filepath: str | None | object = _UNSET_SOURCE,
                        ) -> None:
        """Update ONNX source references for subsequent inferences.

        Args:
            onnx_model: Optional in-memory ONNX model. If explicitly set to
                ``None``, the stored model source is cleared.
            onnx_filepath: Optional ONNX filepath. If explicitly set to
                ``None``, the stored filepath source is cleared.
        """
        if onnx_model is not _UNSET_SOURCE:
            self.onnx_model = onnx_model
        if onnx_filepath is not _UNSET_SOURCE:
            self.onnx_filepath = onnx_filepath

    # PUBLIC API METHODS
    def clear_session_cache(self) -> None:
        """Clear all cached ONNX Runtime sessions.

        Returns:
            ``None``.
        """
        self._session_cache.clear()
        self._session_meta.clear()

    def session_providers(self) -> tuple[SessionProviderInfo, ...]:
        """Report the providers of every cached session (read-only).

        No session is created, replaced or evicted, and the cache key/source/provider
        resolution of :meth:`forward` is unchanged.

        Returns:
            One :class:`SessionProviderInfo` per cached session, in cache insertion order.

        Example:
            >>> OnnxRuntimeApi().session_providers()
            ()
        """
        records: list[SessionProviderInfo] = []
        for key, session in self._session_cache.items():
            meta = self._session_meta.get(key, {})
            source_identity = key[0]
            records.append(SessionProviderInfo(
                source_kind=str(meta.get("source_kind", source_identity[0])),
                source=str(source_identity[1]),
                requested_providers=tuple(meta.get("providers", ())),
                providers=tuple(session.get_providers()),
            ))
        return tuple(records)

    def forward(self,
                model_inputs: ModelInputs | None = None,
                providers: list[str] | tuple[str, ...] | None = None,
                provider_options: dict[str, dict[str, Any]] | None = None,
                force_new_session: bool = False,
                session_options: Any | None = None,
                onnx_model: onnx.ModelProto | None = None,
                onnx_filepath: str | None = None,) -> dict[str, numpy.ndarray]:
        """Run ONNX Runtime forward inference.

        Args:
            model_inputs: Runtime model inputs in tensor, tuple/list, or dict form.
            providers: Ordered execution providers preference list.
            provider_options: Optional provider-specific options.
            force_new_session: Whether to bypass and refresh session cache.
            session_options: Optional mutable ORT settings. Passing these creates a
                fresh session without reading or updating the shared session cache.
            onnx_model: Optional ONNX model override source.
            onnx_filepath: Optional ONNX filepath override source.

        Returns:
            Output dictionary keyed by ONNX output names.

        Raises:
            ValueError: If no ONNX source is available or providers are unusable.
            TypeError: If provider options or model input types are invalid.

        Notes:
            Requested providers are filtered against
            ``onnxruntime.get_available_providers()`` while keeping order.
            Missing providers are skipped with ``RuntimeWarning`` and execution
            continues if at least one provider remains.
        """

        # Get onnx source payload and model
        source_kind, source_payload = self._resolve_source_payload(
            onnx_model=onnx_model, onnx_filepath=onnx_filepath
        )

        # Resolve providers and provider options
        active_providers, _ = self._resolve_requested_providers(providers)
        aligned_provider_options = self._resolve_provider_options(
            active_providers, provider_options
        )

        # SessionOptions is mutable and its repr does not describe the settings.
        # Only reuse a session whose full configuration is in the key.
        key_ = None
        if session_options is None:
            key_ = self._build_session_cache_key(
                source_kind, source_payload, active_providers, aligned_provider_options,
            )
        if key_ is not None and not force_new_session and key_ in self._session_cache:
            session = self._session_cache[key_]
        else:
            session = self._create_session(
                source_payload, active_providers, aligned_provider_options, session_options,
            )
            if key_ is not None:
                self._session_cache[key_] = session
                self._session_meta[key_] = {
                    "source_kind": source_kind,
                    "providers": tuple(active_providers),
                    "provider_options": aligned_provider_options,
                }

        # Use the graph's order even when the caller supplies names in reverse.
        names_ = [info_.name for info_ in session.get_inputs()]
        input_feed = _Bind_model_inputs(names_, model_inputs)

        # Run inference
        output_values = session.run(None, input_feed)

        output_names = [output_info.name
                        for output_info in session.get_outputs()]

        # Return output
        return {name: value for name, value in zip(output_names, output_values)}
