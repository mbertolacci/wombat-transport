"""Loading of optional raw CUDA source modules."""

from __future__ import annotations

from importlib.resources import files
from typing import Any

from wombat_transport.cuda.runtime import is_hip_backend, require_cupy

STRICT_CUDA_OPTIONS = (
    "--std=c++11",
    "--fmad=false",
    "--prec-div=true",
    "--prec-sqrt=true",
)

STRICT_HIP_OPTIONS = (
    "-std=c++11",
    "-ffp-contract=off",
    "-fhip-fp32-correctly-rounded-divide-sqrt",
)

_NVRTC_ONLY_OPTIONS = frozenset(STRICT_CUDA_OPTIONS)


def _resolve_compile_options(
    options: tuple[str, ...],
    *,
    hip_backend: bool,
) -> tuple[str, ...]:
    if not hip_backend:
        return options
    translated: list[str] = []
    injected_strict = False
    for option in options:
        if option in _NVRTC_ONLY_OPTIONS:
            if not injected_strict:
                translated.extend(STRICT_HIP_OPTIONS)
                injected_strict = True
        else:
            translated.append(option)
    return tuple(translated)


def load_raw_module(
    source_name: str,
    *,
    name_expressions: tuple[str, ...],
    options: tuple[str, ...] = STRICT_CUDA_OPTIONS,
) -> Any:
    """Load one package-owned CUDA/HIP source file without importing CuPy eagerly."""

    source = files("wombat_transport.cuda.sources").joinpath(source_name).read_text()
    cupy = require_cupy()
    resolved_options = _resolve_compile_options(
        options,
        hip_backend=is_hip_backend(cupy),
    )
    return cupy.RawModule(
        code=source,
        options=resolved_options,
        name_expressions=name_expressions,
    )
