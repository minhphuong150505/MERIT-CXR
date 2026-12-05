"""Device and dtype selection for inference and training runs."""

from __future__ import annotations

from dataclasses import dataclass


class QuantizationUnavailable(RuntimeError):
    """4-bit was requested but bitsandbytes or CUDA cannot provide it."""


@dataclass(frozen=True)
class DevicePlan:
    """Resolved placement for one model load."""

    device: str
    torch_dtype: str
    load_in_4bit: bool

    @property
    def is_cuda(self) -> bool:
        return self.device.startswith("cuda")


def _torch():
    """Import torch lazily so config parsing works on machines without it."""
    import torch

    return torch


def resolve_device(requested: str = "auto") -> str:
    """Return a concrete device string; refuse silent CUDA -> CPU downgrade."""
    torch = _torch()
    available = torch.cuda.is_available()
    if requested == "auto":
        return "cuda" if available else "cpu"
    if requested.startswith("cuda") and not available:
        raise RuntimeError(
            f"device {requested!r} was requested but torch reports no CUDA device. "
            "Refusing to fall back to CPU: MedGemma-4B on CPU would not produce a "
            "usable throughput measurement. Set device: cpu explicitly if that is "
            "really what you want."
        )
    return requested


def resolve_dtype(device: str, requested: str = "auto") -> str:
    """Pick bfloat16 where supported, else float16 on GPU, else float32."""
    if requested != "auto":
        return requested
    if not device.startswith("cuda"):
        return "float32"
    torch = _torch()
    try:
        if torch.cuda.is_bf16_supported():
            return "bfloat16"
    except Exception:  # pragma: no cover - depends on driver specifics
        pass
    return "float16"


def check_4bit_available(device: str) -> None:
    """Raise unless 4-bit quantized loading can actually run here."""
    if not device.startswith("cuda"):
        raise QuantizationUnavailable(f"4-bit loading needs a CUDA device, got {device!r}.")
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise QuantizationUnavailable(
            "load_in_4bit was requested but bitsandbytes is not installed."
        ) from exc


def plan_device(
    *, device: str = "auto", dtype: str = "auto", load_in_4bit: bool = False
) -> DevicePlan:
    """Resolve the full placement plan, failing fast on impossible requests."""
    resolved_device = resolve_device(device)
    if load_in_4bit:
        check_4bit_available(resolved_device)
    return DevicePlan(
        device=resolved_device,
        torch_dtype=resolve_dtype(resolved_device, dtype),
        load_in_4bit=load_in_4bit,
    )
