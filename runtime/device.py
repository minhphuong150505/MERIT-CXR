"""Compatibility re-export; canonical module is ``merit_cxr.runtime.device``."""

from merit_cxr.runtime.device import (
    DevicePlan,
    QuantizationUnavailable,
    _torch,
    check_4bit_available,
    plan_device,
    resolve_device,
    resolve_dtype,
)

__all__ = [
    "DevicePlan",
    "QuantizationUnavailable",
    "_torch",
    "check_4bit_available",
    "plan_device",
    "resolve_device",
    "resolve_dtype",
]
