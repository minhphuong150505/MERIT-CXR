"""MERIT-CXR: Multi-view Expert-token Reporting with Indication and Temporal context.

Public package root intentionally avoids heavy ML imports (torch, transformers,
LAVIS) so CLI discovery, configuration validation, and Stage-2 native isolation
remain fast and dependency-light.
"""

from __future__ import annotations

__version__ = "0.2.0"

__all__ = ["__version__"]
