"""Top-level CLI dispatcher for MERIT-CXR.

CLI modules parse arguments, load and validate configurations, optionally
prepare a standardized runtime workspace (``config.resolved.yaml`` +
``manifest.json``), and dispatch execution. No model architectures, training
loops, or evaluation metric implementations live here.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from merit_cxr import __version__
from merit_cxr.cli import calibrate, evaluate, generate, predict, preprocess, train
from merit_cxr.runtime.logging import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="merit-cxr",
        description=(
            "MERIT-CXR: Multi-view Expert-token Reporting with Indication and "
            "Temporal context."
        ),
    )
    parser.add_argument("--version", action="version", version=f"merit-cxr {__version__}")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO).",
    )
    parser.add_argument(
        "--json-logs",
        action="store_true",
        help="Emit structured single-line JSON logs.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    preprocess.register_parser(subparsers)
    train.register_parser(subparsers)
    predict.register_parser(subparsers)
    calibrate.register_parser(subparsers)
    generate.register_parser(subparsers)
    evaluate.register_parser(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, unknown = parser.parse_known_args(list(argv) if argv is not None else None)
    configure_logging(level=args.log_level, json_format=args.json_logs)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args, unknown))
