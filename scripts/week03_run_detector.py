from __future__ import annotations

"""Train or evaluate the Week 3 character detector without saving plots."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _jsonable(value: Any) -> Any:
    """Convert a metrics value to a JSON-serializable value."""
    if hasattr(value, "item"):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _default_output_root(command: str) -> Path:
    """Return the default output root for a command from LAB_WORKSPACE."""
    workspace = os.environ.get("LAB_WORKSPACE")
    if not workspace:
        raise SystemExit("LAB_WORKSPACE is not set")
    return Path(workspace) / ("models" if command == "train" else "metrics")


def _output_root(args: argparse.Namespace, command: str) -> Path:
    """Return the requested output root or the command default."""
    if args.output_root is not None:
        return args.output_root
    return _default_output_root(command)


def _check_run_dir_free(run_root: Path) -> None:
    """Refuse to reuse a non-empty run directory."""
    if run_root.exists() and any(run_root.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty run directory: {run_root}")


def _load_yolo() -> Any:
    """Load the YOLO class or exit with a clear message."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(f"ultralytics is required: {exc}") from exc
    return YOLO


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add arguments shared by train and evaluate."""
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-det", type=int, default=1000)


def main() -> int:
    """Run the train or evaluate subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    _add_common_arguments(train_parser)
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--patience", type=int, default=10)
    train_parser.add_argument("--seed", type=int, default=2026)
    train_parser.add_argument("--lr0", type=float, default=0.01)
    train_parser.add_argument("--optimizer", default="auto")
    train_parser.add_argument("--mosaic", type=float, default=1.0)

    evaluate_parser = subparsers.add_parser("evaluate")
    _add_common_arguments(evaluate_parser)
    evaluate_parser.add_argument(
        "--split", choices=("train", "val", "test"), default="test"
    )

    args = parser.parse_args()
    output_root = _output_root(args, args.command)
    run_root = output_root / args.name
    _check_run_dir_free(run_root)
    yolo_class = _load_yolo()
    model = yolo_class(str(args.model))

    if args.command == "train":
        model.train(
            data=str(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=args.device,
            single_cls=True,
            project=str(output_root),
            name=args.name,
            max_det=args.max_det,
            seed=args.seed,
            optimizer=args.optimizer,
            lr0=args.lr0,
            mosaic=args.mosaic,
            plots=False,
            save_period=-1,
            workers=4,
        )
        missing = [
            str(path)
            for path in (run_root / "weights" / "best.pt", run_root / "weights" / "last.pt")
            if not path.is_file()
        ]
        if missing:
            raise SystemExit(f"missing expected weights: {', '.join(missing)}")
        return 0

    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        single_cls=True,
        project=str(output_root),
        name=args.name,
        plots=False,
        max_det=args.max_det,
        workers=4,
    )
    payload = {
        "model": str(args.model.resolve()),
        "data": str(args.data.resolve()),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "max_det": args.max_det,
        "single_cls": True,
        "plots": False,
        "results": _jsonable(metrics.results_dict),
    }
    run_root.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2)
    (run_root / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
