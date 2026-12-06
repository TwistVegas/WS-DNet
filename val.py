"""Evaluate a wheat detector on the validation or held-out test split."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Trained .pt checkpoint")
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML file")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", help="GPU index (e.g. 0) or cpu")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    args = parser.parse_args()

    model = YOLO(args.weights.resolve(strict=True))
    model.val(
        data=str(args.data.resolve(strict=True)),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        plots=True,
        show_labels=False,
        show_conf=False,
        project=str(args.project.resolve()),
        name=f"eval-{args.split}",
    )


if __name__ == "__main__":
    main()
