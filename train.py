"""Train WS-DNet or the YOLO11n baseline from its architecture definition."""

import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("wsdnet", "yolo11n"), default="wsdnet")
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML file")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", help="GPU index (e.g. 0) or cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    args = parser.parse_args()

    model = YOLO(ROOT / "cfg" / "models" / "11" / f"{args.model}.yaml")
    model.train(
        data=str(args.data.resolve(strict=True)),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        amp=args.amp,
        patience=0,
        seed=0,
        project=str(args.project.resolve()),
        name=args.model,
    )


if __name__ == "__main__":
    main()
