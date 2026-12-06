"""Save wheat spike detections for an image or a directory of images."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Trained .pt checkpoint")
    parser.add_argument("--source", type=Path, required=True, help="Image file or directory")
    parser.add_argument("--conf", type=float, default=0.5, help="Minimum confidence to display")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", help="GPU index (e.g. 0) or cpu")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    args = parser.parse_args()

    model = YOLO(args.weights.resolve(strict=True))
    model.predict(
        source=str(args.source.resolve(strict=True)),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        project=str(args.project.resolve()),
        name="predict",
    )


if __name__ == "__main__":
    main()
