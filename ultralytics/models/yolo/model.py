# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""YOLO interface for the wheat spike detectors."""

from ultralytics.engine.model import Model
from ultralytics.models.yolo.detect import DetectionPredictor, DetectionTrainer, DetectionValidator
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import ROOT


class YOLO(Model):
    """Build a detector from an architecture YAML or load a trained checkpoint."""

    def __init__(self, model=ROOT / "cfg/models/11/wsdnet.yaml", task="detect", verbose=False):
        if task not in (None, "detect"):
            raise ValueError("This research release supports object detection.")
        super().__init__(model=model, task="detect", verbose=verbose)

    @property
    def task_map(self):
        return {"detect": {
            "model": DetectionModel,
            "trainer": DetectionTrainer,
            "validator": DetectionValidator,
            "predictor": DetectionPredictor,
        }}
