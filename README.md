# WS-DNet

Research code for *WS-DNet: A Lightweight Multi-Scale Network for Dense Wheat Spike Detection in Natural Field Conditions*. This repository includes the Wheat Spike Distribution-aware Network (WS-DNet), its YOLO11n baseline, and the local Ultralytics 8.4.27 detection code used to build, train, and evaluate them. Both detectors predict one class, `wheat`.

| Detector | Total parameters |
| --- | ---: |
| WS-DNet | 1,866,083 |
| YOLO11n | 2,590,035 |

## Model design

WS-DNet retains P5 in the backbone to supply semantic features. Three DySample layers carry features from P5 to P4, P4 to P3, and P3 to P2. At the first P4 fusion node, `C3k2_SW` shifts groups of feature channels in different spatial directions before mixing them. At P2, two pointwise convolutions surrounding a depthwise convolution produce a 48-channel feature map. The P2 box-regression and classification branches use depthwise-separable convolutions. Both models use the same detection loss, including CIoU box regression and distribution focal loss.

| Source | Contents |
| --- | --- |
| [WS-DNet configuration](ultralytics/cfg/models/11/wsdnet.yaml) | Layer order, feature connections, and prediction heads |
| [YOLO11n configuration](ultralytics/cfg/models/11/yolo11n.yaml) | Single-class nano baseline |
| [dysample.py](ultralytics/nn/modules/dysample.py) | Learned offsets for dynamic upsampling |
| [swconv.py](ultralytics/nn/modules/swconv.py) | Spatial shifts and the `C3k2_SW` fusion block |
| [head.py](ultralytics/nn/modules/head.py) | `DetectP2Lite` and the baseline `Detect` head |
| [tasks.py](ultralytics/nn/tasks.py) | Model construction and registration of the custom layers |
| [Detection task](ultralytics/models/yolo/detect), [engine](ultralytics/engine), [data pipeline](ultralytics/data), [loss](ultralytics/utils/loss.py) | Training, validation, prediction, augmentation, and supervision |

## Installation

Run the following commands from the repository root in a fresh Python 3.10+ environment. For GPU training, install a matching PyTorch and torchvision build for your CUDA environment first. The editable install uses the `ultralytics/` package in this repository.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The test builds both networks and runs a CPU forward pass. It checks the output dimensions, strides, and parameter counts without a dataset or checkpoint.

## Dataset

Copy [data.example.yaml](data.example.yaml) to the root of your wheat dataset and name it `data.yaml`. The split paths in that file are relative to the YAML file. For example, `images/train/field_001.jpg` pairs with `labels/train/field_001.txt`.

```text
wheat/
├── data.yaml
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each annotation row contains `0 x_center y_center width height`. Normalize horizontal coordinates and widths by image width, and vertical coordinates and heights by image height. For a dataset with only training and validation splits, remove the `test` entry and use `--split val` for evaluation. The source release omits dataset images, split lists, and trained weights. Use your dataset and its splits for training, and supply a trained checkpoint for evaluation or prediction.

## Training

The following commands train each model from its YAML definition with random initialization. Replace `path/to/wheat/data.yaml` with your dataset configuration. Use `--device 0` for the first GPU or `--device cpu` for CPU execution.

```bash
python train.py --model wsdnet  --data path/to/wheat/data.yaml --device 0
python train.py --model yolo11n --data path/to/wheat/data.yaml --device 0
```

The experiment defaults are 300 epochs, 640-pixel input, batch size 8, 8 data-loader workers, seed 0, and automatic optimizer selection. Early stopping is disabled. GPU training enables automatic mixed precision by default. Its first hardware check may fetch a pretrained YOLO11n reference checkpoint. This check does not initialize the experiment model. Use `--no-amp` to train in full precision.

Training writes checkpoints, per-epoch metrics, and the resolved arguments to `runs/wsdnet/` or `runs/yolo11n/`. Use `--project` to change the output root. Repeated runs receive numbered directories.

## Evaluation and prediction

```bash
python val.py --weights runs/wsdnet/weights/best.pt --data path/to/wheat/data.yaml --split test
python predict.py --weights runs/wsdnet/weights/best.pt --source path/to/image.jpg --conf 0.5
```

Use `runs/yolo11n/weights/best.pt` for the baseline. Evaluation reports precision, recall, mAP at IoU 0.50, and mAP averaged over IoU 0.50–0.95. Prediction accepts an image or directory and saves annotated images under `runs/predict/`. The original experiment checkpoints can also be loaded with these scripts.

## Acknowledgments and license

The detection framework and YOLO11n architecture are based on [Ultralytics](https://github.com/ultralytics/ultralytics). The dynamic upsampling layer adapts [DySample](https://github.com/tiny-smart/dysample), whose MIT notice is included in its source file. The grouped-shift block draws on [ShiftwiseConv](https://github.com/lidc54/shift-wiseConv). The repository includes the [GNU Affero General Public License v3.0](LICENSE).
