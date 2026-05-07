# Drone Detection and Scale Analysis using YOLOv8

A computer vision project for detecting drones in outdoor scenes using **YOLOv8-S**. The project focuses on single-class UAV detection and includes two additional studies: object-scale analysis and data-augmentation ablation.

## Overview

Drone detection is an important computer vision problem for surveillance, airspace monitoring, safety, and autonomous systems. This project fine-tunes a YOLOv8-S object detector on a drone dataset and evaluates its performance across different object scales, with special attention to small drones that are often difficult to detect.

The model is trained using transfer learning from COCO-pretrained weights and evaluated with standard object detection metrics such as precision, recall, mAP@50, and mAP@50-95.

## Key Features

- Drone/UAV detection using YOLOv8-S
- Single-class YOLO-format dataset
- Transfer learning from COCO-pretrained weights
- Dataset exploration and bounding-box visualization
- Validation metrics and qualitative predictions
- Small, medium, and large object detection analysis
- Data augmentation ablation study
- Export of final results to `results.json`

## Dataset

The dataset was collected from **Roboflow Universe** and contains annotated drone images captured in different outdoor environments, including urban scenes, forest backgrounds, clear skies, and cloudy skies.

| Split | Images | Backgrounds | Corrupt |
|---|---:|---:|---:|
| Train | 681 | 8 | 0 |
| Validation | 129 | 2 | 0 |
| Test | 40 | - | - |
| Total | 850 | - | - |

The dataset contains one class:

```text
drone
```

## Model

This project uses **YOLOv8-S**, a single-stage, anchor-free detector from Ultralytics. YOLOv8-S was selected because it provides a good balance between accuracy and computational efficiency.

The model is composed of:

- **Backbone:** feature extraction using CSPDarknet/C2f modules
- **Neck:** multi-scale feature fusion through a path aggregation structure
- **Head:** classification and bounding-box regression branches

## Training Setup

| Parameter | Value |
|---|---|
| Model | YOLOv8-S |
| Pretraining | COCO weights |
| Input size | 640 x 640 |
| Epochs | 50 |
| Batch size | 16 |
| Early stopping patience | 15 |
| Weight decay | 5e-4 |
| Augmentation | Mosaic, MixUp, Copy-Paste, flips, scaling, HSV jitter |

## Results

The best model checkpoint achieved strong validation performance.

| Metric | Value |
|---|---:|
| mAP@50 | 0.986 |
| mAP@50-95 | 0.621 |
| Precision | 0.943 |
| Recall | 0.958 |
| CPU inference speed | 234 ms/image |

The high mAP@50 shows that the model performs very well at the standard IoU threshold. The lower mAP@50-95 indicates that performance decreases under stricter localization requirements, especially for small or partially occluded drones.

## Object Scale Analysis

To better understand the behavior of the detector, validation objects were grouped by bounding-box area:

- **Small:** less than 2% of image area
- **Medium:** between 2% and 10%
- **Large:** greater than 10%

| Size category | Detection rate |
|---|---:|
| Small | 104.3% |
| Medium | 92.2% |
| Large | 128.1% |

Small and large categories show detection rates above 100%, which suggests some over-detection or false positives. Medium objects produced the most stable results.

## Data Augmentation Ablation

Ablation experiments were performed using 15-epoch runs to compare different augmentation strategies.

| Configuration | mAP@50 | mAP@50-95 |
|---|---:|---:|
| No augmentation | 0.966 | 0.627 |
| Mosaic + MixUp | 0.968 | 0.600 |
| Full augmentation | 0.980 | 0.612 |

The baseline already performs well due to transfer learning. However, full augmentation improves mAP@50 and provides more diverse training scenarios, especially for small drones.

## Repository Structure

```text
.
├── object_detection_yolov8s.ipynb   # Main notebook for training, evaluation, and analysis
├── Object_detection.pdf             # Project report
├── results.json                     # Saved metrics and analysis results
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
└── runs/                            # Training outputs, weights, plots, and predictions
```

> Note: The `runs/` directory, model weights, and datasets can be large. They should usually be excluded from Git and stored separately.

## Installation

Create a virtual environment and install the required packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install ultralytics roboflow opencv-python matplotlib pyyaml numpy
```

Alternatively, create a `requirements.txt` file:

```text
ultralytics
roboflow
opencv-python
matplotlib
pyyaml
numpy
```

Then install with:

```bash
pip install -r requirements.txt
```

## Roboflow API Key Setup

Do not hard-code your Roboflow API key in the notebook before pushing the project to GitHub. Use an environment variable instead:

```bash
export ROBOFLOW_API_KEY="your_api_key_here"
```

Then load it in Python:

```python
import os
from roboflow import Roboflow

rf = Roboflow(api_key=os.getenv("ROBOFLOW_API_KEY"))
```

If an API key was previously committed or shared publicly, revoke it and generate a new one from Roboflow.

## Usage

### 1. Download the dataset

```python
from roboflow import Roboflow
import os

rf = Roboflow(api_key=os.getenv("ROBOFLOW_API_KEY"))
project = rf.workspace("your_workspace").project("your_project")
version = project.version(1)
dataset = version.download("yolov8")
DATA_YAML = f"{dataset.location}/data.yaml"
```

### 2. Train the model

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")

results = model.train(
    data=DATA_YAML,
    epochs=50,
    imgsz=640,
    batch=16,
    patience=15,
    weight_decay=5e-4,
    augment=True,
    mosaic=1.0,
    mixup=0.1,
    copy_paste=0.1,
    project="runs/detect",
    name="drone_det_yolov8s"
)
```

### 3. Evaluate the model

```python
best_model = YOLO("runs/detect/drone_det_yolov8s/weights/best.pt")
metrics = best_model.val(data=DATA_YAML, imgsz=640)

print("mAP@50:", metrics.box.map50)
print("mAP@50-95:", metrics.box.map)
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
```

### 4. Run inference

```python
from ultralytics import YOLO

model = YOLO("runs/detect/drone_det_yolov8s/weights/best.pt")
results = model.predict("path/to/image.jpg", conf=0.25, save=True)
```

## Limitations

- The dataset is relatively small, with 681 training images.
- The current experiments are CPU-based, which limits real-time inference speed.
- Some small and large drone detections show over-prediction.
- The scale analysis uses a proxy detection-rate metric rather than a strict IoU-based per-scale evaluation.
- The model has not yet been extensively tested under night, rain, fog, or cluttered backgrounds.

## Future Improvements

- Train on a larger and more diverse drone dataset
- Use GPU training for faster experimentation
- Add SAHI slicing to improve small-object detection
- Apply test-time augmentation for improved mAP@50-95
- Evaluate YOLOv8-M or YOLOv8-L for higher accuracy
- Add video-based drone tracking using ByteTrack or BoT-SORT
- Export the model to ONNX or TensorRT for deployment
- Build a simple Streamlit or Flask demo application

## Technologies Used

- Python
- Ultralytics YOLOv8
- Roboflow
- OpenCV
- Matplotlib
- NumPy
- PyYAML

## Acknowledgements

This project was developed as part of an Introduction to Neural Networks assignment and uses a drone detection dataset from Roboflow Universe.

## License

This repository is intended for academic and research purposes. Please verify the dataset license from Roboflow before using it for commercial applications.
