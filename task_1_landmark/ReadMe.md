# Fetal Biometry Landmark Detection

## Project Overview
This project implements a deep learning system to detect fetal biometric landmarks (BPD and OFD) in ultrasound images using heatmap regression. The solution is built with PyTorch and supports multiple model architectures.

## Objectives
- Detect 4 landmarks in fetal axial ultrasound images.
- Measure Biparietal Diameter (BPD) and Occipitofrontal Diameter (OFD).
- Compare different model hypotheses (U-Net, ResNet+FPN, MobileNet-UNet).

## Folder Structure
```
task_1_landmark/
├── Model Weights/       # Trained model checkpoints
├── Python Script/       # Source code
│   ├── Trainer.py       # Training pipeline
│   ├── Tester.py        # Inference pipeline
│   ├── data_utils.py    # Data loading and augmentation
│   ├── models.py        # Model architectures
│   └── visualize.py     # Visualization tools
├── Report/              # Project report
└── ReadMe.md            # This file
```

## Installation
1. Create a virtual environment (recommended):
   ```bash
   conda create -n fetal_biometry python=3.8
   conda activate fetal_biometry
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Data Preparation
Ensure your dataset is organized. If you do not have data, generating dummy data is supported:
```bash
python Python\ Script/Assets/dummy_data.py
```

### 2. Training
Train a model using the `Trainer.py` script.
```bash
python Python\ Script/Trainer.py \
  --img_dir /path/to/Images \
  --annotations_file /path/to/annotations.csv \
  --model_name unet \
  --epochs 50 \
  --batch_size 16 \
  --hypothesis_name hypothesis_1
```
Logs will be saved to `logs/` and weights to `Model Weights/`.

**Supported Models**: `unet`, `resnet_fpn`, `mobilenet_unet`.

### 3. Testing / Inference
Run inference on a test set:
```bash
python Python\ Script/Tester.py \
  --model_path "Model Weights/hypothesis_1_best.pth" \
  --test_dir /path/to/TestImages \
  --test_annotations /path/to/test.csv \
  --output_csv submission.csv \
  --viz_dir visualizations/
```

## Results & Metrics
The system evaluates performance using:
- **Mean Radial Error (MRE)**: Average Euclidean distance between predicted and ground truth landmarks.
- **BPD/OFD Error**: Difference in measured biometry lengths.

## Architecture Details
- **Hypothesis 1 (U-Net)**: Standard encoder-decoder with skip connections.
- **Hypothesis 2 (ResNet-FPN)**: ResNet50 backbone feature extraction with Feature Pyramid for multi-scale context.
- **Hypothesis 3 (MobileNetV2-UNet)**: Lightweight encoder for efficient training.

## Contact
[Your Name/Team Name]
