# Fetal Biometry Landmark Detection System
**Origin Medical AI Research Intern Role Challenge**

## 🎯 Project Overview
Deep learning system for detecting BPD and OFD landmark points in fetal axial ultrasound images using PyTorch. This project was developed as part of the Origin Medical AI Research Intern role challenge.

## 🏗️ Architecture
- **Task**: Landmark Detection (Part A)
- **Approach**: Heatmap Regression using CNNs
- **Models Implemented**: 
  1. **U-Net Baseline**: Standard encoder-decoder for robust localization.
  2. **ResNet50 + FPN**: Feature Pyramid Network for multi-scale context.
  3. **MobileNetV2-UNet**: Lightweight architecture for efficiency.

## 📁 Project Structure
```
Antigravity_Assignment/
├── task_1_landmark/
│   ├── Model Weights/       # Trained models (ignored by git, see Download)
│   ├── Python Script/       # Source code
│   │   ├── Trainer.py       # Training pipeline
│   │   ├── Tester.py        # Inference pipeline
│   │   ├── models.py        # Model architectures
│   │   ├── data_utils.py    # Data loading & augmentation
│   │   ├── visualize.py     # Visualization tools
│   │   └── metrics.py       # Evaluation metrics
│   ├── Report/              # Project report
│   └── ReadMe.md            # Internal documentation
├── download_weights.py      # Script to download pre-trained weights
└── requirements.txt         # Project dependencies
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ RAM

### Installation
```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/fetal-biometry-detection.git
cd fetal-biometry-detection

# Create conda environment (optional but recommended)
conda create -n fetal_biometry python=3.8
conda activate fetal_biometry

# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup
1. Place your dataset in a folder (e.g., `dataset/Images`).
2. Ensure you have an annotations CSV file with columns: `image_name, x1, y1, x2, y2, x3, y3, x4, y4`.

### Training
To train the model:
```bash
cd task_1_landmark
python Python\ Script/Trainer.py \
    --img_dir /path/to/dataset/Images \
    --annotations_file /path/to/annotations.csv \
    --model_name unet \
    --epochs 50 \
    --batch_size 16
```
See `COMMANDS.md` for more examples.

### Testing
To test the model and generate predictions:
```bash
python Python\ Script/Tester.py \
    --model_path "Model Weights/hypothesis_1_best.pth" \
    --test_dir /path/to/test/images \
    --test_annotations /path/to/test.csv \
    --output_csv submission.csv
```

### Model Weights
Due to file size limits, `.pth` files are not stored in this repository.
After training, weights are saved in `task_1_landmark/Model Weights/`.
To download pre-trained weights (if available):
```bash
python download_weights.py
```

## 📊 Results
- **Metric**: Mean Radial Error (MRE) in pixels/mm.
- **Performance**:
    - U-Net Baseline: [Insert Result]
    - ResNet+FPN: [Insert Result]

## 📝 Report
Detailed methodology, experiments, and analysis are available in `task_1_landmark/Report/Report.md`.

## 🔗 References
- [Regressing Heatmaps for Multiple Landmark Localization](https://www.tugraz.at/fileadmin/user_upload/Institute/ICG/Images/team_bischof/mib/paper_pdfs/MICCAI2016_CNNHeatmaps.pdf)
- [BiometryNet Paper](https://discovery.ucl.ac.uk/10158124/1/2206.14678.pdf)

## 👤 Author
Vanish - MS Research, CSE, IIT Indore

## 📧 Contact
For questions: [your-email]

## 🙏 Acknowledgments
Origin Medical Role Challenge
