# Fetal Biometry Landmark Detection System
**Origin Medical AI Research Intern Role Challenge Submission**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-red.svg)](https://pytorch.org/)

## 🎯 Project Overview
Deep learning system for automated detection of BPD (Biparietal Diameter) and OFD (Occipitofrontal Diameter) landmark points in fetal axial ultrasound images.

**Task**: Detect 4 landmark points (2 per biometry measurement) using heatmap regression with CNNs.

## 🏗️ Architecture Approaches Implemented
1. **U-Net Baseline** - Standard encoder-decoder with skip connections
2. **ResNet50 + FPN** - Transfer learning with Feature Pyramid Network
3. **MobileNetV2** - Lightweight architecture for efficiency

## 📁 Project Structure
```
.
├── COMMANDS.md
├── ReadMe.md
├── SUBMISSION_CHECKLIST.md
├── dummy_dataset/
├── requirements.txt
├── task_1_landmark/
│   ├── Model Weights/
│   ├── Python Script/
│   │   ├── Assets/
│   │   ├── Tester.py
│   │   ├── Trainer.py
│   │   ├── data_utils.py
│   │   ├── metrics.py
│   │   ├── models.py
│   │   ├── verify_pipeline.py
│   │   └── visualize.py
│   └── Report/
│       └── Report.md
└── task_1_segmentation/
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- PyTorch 1.10+
- CUDA-capable GPU (recommended)

### Installation
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/fetal-biometry-landmark-detection.git
cd fetal-biometry-landmark-detection

# Create conda environment
conda create -n fetal_biometry python=3.8
conda activate fetal_biometry

# Install dependencies
pip install -r requirements.txt
```

### Dataset Preparation
1. Download dataset 
2. Place images and annotations in the `dataset` folder
3. Update paths in `Trainer.py` or use command line arguments

### Training
```bash
cd task_1_landmark
python Python\ Script/Trainer.py --data_dir ../dataset --epochs 100 --batch_size 16
```

### Testing/Inference
```bash
python Python\ Script/Tester.py --model_path Model\ Weights/hypothesis_final_full_saved_model.pth --test_dir ../test_images
```

## 📊 Model Performance
[To be updated after training on real data]

## 📝 Technical Details

### Data Preprocessing
- CLAHE enhancement for ultrasound images
- Gaussian heatmap generation (sigma=2.5)
- Augmentation: rotation, scaling, translation, brightness/contrast

### Training Configuration
- Optimizer: Adam
- Loss: MSE between predicted and ground truth heatmaps
- Learning rate: 1e-4 with scheduling
- Batch size: 16-32

### Evaluation Metrics
- Mean Radial Error (MRE)
- Detection accuracy within thresholds (2mm, 5mm, 10mm)

## 📖 Documentation
- **Full Report**: See `Report/Report.md` for detailed methodology, experiments, and results
- **Code Documentation**: All functions have docstrings following Google style

## 🔗 References
- [Regressing Heatmaps for Multiple Landmark Localization using CNNs](https://www.tugraz.at/fileadmin/user_upload/Institute/ICG/Images/team_bischof/mib/paper_pdfs/MICCAI2016_CNNHeatmaps.pdf)
- [Cephalometric Landmark Detection by AFP Fusion](https://arxiv.org/abs/1804.03999)
- [BiometryNet: Landmark-based Fetal Biometry](https://discovery.ucl.ac.uk/10158124/1/2206.14678.pdf)

## 👤 Author
**Vanish**  
MS (Research) in Computer Science and Engineering  
IIT Indore  

Research Focus: Automatic Diabetic Retinopathy Detection using Deep Learning

## 📧 Contact
[Your email]

## 🙏 Acknowledgments
- Origin Medical for the role challenge opportunity
- Reference paper authors for methodological guidance

## 📄 License
This project is for educational and evaluation purposes as part of Origin Medical's recruitment process.
