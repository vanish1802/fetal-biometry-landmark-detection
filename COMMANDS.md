# Quick Reference Commands

## Environment Setup
```bash
conda activate fetal_biometry
cd task_1_landmark
```

## Training
```bash
# Basic training
python Python\ Script/Trainer.py

# With arguments
python Python\ Script/Trainer.py --data_dir ./dataset --epochs 100 --batch_size 16 --model unet

# Resume from checkpoint
python Python\ Script/Trainer.py --resume Model\ Weights/checkpoint.pth
```

## Testing
```bash
# Run inference
python Python\ Script/Tester.py --model_path Model\ Weights/hypothesis_final_full_saved_model.pth --test_dir ./test_images

# With visualization
python Python\ Script/Tester.py --model_path Model\ Weights/hypothesis_1_full_saved_model.pth --visualize --output_dir ./predictions
```

## Git Commands
```bash
# Check status
git status

# Add all changes
git add .

# Commit
git commit -m "Update: [describe changes]"

# Push
git push origin main

# Pull latest
git pull origin main
```

## Monitoring Training
```bash
# If using tensorboard
tensorboard --logdir=tensorboard_logs

# View in browser at localhost:6006
```
