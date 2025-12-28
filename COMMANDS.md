# Quick Reference Commands

## Training Commands
```bash
# Train with default settings
python task_1_landmark/Python\ Script/Trainer.py --img_dir data/Images --annotations_file data/ann.csv

# Train with custom hyperparameters
python task_1_landmark/Python\ Script/Trainer.py \
    --img_dir data/Images \
    --annotations_file data/ann.csv \
    --epochs 150 \
    --batch_size 32 \
    --lr 0.001

# Resume training (requires implementation of resume flag in Trainer.py or manual load)
# Currently, you must modify the script or simply load weights
```

## Testing Commands
```bash
# Test with specific model
python task_1_landmark/Python\ Script/Tester.py \
    --model_path task_1_landmark/Model\ Weights/hypothesis_1_best.pth \
    --test_dir data/TestImages \
    --test_annotations data/test.csv

# Test with visualization output
python task_1_landmark/Python\ Script/Tester.py \
    --model_path task_1_landmark/Model\ Weights/hypothesis_1_best.pth \
    --test_dir data/TestImages \
    --test_annotations data/test.csv \
    --viz_dir visualizations/
```

## Git Commands
```bash
# Check status
git status

# Add changes
git add .

# Commit changes
git commit -m "Description of changes"

# Push to GitHub
git push origin main
```

## Environment Management
```bash
# Activate environment
conda activate fetal_biometry

# Deactivate environment
conda deactivate

# Export environment
conda env export > environment.yml
```
