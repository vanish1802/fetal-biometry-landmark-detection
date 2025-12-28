import sys
import os
import shutil

# Add the script dir to path so we can import modules
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

from Assets.dummy_data import create_dummy_dataset

def main():
    print("--- Starting Verification ---")
    
    # 1. Create Dummy Data
    base_dir = os.path.join(script_dir, "../..", "dummy_dataset")
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)
    os.makedirs(base_dir, exist_ok=True)
    
    print("Generating dummy data...")
    csv_path = create_dummy_dataset(base_dir, num_samples=20)
    
    # 2. Train (Dry run)
    print("\n--- Running Trainer (Dry Run) ---")
    ret = os.system(f"python3 Trainer.py --img_dir '{os.path.join(base_dir, 'Images')}' --annotations_file '{csv_path}' --epochs 2 --batch_size 4 --output_dir '{os.path.join(base_dir, 'output')}' --model_name unet")
    
    if ret != 0:
        print("Training Failed!")
        sys.exit(1)
        
    # 3. Test (Dry run)
    print("\n--- Running Tester (Dry Run) ---")
    model_path = os.path.join(base_dir, 'output', 'Model Weights', 'hypothesis_1_best.pth')
    if not os.path.exists(model_path):
        # Maybe it didn't save best if validation failed? use final
        model_path = os.path.join(base_dir, 'output', 'Model Weights', 'hypothesis_1_final.pth')

    if not os.path.exists(model_path):
        print("No model weights found!")
        sys.exit(1)
        
    ret = os.system(f"python3 Tester.py --model_path '{model_path}' --test_dir '{os.path.join(base_dir, 'Images')}' --test_annotations '{csv_path}' --output_csv '{os.path.join(base_dir, 'results.csv')}' --viz_dir '{os.path.join(base_dir, 'viz')}'")
    
    if ret != 0:
        print("Testing Failed!")
        sys.exit(1)
        
    print("\n--- Verification Successful! ---")
    print(f"Results at: {base_dir}")

if __name__ == "__main__":
    main()
