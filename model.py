import os
import shutil
import splitfolders
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
import cv2

# ==========================================
# 1. CONFIGURATION (CHANGE THESE PATHS)
# ==========================================
# Put your raw dataset path here (it should contain 'all' and 'hem' subfolders)
SOURCE_DATA_PATH = "raw_blood_cells_dataset" 

# Where the split data (train/val/test) will be saved
OUTPUT_DATA_PATH = "processed_dataset" 

# Project Name for saving results
PROJECT_NAME = "Blood_Cancer_Project"

# ==========================================
# 2. DATASET SPLIT
# ==========================================
def split_data():
    """
    Splits the raw dataset into Train (70%), Val (20%), and Test (10%).
    """
    if not os.path.exists(SOURCE_DATA_PATH):
        print(f"❌ Error: Dataset not found at {SOURCE_DATA_PATH}")
        print("Please create the folder and put your 'all' and 'hem' images inside.")
        return False

    print(f"🔄 Splitting dataset from {SOURCE_DATA_PATH}...")
    
    # This function handles the split automatically
    splitfolders.ratio(SOURCE_DATA_PATH, output=OUTPUT_DATA_PATH, 
                       seed=42, ratio=(.7, .2, .1), group_prefix=None, move=False)
    
    print(f"✅ Dataset split successfully into: {OUTPUT_DATA_PATH}")
    return True

# ==========================================
# 3. MODEL SELECTION & TRAINING
# ==========================================
def train_model():
    """
    1. Selects YOLOv8n-cls (Nano Classification Model).
    2. Applies Data Augmentation (Flip, Scale, Rotate).
    3. Trains the model.
    """
    # --- MODEL SELECTION ---
    # We use 'yolov8n-cls.pt' (Nano) for speed. 
    # For higher accuracy, change to 'yolov8s-cls.pt' (Small) or 'yolov8m-cls.pt' (Medium).
    print("🧠 Loading YOLOv8 Model (Feature Extractor + Classifier)...")
    model = YOLO('yolov8n-cls.pt') 

    # --- TRAINING WITH DATA AUGMENTATION ---
    # YOLOv8 handles augmentation via arguments.
    # degrees=15.0  -> Rotate images by +/- 15 degrees
    # fliplr=0.5    -> Flip Left-Right (50% probability)
    # scale=0.5     -> Zoom In/Out
    print("🚀 Starting Training...")
    
    results = model.train(
        data=OUTPUT_DATA_PATH,    # Path to split dataset
        epochs=20,                # Number of training cycles
        imgsz=224,                # Image size (standard for classification)
        batch=16,                 # Batch size
        project=PROJECT_NAME,     # Save folder name
        name='training_run',      # Run name
        
        # --- DATA AUGMENTATION SETTINGS ---
        degrees=15.0,             # Feature Selection Helper: Forces model to learn robust features
        fliplr=0.5,
        scale=0.5,
        mosaic=1.0,               # Advanced Augmentation
        dropout=0.2               # Regularization to prevent overfitting
    )
    
    print("✅ Training Complete.")
    return model

# ==========================================
# 4. EVALUATION & PLOTTING
# ==========================================
def plot_results(project_path):
    """
    Reads the training CSV logs and plots Accuracy & Loss curves.
    """
    csv_path = os.path.join(project_path, 'training_run', 'results.csv')
    
    if not os.path.exists(csv_path):
        print("⚠️ Warning: Could not find results.csv to plot graphs.")
        return

    # Load data
    df = pd.read_csv(csv_path)
    
    # Clean column names (remove spaces)
    df.columns = df.columns.str.strip()

    # Create Plot
    plt.figure(figsize=(12, 5))

    # Subplot 1: Loss
    plt.subplot(1, 2, 1)
    plt.plot(df['epoch'], df['train/loss'], label='Train Loss', marker='o')
    plt.plot(df['epoch'], df['val/loss'], label='Val Loss', marker='x')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Subplot 2: Accuracy
    # Note: YOLO logs 'metrics/accuracy_top1'
    plt.subplot(1, 2, 2)
    plt.plot(df['epoch'], df['metrics/accuracy_top1'] * 100, label='Top-1 Acc', color='green', marker='o')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    # Save and Show
    save_path = os.path.join(project_path, 'training_run', 'custom_accuracy_plot.png')
    plt.savefig(save_path)
    print(f"📈 Graphs saved to: {save_path}")
    plt.show()

def evaluate_on_test_data(model):
    """
    Runs the model on the 'test' split to get final Test Accuracy.
    """
    test_path = os.path.join(OUTPUT_DATA_PATH, 'test')
    if not os.path.exists(test_path):
        print("⚠️ Test folder not found.")
        return

    print("🧪 Running Final Evaluation on Test Data...")
    metrics = model.val(data=OUTPUT_DATA_PATH, split='test')
    
    print("\n" + "="*30)
    print(f"🏆 FINAL TEST ACCURACY: {metrics.top1:.2%}")
    print("="*30 + "\n")

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # Step 1: Split the Data
    # Only run this if you haven't split the data yet
    if not os.path.exists(OUTPUT_DATA_PATH):
        success = split_data()
        if not success:
            exit()
    else:
        print("ℹ️  Using existing split dataset.")

    # Step 2: Train
    trained_model = train_model()

    # Step 3: Plot Graphs
    plot_results(PROJECT_NAME)

    # Step 4: Final Test Evaluation
    evaluate_on_test_data(trained_model)