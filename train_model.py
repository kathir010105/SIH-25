"""
Training script for plant disease detection model
"""
import os
import sys
from plant_disease_model import PlantDiseaseModel

def organize_dataset(dataset_path):
    """
    Organize dataset into train/validation/test splits
    Expected structure:
    dataset/
        ├── train/
        │   ├── healthy/
        │   └── diseased/
        ├── validation/
        │   ├── healthy/
        │   └── diseased/
        └── test/
            ├── healthy/
            └── diseased/
    """
    required_dirs = [
        os.path.join(dataset_path, 'train', 'healthy'),
        os.path.join(dataset_path, 'train', 'diseased'),
        os.path.join(dataset_path, 'validation', 'healthy'),
        os.path.join(dataset_path, 'validation', 'diseased'),
        os.path.join(dataset_path, 'test', 'healthy'),
        os.path.join(dataset_path, 'test', 'diseased')
    ]
    
    missing_dirs = [d for d in required_dirs if not os.path.exists(d)]
    
    if missing_dirs:
        print("Missing directories:")
        for d in missing_dirs:
            print(f"  - {d}")
        print("\nPlease organize your dataset with the above structure.")
        return False
    
    return True

def count_images(dataset_path):
    """Count images in each split"""
    splits = ['train', 'validation', 'test']
    classes = ['healthy', 'diseased']
    
    print("Dataset summary:")
    print("-" * 40)
    
    for split in splits:
        print(f"{split.upper()}:")
        total = 0
        for cls in classes:
            path = os.path.join(dataset_path, split, cls)
            if os.path.exists(path):
                count = len([f for f in os.listdir(path) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                print(f"  {cls}: {count} images")
                total += count
        print(f"  Total: {total} images")
        print()

def get_dataset_path():
    """Get dataset path from user with validation"""
    print("\n🎯 Training Setup")
    print("=" * 40)
    print("Enter the path to your ORGANIZED dataset")
    print("(This should be the output from dataset_organizer.py)")
    
    while True:
        print("\n" + "-" * 50)
        user_input = input("📂 Dataset path: ").strip()
        
        # Remove quotes if user copied path with quotes
        user_input = user_input.strip('"\'')
        
        # Convert to proper path format
        dataset_path = os.path.normpath(user_input)
        
        if not os.path.exists(dataset_path):
            print(f"❌ Path not found: {dataset_path}")
            print("\n💡 Tips:")
            print("   • Run 'python dataset_organizer.py' first")
            print("   • Use the organized dataset path it creates")
            print("   • Copy-paste the exact path")
            
            retry = input("\nTry again? (y/n): ").lower().strip()
            if retry != 'y':
                return None
            continue
        
        # Check if organized dataset structure exists
        required_dirs = ['train', 'validation', 'test']
        missing_dirs = []
        
        for dir_name in required_dirs:
            dir_path = os.path.join(dataset_path, dir_name)
            if not os.path.exists(dir_path):
                missing_dirs.append(dir_name)
        
        if missing_dirs:
            print(f"\n❌ This doesn't look like an organized dataset!")
            print(f"Missing folders: {', '.join(missing_dirs)}")
            print(f"\n💡 Expected structure in {dataset_path}:")
            print("   ├── train/")
            print("   ├── validation/")
            print("   └── test/")
            print("\n🔧 Solution: Run 'python dataset_organizer.py' first")
            
            retry = input("\nTry different path? (y/n): ").lower().strip()
            if retry != 'y':
                return None
            continue
        
        # Validate the structure further
        if not organize_dataset(dataset_path):
            retry = input("\nTry different path? (y/n): ").lower().strip()
            if retry != 'y':
                return None
            continue
        
        return dataset_path

def main():
    # Get dataset path
    DATASET_PATH = get_dataset_path()
    
    if DATASET_PATH is None:
        print("❌ Training cancelled.")
        sys.exit(1)
    
    # Count images
    count_images(DATASET_PATH)
    
    # Training parameters
    BATCH_SIZE = 32
    EPOCHS = 50
    INPUT_SHAPE = (224, 224, 3)
    
    print("Starting model training...")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Max epochs: {EPOCHS}")
    print(f"Input shape: {INPUT_SHAPE}")
    print("-" * 50)
    
    # Initialize model
    model = PlantDiseaseModel(input_shape=INPUT_SHAPE, num_classes=2)
    
    # Create data generators
    train_dir = os.path.join(DATASET_PATH, 'train')
    val_dir = os.path.join(DATASET_PATH, 'validation')
    test_dir = os.path.join(DATASET_PATH, 'test')
    
    train_generator, val_generator = model.create_data_generators(
        train_dir, val_dir, batch_size=BATCH_SIZE
    )
    
    # Create and train model
    model.create_model()
    
    print("Training started...")
    history = model.train(train_generator, val_generator, epochs=EPOCHS)
    
    # Plot training history
    model.plot_training_history()
    
    # Evaluate on test set
    if os.path.exists(test_dir):
        print("\nEvaluating on test set...")
        test_generator = val_generator.__class__(rescale=1./255).flow_from_directory(
            test_dir,
            target_size=INPUT_SHAPE[:2],
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
        
        model.evaluate_model(test_generator)
    
    # Save the model
    model.save_model('trained_plant_disease_model.h5')
    
    print("\nTraining completed successfully!")
    print("Model saved as 'trained_plant_disease_model.h5'")
    print("You can now use the GUI interface to test predictions.")

if __name__ == "__main__":
    main()
