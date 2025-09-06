"""
Dataset organization utility for plant disease detection
This script helps organize your dataset into the required structure
"""
import os
import shutil
import random
from pathlib import Path

def organize_dataset(source_path, output_path, split_ratios=(0.7, 0.2, 0.1)):
    """
    Organize dataset into train/validation/test splits
    
    Args:
        source_path: Path to source dataset
        output_path: Path where organized dataset will be created
        split_ratios: Tuple of (train, validation, test) ratios
    """
    
    # Ensure splits sum to 1.0
    train_ratio, val_ratio, test_ratio = split_ratios
    assert abs(sum(split_ratios) - 1.0) < 0.001, "Split ratios must sum to 1.0"
    
    # Create output directory structure
    splits = ['train', 'validation', 'test']
    classes = ['healthy', 'diseased']
    
    for split in splits:
        for cls in classes:
            os.makedirs(os.path.join(output_path, split, cls), exist_ok=True)
    
    print(f"Created directory structure in: {output_path}")
    
    # Process each class
    for cls in classes:
        class_path = os.path.join(source_path, cls)
        
        if not os.path.exists(class_path):
            print(f"Warning: Class directory '{cls}' not found in source dataset")
            continue
        
        # Get all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']:
            image_files.extend(Path(class_path).glob(ext))
            image_files.extend(Path(class_path).glob(ext.upper()))
        
        if not image_files:
            print(f"Warning: No images found in '{cls}' directory")
            continue
        
        # Shuffle files
        random.shuffle(image_files)
        
        # Calculate split indices
        n_files = len(image_files)
        train_end = int(n_files * train_ratio)
        val_end = train_end + int(n_files * val_ratio)
        
        # Split files
        train_files = image_files[:train_end]
        val_files = image_files[train_end:val_end]
        test_files = image_files[val_end:]
        
        # Copy files to respective directories
        splits_data = [
            ('train', train_files),
            ('validation', val_files),
            ('test', test_files)
        ]
        
        for split_name, files in splits_data:
            for file_path in files:
                dest_path = os.path.join(output_path, split_name, cls, file_path.name)
                shutil.copy2(file_path, dest_path)
        
        print(f"Class '{cls}': {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")

def create_sample_structure():
    """Create a sample directory structure guide"""
    sample_structure = """
Expected dataset structure:

Option 1 - Unorganized dataset (this script will organize it):
source_dataset/
├── healthy/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── diseased/
    ├── image1.jpg
    ├── image2.jpg
    └── ...

Option 2 - Pre-organized dataset:
dataset/
├── train/
│   ├── healthy/
│   │   ├── image1.jpg
│   │   └── ...
│   └── diseased/
│       ├── image1.jpg
│       └── ...
├── validation/
│   ├── healthy/
│   └── diseased/
└── test/
    ├── healthy/
    └── diseased/
    """
    return sample_structure

def get_user_input():
    """Get dataset path from user with multiple input methods"""
    print("\n🌱 Simple Dataset Setup")
    print("=" * 40)
    
    print("\nOption 1: Drag and drop your dataset folder here and press Enter")
    print("Option 2: Type the full path to your dataset folder")
    print("Option 3: Browse and select (coming soon)")
    
    print("\nYour dataset should contain:")
    print("📁 your_dataset_folder/")
    print("   ├── healthy/    (put all healthy plant images here)")
    print("   └── diseased/   (put all diseased plant images here)")
    
    while True:
        print("\n" + "-" * 50)
        user_input = input("📂 Enter your dataset path: ").strip()
        
        # Remove quotes if user copied path with quotes
        user_input = user_input.strip('"\'')
        
        # Convert to proper path format
        source_path = os.path.normpath(user_input)
        
        if not os.path.exists(source_path):
            print(f"❌ Path not found: {source_path}")
            retry = input("Try again? (y/n): ").lower().strip()
            if retry != 'y':
                return None, None
            continue
        
        # Check if it has healthy/diseased folders
        healthy_path = os.path.join(source_path, 'healthy')
        diseased_path = os.path.join(source_path, 'diseased')
        
        if not os.path.exists(healthy_path) or not os.path.exists(diseased_path):
            print(f"\n❌ Missing folders in: {source_path}")
            print("Expected structure:")
            print(f"   {source_path}/")
            print("   ├── healthy/")
            print("   └── diseased/")
            
            fix_choice = input("\nWould you like to:\n1. Try a different path\n2. Exit\nChoice (1/2): ").strip()
            if fix_choice == '1':
                continue
            else:
                return None, None
        
        # Count images
        healthy_count = len([f for f in os.listdir(healthy_path) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
        diseased_count = len([f for f in os.listdir(diseased_path) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
        
        print(f"\n✅ Dataset found!")
        print(f"📊 Healthy images: {healthy_count}")
        print(f"📊 Diseased images: {diseased_count}")
        print(f"📊 Total images: {healthy_count + diseased_count}")
        
        if healthy_count < 50 or diseased_count < 50:
            print("\n⚠️  Warning: Very few images detected. For best results, use at least 100 images per class.")
        
        # Auto-generate output path
        parent_dir = os.path.dirname(source_path)
        dataset_name = os.path.basename(source_path)
        output_path = os.path.join(parent_dir, f"{dataset_name}_organized")
        
        print(f"\n📁 Organized dataset will be saved to:")
        print(f"   {output_path}")
        
        confirm = input(f"\nProceed with organization? (y/n): ").lower().strip()
        if confirm == 'y':
            return source_path, output_path
        else:
            return None, None

def main():
    print("🌱 Plant Disease Dataset Organizer")
    print("=" * 50)
    print("This tool will organize your dataset for training!")
    
    # Get user input
    source_path, output_path = get_user_input()
    
    if source_path is None:
        print("\n❌ Setup cancelled.")
        return
    
    # Check if output path exists
    if os.path.exists(output_path):
        print(f"\n⚠️  Output folder already exists: {output_path}")
        overwrite = input("Overwrite existing folder? (y/n): ").lower().strip()
        if overwrite != 'y':
            print("❌ Operation cancelled.")
            return
        # Remove existing directory
        shutil.rmtree(output_path)
    
    print(f"\n🔄 Organizing dataset...")
    print("This may take a few moments...")
    
    try:
        organize_dataset(source_path, output_path)
        print(f"\n✅ SUCCESS! Dataset organized!")
        print(f"📁 Organized dataset location:")
        print(f"   {output_path}")
        print(f"\n🎯 Next step: Run training")
        print(f"   python train_model.py")
        print(f"   (When asked for dataset path, use: {output_path})")
        
    except Exception as e:
        print(f"\n❌ Error organizing dataset: {e}")
        print("Please check your dataset structure and try again.")

if __name__ == "__main__":
    main()
