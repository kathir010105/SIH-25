"""
Debug script to check class mappings and model predictions
"""
import os
import numpy as np
from plant_disease_model import PlantDiseaseModel
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def check_class_mapping(dataset_path):
    """Check how classes are mapped in the data generator"""
    print("🔍 Checking class mapping...")
    
    train_dir = os.path.join(dataset_path, 'train')
    
    if not os.path.exists(train_dir):
        print(f"❌ Train directory not found: {train_dir}")
        return None
    
    # Create a simple data generator to check class indices
    datagen = ImageDataGenerator(rescale=1./255)
    
    generator = datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=1,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"📊 Class indices from data generator:")
    print(f"   {generator.class_indices}")
    
    print(f"📊 Classes found in order:")
    class_names = list(generator.class_indices.keys())
    for i, name in enumerate(class_names):
        print(f"   Index {i}: {name}")
    
    return generator.class_indices

def check_model_metadata():
    """Check saved model metadata"""
    print("\n🔍 Checking model metadata...")
    
    try:
        import json
        with open('model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        print(f"📊 Saved model class names:")
        for i, name in enumerate(metadata['class_names']):
            print(f"   Index {i}: {name}")
        
        return metadata['class_names']
    except FileNotFoundError:
        print("❌ No model metadata found")
        return None

def test_prediction_logic():
    """Test the prediction logic step by step"""
    print("\n🔍 Testing prediction logic...")
    
    # Check if model exists
    model_path = 'trained_plant_disease_model.h5'
    if not os.path.exists(model_path):
        model_path = 'best_plant_disease_model.h5'
    
    if not os.path.exists(model_path):
        print("❌ No trained model found")
        return
    
    # Load model
    model = PlantDiseaseModel()
    model.load_model(model_path)
    
    print(f"📊 Model class names: {model.class_names}")
    
    # Create a dummy prediction to see the output format
    dummy_input = np.random.rand(1, 224, 224, 3)
    prediction = model.model.predict(dummy_input, verbose=0)
    
    print(f"📊 Prediction shape: {prediction.shape}")
    print(f"📊 Sample prediction values: {prediction[0]}")
    print(f"📊 Argmax (predicted class index): {np.argmax(prediction)}")
    print(f"📊 Max confidence: {np.max(prediction):.3f}")

def main():
    print("🔧 Plant Disease Model Debug Tool")
    print("=" * 50)
    
    # Get dataset path
    dataset_path = input("Enter your organized dataset path: ").strip().strip('"\'')
    dataset_path = os.path.normpath(dataset_path)
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path not found: {dataset_path}")
        return
    
    # Check class mapping
    class_indices = check_class_mapping(dataset_path)
    
    # Check model metadata
    model_class_names = check_model_metadata()
    
    # Test prediction logic
    test_prediction_logic()
    
    print("\n" + "=" * 50)
    print("🎯 DIAGNOSIS:")
    
    if class_indices:
        print(f"Data generator assigns:")
        for class_name, index in class_indices.items():
            print(f"   '{class_name}' → Index {index}")
    
    if model_class_names:
        print(f"Model expects:")
        for i, name in enumerate(model_class_names):
            print(f"   Index {i} → '{name}'")
    
    # Check for mismatch
    if class_indices and model_class_names:
        data_order = sorted(class_indices.keys())
        model_order = [name.lower() for name in model_class_names]
        
        print(f"\nData folder order: {data_order}")
        print(f"Model expects order: {model_order}")
        
        if data_order != model_order:
            print("\n❌ MISMATCH DETECTED!")
            print("This explains why predictions are inverted!")
            print("\n🔧 SOLUTION NEEDED:")
            print("1. Fix class name mapping in the model")
            print("2. Or reorganize dataset folders")
        else:
            print("\n✅ Class mappings look correct")
            print("The issue might be elsewhere...")

if __name__ == "__main__":
    main()

