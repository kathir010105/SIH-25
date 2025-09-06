"""
Demonstration script for plant disease detection system
"""
import os
import numpy as np
from plant_disease_model import PlantDiseaseModel

def create_demo_data():
    """Create some demo data for testing"""
    print("Creating demo data...")
    
    # Create a simple synthetic image for demonstration
    demo_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Save demo image
    import cv2
    cv2.imwrite('demo_plant_image.jpg', demo_image)
    print("Demo image created: demo_plant_image.jpg")

def demo_model_creation():
    """Demonstrate model creation and summary"""
    print("\n" + "="*50)
    print("DEMO: Model Architecture")
    print("="*50)
    
    # Create model
    model = PlantDiseaseModel(input_shape=(224, 224, 3), num_classes=2)
    model.create_model()
    
    print("Model created successfully!")
    print(f"Input shape: {model.input_shape}")
    print(f"Number of classes: {model.num_classes}")
    print(f"Class names: {model.class_names}")
    
    # Show model summary
    print("\nModel Summary:")
    model.model.summary()
    
    return model

def demo_prediction():
    """Demonstrate prediction functionality"""
    print("\n" + "="*50)
    print("DEMO: Prediction Functionality")
    print("="*50)
    
    # Create demo image if it doesn't exist
    if not os.path.exists('demo_plant_image.jpg'):
        create_demo_data()
    
    try:
        # Load a trained model if available
        model = PlantDiseaseModel()
        
        if os.path.exists('trained_plant_disease_model.h5'):
            model.load_model('trained_plant_disease_model.h5')
            print("✅ Trained model loaded successfully!")
            
            # Make prediction
            prediction, confidence = model.predict_with_confidence('demo_plant_image.jpg')
            print(f"\nPrediction: {prediction}")
            print(f"Confidence: {confidence:.2%}")
            
        else:
            print("❌ No trained model found.")
            print("Please run 'python train_model.py' first to train the model.")
            
    except Exception as e:
        print(f"Error during prediction demo: {e}")

def main():
    """Main demonstration function"""
    print("🌱 Plant Disease Detection System - Demo")
    print("="*60)
    
    print("\nThis demo will show you:")
    print("1. Model architecture and parameters")
    print("2. Prediction functionality (if model is trained)")
    print("3. System capabilities")
    
    # Demo model creation
    model = demo_model_creation()
    
    # Demo prediction
    demo_prediction()
    
    print("\n" + "="*60)
    print("Demo completed!")
    print("\nNext steps:")
    print("1. Organize your dataset using: python dataset_organizer.py")
    print("2. Train the model using: python train_model.py")
    print("3. Use the GUI interface: python gui_interface.py")
    print("="*60)

if __name__ == "__main__":
    main()
