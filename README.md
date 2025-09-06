# Plant Disease Detection System 🌱

A robust deep learning system for detecting diseases in plant images using Convolutional Neural Networks (CNN). The model is designed to be accurate but not overconfident, with proper regularization to prevent overfitting.

## Features

- **Robust CNN Architecture**: Custom CNN with batch normalization, dropout, and L2 regularization
- **Anti-Overfitting Measures**: Multiple regularization techniques and early stopping
- **Confidence-Based Predictions**: Model reports uncertainty when confidence is low
- **Simple GUI Interface**: Easy-to-use graphical interface for image analysis
- **Comprehensive Training Pipeline**: Automated training with validation monitoring
- **Dataset Organization Tools**: Utility to organize your dataset properly

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Organize Your Dataset

If you have an unorganized dataset, use the dataset organizer:

```bash
python dataset_organizer.py
```

Expected dataset structure:

```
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
```

### 3. Train the Model

```bash
python train_model.py
```

This will:

- Create and train the CNN model
- Apply data augmentation and regularization
- Monitor training with validation metrics
- Save the best model automatically
- Generate training plots and evaluation metrics

### 4. Use the GUI Interface

```bash
python gui_interface.py
```

The GUI allows you to:

- Load plant images
- Get instant disease predictions
- View confidence scores
- Get uncertainty warnings for low-confidence predictions

## Model Architecture

The CNN model includes:

- **4 Convolutional Blocks**: Progressive feature extraction (32→64→128→256 filters)
- **Batch Normalization**: Stable training and faster convergence
- **Dropout Layers**: Prevent overfitting (25% in conv layers, 50% in dense layers)
- **L2 Regularization**: Weight decay in dense layers
- **Global Average Pooling**: Reduce parameters and overfitting
- **Dense Layers**: Final classification with proper regularization

## Regularization Techniques

To ensure the model is accurate but not overconfident:

1. **Data Augmentation**: Rotation, shifting, shearing, zooming, flipping
2. **Dropout**: Random neuron deactivation during training
3. **Batch Normalization**: Normalize inputs to each layer
4. **L2 Regularization**: Penalty on large weights
5. **Early Stopping**: Stop training when validation loss stops improving
6. **Learning Rate Scheduling**: Reduce learning rate on plateau
7. **Confidence Thresholding**: Report uncertainty for low-confidence predictions

## Model Performance Monitoring

The system tracks multiple metrics:

- **Accuracy**: Overall correctness
- **Precision**: True positive rate
- **Recall**: Sensitivity to disease detection
- **Loss**: Training and validation loss curves
- **Confusion Matrix**: Detailed classification results

## File Structure

```
plant_disease_detection/
├── requirements.txt              # Python dependencies
├── plant_disease_model.py        # Main model class
├── train_model.py               # Training script
├── gui_interface.py             # GUI application
├── dataset_organizer.py         # Dataset organization utility
├── README.md                    # This file
└── your_dataset/               # Your plant disease dataset
    ├── train/
    ├── validation/
    └── test/
```

## Usage Examples

### Training a Model

```python
from plant_disease_model import PlantDiseaseModel

# Initialize model
model = PlantDiseaseModel(input_shape=(224, 224, 3), num_classes=2)

# Create data generators
train_gen, val_gen = model.create_data_generators('dataset/train', 'dataset/validation')

# Train model
model.create_model()
history = model.train(train_gen, val_gen, epochs=50)

# Save model
model.save_model('my_plant_model.h5')
```

### Making Predictions

```python
# Load trained model
model = PlantDiseaseModel()
model.load_model('my_plant_model.h5')

# Predict with confidence
prediction, confidence = model.predict_with_confidence('test_image.jpg')
print(f"Prediction: {prediction}, Confidence: {confidence:.2%}")
```

## Model Validation

The model uses several validation techniques:

1. **Train/Validation/Test Split**: 70%/20%/10% split
2. **Cross-validation**: Monitor validation metrics during training
3. **Early Stopping**: Prevent overfitting
4. **Confidence Thresholding**: Flag uncertain predictions
5. **Confusion Matrix**: Detailed performance analysis

## Best Practices

1. **Dataset Quality**: Use high-quality, diverse images
2. **Balanced Classes**: Ensure roughly equal numbers of healthy/diseased images
3. **Image Preprocessing**: Consistent image sizes and normalization
4. **Regular Validation**: Monitor model performance on unseen data
5. **Confidence Thresholds**: Don't trust predictions with low confidence

## Troubleshooting

### Common Issues:

1. **Model Not Found Error**: Train the model first using `train_model.py`
2. **Dataset Structure Error**: Use `dataset_organizer.py` to organize your dataset
3. **Memory Issues**: Reduce batch size in training configuration
4. **Low Accuracy**: Ensure dataset quality and sufficient training data

### Performance Tips:

1. **More Data**: Larger datasets generally improve performance
2. **Data Augmentation**: Helps with limited datasets
3. **Transfer Learning**: Consider using pre-trained models for better performance
4. **Hyperparameter Tuning**: Adjust learning rate, batch size, and model architecture

## Contributing

Feel free to contribute to this project by:

- Improving the model architecture
- Adding new features to the GUI
- Enhancing the training pipeline
- Adding support for more plant diseases

## License

This project is open source and available under the MIT License.
