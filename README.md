# Intel Image Classification

## Project Overview
This notebook implements an image classification model using a pre-trained MobileNetV2 architecture, fine-tuned for the Intel Image Classification dataset (from Kaggle). The goal is to classify images into one of six categories: 'buildings', 'forest', 'glacier', 'mountain', 'sea', and 'street'.

## Setup and Installation
To run this notebook, you will need the following Python packages. You can install them using the `requirements.txt` file generated previously:

```bash
pip install -r requirements.txt
```

Additionally, you will need to download the dataset from Kaggle. Ensure you have your `kaggle.json` file properly configured for Kaggle API access.

## Dataset
The dataset used is the "Intel Image Classification" dataset, available on Kaggle. It contains images across 6 distinct categories.

## Model Architecture
The model is built using Transfer Learning with MobileNetV2 as the base model. The architecture consists of:
- **Base Model**: MobileNetV2 (pre-trained on ImageNet), with its top layers removed (`include_top=False`).
- **Pooling Layer**: `GlobalAveragePooling2D` to reduce feature dimensions.
- **Dense Layers**: A `Dense` layer with 1024 units and ReLU activation, followed by a `Dropout` layer (0.6).
- **Output Layer**: A final `Dense` layer with 6 units (corresponding to the 6 classes) and 'softmax' activation for multi-class classification.

## Training Process
1. **Data Augmentation**: `ImageDataGenerator` was used for real-time data augmentation (rescaling, rotation, shifts, shear, zoom, horizontal flip, brightness adjustments).
2. **Transfer Learning (Initial Training)**: The pre-trained MobileNetV2 layers were initially frozen (`base_model.trainable = False`), and a new classification head was trained for 25 epochs using Adam optimizer with a learning rate of 0.0001. Early stopping was applied with a patience of 5 epochs based on validation accuracy.
3. **Fine-Tuning**: The `base_model` was then unfrozen, and the model was fine-tuned for an additional 50 epochs with a very low learning rate (1e-5) using the Adam optimizer. Early stopping was again used with a patience of 8 epochs.

## Results
After fine-tuning, the model achieved the following performance on the test set:
- **Test Accuracy**: 92.10%
- **Test Loss**: 0.2223

## Model Export
The trained model has been exported in multiple formats for deployment:
- **SavedModel**: `./saved_model`
- **TF-Lite**: `./model.tflite`
- **TensorFlow.js**: `./tfjs_model`

A `label.txt` file containing the class names (`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`) is also generated for use with the exported models.
