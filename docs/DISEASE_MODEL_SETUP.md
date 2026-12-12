
# Plant Disease Detection Setup

## Dataset
PlantVillage dataset.

https://github.com/spMohanty/PlantVillage-Dataset

## Installation

Install TensorFlow:

pip install -r requirements-disease.txt

## Dataset Structure

data/
  PlantVillage/
    Tomato___healthy/
    Tomato___Early_blight/
    Potato___healthy/
    Potato___Early_blight/

Each folder should contain the corresponding leaf images.

## Model Training

Run:

python training/train_disease_cnn.py

## Model Architecture

- MobileNetV2
- Transfer Learning
- Global Average Pooling
- Dropout
- Softmax Classification

## Output Files

models/plant_disease.keras

models/disease_labels.json

## Important
Test the trained model on independent field photographs before making real-world disease claims.
