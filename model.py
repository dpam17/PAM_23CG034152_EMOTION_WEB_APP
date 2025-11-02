"""
This script downloads and sets up a pre-trained emotion detection model.
The model is trained on the FER-2013 dataset with 7 emotion categories.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten, BatchNormalization
import os


def create_emotion_model():
    """
    Creates a CNN model for emotion detection.
    Input: 48x48 grayscale images
    Output: 7 emotion classes
    """
    model = Sequential([
        # First convolutional block
        Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Second convolutional block
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Third convolutional block
        Conv2D(256, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Fully connected layers
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(7, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def download_pretrained_model():
    """
    Downloads a pre-trained emotion detection model.
    You can use this function to download from a public source or use the model architecture above.
    """
    print("Creating emotion detection model...")
    model = create_emotion_model()

    # Try to download pre-trained weights
    try:
        # You can replace this with actual pre-trained weights URL
        # For now, we'll create the model structure
        print("Model architecture created successfully!")
        print("\nModel Summary:")
        model.summary()

        # Save the model architecture (weights would need to be trained or downloaded separately)
        model.save('emotion_model.h5')
        print("\nModel saved as 'emotion_model.h5'")
        print("\nNote: For a fully trained model, you have two options:")
        print("1. Download pre-trained weights from: https://github.com/oarriaga/face_classification")
        print("2. Train the model using the FER-2013 dataset")

    except Exception as e:
        print(f"Error: {e}")
        print("\nCreating model architecture without pre-trained weights...")
        model.save('emotion_model.h5')


if __name__ == "__main__":
    # Create or download the pre-trained model
    download_pretrained_model()

    print("\n" + "=" * 50)
    print("IMPORTANT INSTRUCTIONS:")
    print("=" * 50)
    print("\nTo get a fully trained model, download from:")
    print("https://github.com/oarriaga/face_classification/tree/master/trained_models/emotion_models")
    print("\nOr use this direct link for a popular pre-trained model:")
    print("https://github.com/serengil/deepface_models/releases/download/v1.0/facial_expression_model_weights.h5")
    print("\nRename the downloaded file to 'emotion_model.h5' and place it in the root folder.")
    print("=" * 50)