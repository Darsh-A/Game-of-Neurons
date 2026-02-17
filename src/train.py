import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np



def train_model(x_train, y_train, x_test, y_test, epochs=100, batch_size=512):
    """
    Trains a Neural Network on the Cifar-10 Dataset
    Args:
    x_train: Training images
    y_train: Training labels
    x_test: Test images
    y_test: Test labels

    Returns:
    history: Training history of the model
    """
    tf.random.set_seed(42)
    np.random.seed(42)

    # Normalize the data
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    y_train = y_train.flatten()
    y_test = y_test.flatten()


    # Base Model
    model = keras.Sequential([
        layers.Flatten(input_shape=(32, 32, 3)),
        
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5), # Baseline  Dropout rate of 0.5

        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),

        layers.Dense(512, activation='relu'),

        layers.Dense(10, activation='softmax')
    ])

    # Compile the model
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # Train the model
    history = model.fit(
        x_train, 
        y_train, 
        epochs=epochs, 
        batch_size=batch_size, 
        validation_data=(x_test, y_test)
    )

    return history