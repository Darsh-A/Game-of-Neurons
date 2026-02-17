import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.dynamic_dropout import DynamicDropoutDense
from src.gol import GOLLattice

def build_dynamic_model():

    # Architecture 1 exact
    num_layers = 3
    units = 512

    gol = GOLLattice(num_layers, units)

    inputs = keras.Input(shape=(32,32,3))
    x = layers.Flatten()(inputs)

    # hidden layers with dynamic dropout
    x = DynamicDropoutDense(512, gol, layer_index=0)(x)
    x = DynamicDropoutDense(512, gol, layer_index=1)(x)
    x = DynamicDropoutDense(512, gol, layer_index=2)(x)

    outputs = layers.Dense(10, activation="softmax")(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model, gol
