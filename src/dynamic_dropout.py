import tensorflow as tf
from tensorflow.keras import layers

class DynamicDropoutDense(layers.Layer):
    def __init__(self, units, gol_lattice, layer_index, activation="relu"):
        super().__init__()
        self.units = units
        self.gol = gol_lattice
        self.layer_index = layer_index
        self.activation = tf.keras.activations.get(activation)

        self.dense = layers.Dense(units, use_bias=True)

    def call(self, inputs, training=False):
        z = self.dense(inputs)

        if training:
            # get lattice mask for this layer
            L = self.gol.get_mask_for_layer(self.layer_index)

            # convert to tensor
            L = tf.convert_to_tensor(L, dtype=tf.float32)

            # reshape for batch broadcast
            L = tf.reshape(L, (1, -1))

            # apply mask EXACT as paper: z * (1 - L)
            z = z * (1.0 - L)

        if self.activation is not None:
            z = self.activation(z)

        return z
