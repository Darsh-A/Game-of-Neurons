import tensorflow as tf

def load_cifar10_data():
    """
    Downloads and Loads the Cifar=10 Dataset
    Returns:
    x_train: Training images
    y_train: Training labels
    x_test: Test images
    y_test: Test labels

    Note: Consits of 32x32 'color' images
    """

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    return x_train, y_train, x_test, y_test
