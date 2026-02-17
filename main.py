from src.dataset import load_cifar10_data
from src.model import build_dynamic_model
from src.train_dynamic import train_dynamic

x_train, y_train, x_test, y_test = load_cifar10_data()

# normalize
x_train = x_train.astype("float32")/255.0
x_test = x_test.astype("float32")/255.0
y_train = y_train.flatten()
y_test = y_test.flatten()

model, gol = build_dynamic_model()

history, lattice_history = train_dynamic(
    model, gol,
    x_train, y_train,
    x_test, y_test,
    epochs=100,
    batch_size=512
)

from src.plots import (
    plot_training_curves,
    plot_accuracy_bars,
    plot_loss_bars,
    plot_lattice_evolution,
    print_final_metrics
)

print_final_metrics(history)
plot_training_curves(history)
plot_accuracy_bars(history)
plot_loss_bars(history)
plot_lattice_evolution(lattice_history)
