import matplotlib.pyplot as plt
import numpy as np

def plot_training_curves(history):
    epochs = range(1, len(history["train_acc"]) + 1)

    plt.figure(figsize=(12,5))

    # accuracy
    plt.subplot(1,2,1)
    plt.plot(epochs, history["train_acc"], label="Train")
    plt.plot(epochs, history["val_acc"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()

    # loss
    plt.subplot(1,2,2)
    plt.plot(epochs, history["train_loss"], label="Train")
    plt.plot(epochs, history["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()

def plot_accuracy_bars(history):

    train_final = history["train_acc"][-1] * 100
    val_final = history["val_acc"][-1] * 100

    labels = ["DD (Ours)"]
    train_vals = [train_final]
    val_vals = [val_final]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(6,5))
    plt.bar(x - width/2, train_vals, width, label="Training")
    plt.bar(x + width/2, val_vals, width, label="Validation")

    plt.ylabel("Accuracy (%)")
    plt.title("Paper Fig 3 Replica — Accuracy")
    plt.xticks(x, labels)
    plt.legend()

    plt.show()

def plot_loss_bars(history):

    train_final = history["train_loss"][-1]
    val_final = history["val_loss"][-1]

    labels = ["DD (Ours)"]
    train_vals = [train_final]
    val_vals = [val_final]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(6,5))
    plt.bar(x - width/2, train_vals, width, label="Training")
    plt.bar(x + width/2, val_vals, width, label="Validation")

    plt.ylabel("Loss")
    plt.title("Paper Fig 4 Replica — Loss")
    plt.xticks(x, labels)
    plt.legend()

    plt.show()

def plot_lattice_evolution(lattice_history):
    """
    Better visualization of lattice evolution
    """

    import matplotlib.pyplot as plt
    import numpy as np

    keys = sorted(lattice_history.keys())
    n = len(keys)

    plt.figure(figsize=(14,4))

    for i, epoch in enumerate(keys):
        lattice = lattice_history[epoch]

        # upscale vertically so 3 rows become visible
        upscale = np.repeat(lattice, 40, axis=0)

        plt.subplot(1, n, i+1)
        plt.imshow(upscale, cmap="binary", aspect="auto")
        plt.title(f"Lattice epoch {epoch}")
        plt.xlabel("Units")
        plt.ylabel("Layer")
        plt.xticks([])
        plt.yticks([])

    plt.tight_layout()
    plt.show()


def print_final_metrics(history):

    train_acc = history["train_acc"][-1] * 100
    val_acc = history["val_acc"][-1] * 100
    train_loss = history["train_loss"][-1]
    val_loss = history["val_loss"][-1]

    gap = train_acc - val_acc

    print("\n===== FINAL RESULTS =====")
    print(f"Train Accuracy: {train_acc:.2f}%")
    print(f"Val Accuracy:   {val_acc:.2f}%")
    print(f"Generalization gap: {gap:.2f}%")
    print(f"Train Loss: {train_loss:.4f}")

def print_lattice_stats(lattice_history):

    for epoch, L in lattice_history.items():
        alive = L.sum()
        total = L.size
        print(f"Epoch {epoch}: active neurons {alive}/{total} ({alive/total:.2%})")
