import numpy as np

lattice_history = {}


def train_dynamic(model, gol, x_train, y_train, x_test, y_test, epochs=100, batch_size=512):

    history = {
        "train_acc": [],
        "val_acc": [],
        "train_loss": [],
        "val_loss": []
    }

    best_val_loss = float("inf")
    stagnation_counter = 0

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")

        h = model.fit(
            x_train, y_train,
            validation_data=(x_test, y_test),
            epochs=1,
            batch_size=batch_size,
            verbose=1
        )

        train_acc = h.history["accuracy"][0]
        val_acc = h.history["val_accuracy"][0]
        train_loss = h.history["loss"][0]
        val_loss = h.history["val_loss"][0]

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # ---- Overfitting detection (paper logic)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        # if validation stagnates → reactivate cells
        if stagnation_counter >= 3:
            print("⚠ Overfitting detected → reactivating lattice")
            gol.random_reactivate(P=200)
            stagnation_counter = 0

        # evolve Game of Life each epoch
        gol.step()
        # save lattice snapshots for paper figure
        if epoch+1 in [1,10,20]:
            lattice_history[epoch+1] = gol.L.copy()


    return history, lattice_history
