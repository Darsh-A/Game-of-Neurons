import numpy as np

class GOLLattice:
    def __init__(self, num_layers, units_per_layer, init_alive_prob=0.5, seed=42):
        np.random.seed(seed)

        self.m = num_layers
        self.q = units_per_layer

        # Initialize lattice randomly
        self.L = (np.random.rand(self.m, self.q) < init_alive_prob).astype(np.int32)

    def count_neighbors(self, i, j):
        """Count 8-neighbors in lattice"""
        count = 0

        for di in [-1,0,1]:
            for dj in [-1,0,1]:

                # the own cell is not a neighbor
                if di == 0 and dj == 0:
                    continue

                ni = i + di
                nj = j + dj

                if 0 <= ni < self.m and 0 <= nj < self.q:
                    count += self.L[ni, nj]

        return count

    def step(self):
        """Apply Game of Life rules"""
        new_L = np.zeros_like(self.L)

        for i in range(self.m):
            for j in range(self.q):

                neighbors = self.count_neighbors(i, j)

                if self.L[i,j] == 1:
                    if neighbors == 2 or neighbors == 3:
                        new_L[i,j] = 1
                    else:
                        new_L[i,j] = 0
                else:
                    if neighbors == 3:
                        new_L[i,j] = 1
                    else:
                        new_L[i,j] = 0

        self.L = new_L

    def random_reactivate(self, P=50):
        """
        Randomly activate P inactive cells
        Used when overfitting detected
        """
        zeros = np.argwhere(self.L == 0)

        if len(zeros) == 0:
            return

        chosen = zeros[np.random.choice(len(zeros), min(P, len(zeros)), replace=False)]

        for i,j in chosen:
            self.L[i,j] = 1

    def get_mask_for_layer(self, layer_idx):
        """
        Returns mask for keras layer
        """
        return self.L[layer_idx].astype(np.float32)
