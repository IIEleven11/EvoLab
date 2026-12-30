"""Neural-network controller evaluated for a whole population at once."""

import itertools

import numpy as np

from evolab.core.genome import RealGenome


class NeuralController:
    """Fully connected tanh network whose weights and biases are the genome."""

    def __init__(self, layers: list[int]):
        if len(layers) < 2 or min(layers) < 1:
            raise ValueError("network needs positive input and output layer sizes")
        self.layers = list(layers)
        length = sum((i + 1) * o for i, o in itertools.pairwise(layers))
        self.genome = RealGenome(length)

    def unpack(self, genomes: np.ndarray):
        """Per-layer (weights, biases) views with shapes (n, in, out) and (n, out)."""
        offset = 0
        layers = []
        for inputs, outputs in zip(self.layers, self.layers[1:]):
            weights = genomes[:, offset : offset + inputs * outputs]
            offset += inputs * outputs
            biases = genomes[:, offset : offset + outputs]
            offset += outputs
            layers.append((weights.reshape(-1, inputs, outputs), biases))
        return layers

    @staticmethod
    def forward(layers, inputs: np.ndarray) -> np.ndarray:
        values = inputs
        for weights, biases in layers:
            values = np.tanh(np.einsum("ni,nio->no", values, weights) + biases)
        return values
