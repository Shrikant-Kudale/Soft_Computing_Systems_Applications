"""Day 12: why XOR defeats one neuron and how two layers fix it."""
import numpy as np
from neurons import MPNeuron, Perceptron

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)


def separable(y, trials=5, max_epochs=200):
    """Empirical test: does a perceptron converge from several random starts?"""
    return any(Perceptron(2, seed=s).fit(X, y, max_epochs)[1] for s in range(trials))


def xor_two_layer(x):
    """XOR = AND(OR(x1,x2), NAND(x1,x2)) built from McCulloch-Pitts neurons."""
    h1 = MPNeuron([1, 1], 1)(x)
    h2 = MPNeuron([-1, -1], -1)(x)
    return MPNeuron([1, 1], 2)([h1, h2])


if __name__ == "__main__":
    gates = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "NAND": [1, 1, 1, 0], "XOR": [0, 1, 1, 0], "XNOR": [1, 0, 0, 1]}
    for name, y in gates.items():
        print(f"{name:5s} linearly separable: {separable(y)}")
    print("Two-layer XOR:", [xor_two_layer(x) for x in X.tolist()])
