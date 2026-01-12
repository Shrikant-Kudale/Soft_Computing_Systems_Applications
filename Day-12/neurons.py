"""Day 12: McCulloch-Pitts neuron, Hebbian learning, perceptron training."""
import numpy as np


class MPNeuron:
    def __init__(self, weights, threshold):
        self.w = np.asarray(weights, float)
        self.theta = float(threshold)

    def __call__(self, x):
        return int(np.dot(self.w, x) >= self.theta)


def mp_gate(name):
    return {"AND": MPNeuron([1, 1], 2), "OR": MPNeuron([1, 1], 1), "NOT": MPNeuron([-1], 0),
            "NAND": MPNeuron([-1, -1], -1)}[name]


def hebbian_train(patterns, targets, eta=1.0):
    """Bipolar Hebb rule: w += eta * x * t, bias += eta * t."""
    X = np.asarray(patterns, float)
    t = np.asarray(targets, float)
    w = eta * (X * t[:, None]).sum(axis=0)
    b = eta * t.sum()
    return w, b


class Perceptron:
    def __init__(self, n_inputs, eta=0.1, seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.1, n_inputs)
        self.b = 0.0
        self.eta = eta

    def predict(self, x):
        return (np.asarray(x) @ self.w + self.b >= 0).astype(int)

    def fit(self, X, y, max_epochs=100):
        X, y = np.asarray(X, float), np.asarray(y)
        for epoch in range(1, max_epochs + 1):
            errors = 0
            for xi, ti in zip(X, y):
                err = ti - int(xi @ self.w + self.b >= 0)
                if err != 0:
                    self.w += self.eta * err * xi
                    self.b += self.eta * err
                    errors += 1
            if errors == 0:
                return epoch, True
        return max_epochs, False


if __name__ == "__main__":
    for g in ("AND", "OR", "NAND"):
        gate = mp_gate(g)
        print(g, [gate(x) for x in ([0, 0], [0, 1], [1, 0], [1, 1])])
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    bip = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
    w, b = hebbian_train(bip, [-1, -1, -1, 1])
    print("Hebbian AND weights:", w, "bias:", b, "->", [int(np.dot(w, x) + b >= 0) for x in bip])
    for name, y in (("AND", [0, 0, 0, 1]), ("OR", [0, 1, 1, 1]), ("XOR", [0, 1, 1, 0])):
        p = Perceptron(2)
        epochs, ok = p.fit(X, y)
        print(f"{name:3s}: converged={ok} after {epochs} epochs, predictions={p.predict(np.array(X)).tolist()}")
