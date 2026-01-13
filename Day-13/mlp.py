"""Day 13: multi-layer perceptron with backpropagation, momentum, adaptive lr."""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


class MLP:
    def __init__(self, sizes, lr=0.1, momentum=0.9, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros((1, b)) for b in sizes[1:]]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.lr, self.mu = lr, momentum

    def forward(self, X):
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(sigmoid(z) if i == len(self.W) - 1 else np.tanh(z))
        return acts

    def loss(self, X, y):
        p = np.clip(self.forward(X)[-1], 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def backward(self, acts, y):
        n = y.shape[0]
        delta = (acts[-1] - y) / n                       # sigmoid + cross-entropy
        gW, gb = [], []
        for l in range(len(self.W) - 1, -1, -1):
            gW.insert(0, acts[l].T @ delta)
            gb.insert(0, delta.sum(axis=0, keepdims=True))
            if l > 0:
                delta = (delta @ self.W[l].T) * (1.0 - acts[l] ** 2)   # tanh'
        return gW, gb

    def step(self, gW, gb):
        for i in range(len(self.W)):
            self.vW[i] = self.mu * self.vW[i] - self.lr * gW[i]
            self.vb[i] = self.mu * self.vb[i] - self.lr * gb[i]
            self.W[i] += self.vW[i]
            self.b[i] += self.vb[i]

    def fit(self, X, y, epochs=2000, verbose=500):
        prev, history = np.inf, []
        for e in range(1, epochs + 1):
            acts = self.forward(X)
            self.step(*self.backward(acts, y))
            cur = self.loss(X, y)
            # bold-driver adaptive learning rate
            self.lr = min(self.lr * 1.02, 1.0) if cur < prev else max(self.lr * 0.7, 1e-4)
            prev = cur
            history.append(cur)
            if verbose and e % verbose == 0:
                print(f"epoch {e:5d}  loss={cur:.4f}  lr={self.lr:.4f}")
        return history

    def predict(self, X):
        return (self.forward(X)[-1] >= 0.5).astype(int)


if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([[0], [1], [1], [0]], float)
    net = MLP([2, 4, 1], lr=0.3, momentum=0.8, seed=1)
    net.fit(X, y, epochs=3000, verbose=1000)
    print("XOR predictions:", net.predict(X).ravel().tolist())
