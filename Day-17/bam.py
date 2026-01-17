"""Day 17: Bidirectional Associative Memory."""
import numpy as np


class BAM:
    def __init__(self):
        self.M = None

    def store(self, X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        self.M = X.T @ Y
        return self

    @staticmethod
    def _sgn(v, prev):
        return np.where(v > 0, 1.0, np.where(v < 0, -1.0, prev))

    def recall(self, x0, max_iter=20):
        x = np.asarray(x0, float)
        y = self._sgn(x @ self.M, np.ones(self.M.shape[1]))
        for _ in range(max_iter):
            x_new = self._sgn(y @ self.M.T, x)
            y_new = self._sgn(x_new @ self.M, y)
            if np.array_equal(x_new, x) and np.array_equal(y_new, y):
                break
            x, y = x_new, y_new
        return x, y

    def recall_backward(self, y0, max_iter=20):
        y = np.asarray(y0, float)
        x = self._sgn(y @ self.M.T, np.ones(self.M.shape[0]))
        for _ in range(max_iter):
            y_new = self._sgn(x @ self.M, y)
            x_new = self._sgn(y_new @ self.M.T, x)
            if np.array_equal(x_new, x) and np.array_equal(y_new, y):
                break
            x, y = x_new, y_new
        return x, y


if __name__ == "__main__":
    X = [[1, -1, 1, -1, 1, -1], [1, 1, -1, -1, 1, 1], [-1, 1, 1, 1, -1, -1]]
    Y = [[1, 1, -1, -1], [1, -1, 1, -1], [-1, 1, 1, 1]]
    bam = BAM().store(X, Y)
    for x, y in zip(X, Y):
        xr, yr = bam.recall(x)
        print("forward ok:", np.array_equal(yr, y))
    noisy = np.array(X[1], float); noisy[0] *= -1
    print("noisy forward ok:", np.array_equal(bam.recall(noisy)[1], np.array(Y[1])))
    print("backward ok:", np.array_equal(bam.recall_backward(Y[2])[0], np.array(X[2])))
