import numpy as np

class NeuralNetwork:
    def __init__(self, layer_sizes, lr=0.5):
        np.random.seed(42)  # reproducibility
        self.lr = lr
        self.W = []
        self.b = []

        for i in range(len(layer_sizes) - 1):
            # Xavier init — correct for tanh
            scale = np.sqrt(2.0 / (layer_sizes[i] + layer_sizes[i+1]))
            self.W.append(np.random.randn(layer_sizes[i], layer_sizes[i+1]) * scale)
            self.b.append(np.zeros((1, layer_sizes[i+1])))

    # ── activations ──────────────────────────
    def tanh(self, z):
        return np.tanh(z)

    def tanh_grad(self, z):
        return 1 - np.tanh(z) ** 2

    def softmax(self, z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    # ── forward pass ─────────────────────────
    def forward(self, X):
        self.cache_a = [X]   # activations
        self.cache_z = []    # pre-activations

        a = X
        for i in range(len(self.W)):
            z = a @ self.W[i] + self.b[i]
            self.cache_z.append(z)

            a = self.tanh(z) if i < len(self.W) - 1 else self.softmax(z)
            self.cache_a.append(a)

        return a

    # ── backward pass ─────────────────────────
    def backward(self, y_true):
        m = y_true.shape[0]

        # softmax + cross entropy gradient simplifies to (pred - true)
        dz = self.cache_a[-1] - y_true

        for i in reversed(range(len(self.W))):
            dW = self.cache_a[i].T @ dz / m
            db = dz.mean(axis=0, keepdims=True)

            if i > 0:
                da = dz @ self.W[i].T
                dz = da * self.tanh_grad(self.cache_z[i-1])

            self.W[i] -= self.lr * dW
            self.b[i] -= self.lr * db

    # ── train ────────────────────────────────
    def train(self, X, y, epochs=5000, verbose=True):
        for epoch in range(epochs):
            out = self.forward(X)
            self.backward(y)

            if epoch % 500 == 0 and verbose:
                loss = -np.mean(np.sum(y * np.log(np.clip(out, 1e-9, 1)), axis=1))
                acc  = (out.argmax(axis=1) == y.argmax(axis=1)).mean()
                print(f"Epoch {epoch:5d} | Loss: {loss:.4f} | Acc: {acc:.2%}")

    # ── predict ──────────────────────────────
    def predict(self, X):
        return self.forward(X).argmax(axis=1)

    def accuracy(self, X, y):
        return (self.predict(X) == y.argmax(axis=1)).mean()