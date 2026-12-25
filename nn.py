import numpy as np

from engine import Tensor


class Linear:
    def __init__(self, n_in, n_out, rng):
        self.W = Tensor(rng.normal(size=(n_in, n_out)) * np.sqrt(2 / n_in))
        self.b = Tensor(np.zeros(n_out))

    def __call__(self, x):
        return x @ self.W + self.b


class MLP:
    def __init__(self, sizes):
        rng = np.random.default_rng(0)
        self.layers = [Linear(a, b, rng) for a, b in zip(sizes[:-1], sizes[1:])]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = layer(x).relu()
        return self.layers[-1](x)

    def parameters(self):
        return [p for layer in self.layers for p in (layer.W, layer.b)]


def cross_entropy(logits, y):
    n, n_classes = logits.data.shape
    one_hot = np.eye(n_classes)[y]
    z = logits - logits.data.max(axis=1, keepdims=True)
    log_total = z.exp().sum(axis=1).log()
    correct = (z * one_hot).sum(axis=1)
    return (log_total - correct).sum() * (1 / n)


class Adam:
    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * p.grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * p.grad ** 2
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
