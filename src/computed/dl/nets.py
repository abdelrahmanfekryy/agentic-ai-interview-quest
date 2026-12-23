"""A small neural network library in plain NumPy, for the scenes of the deep learning notebook.

A `T` holds an array and remembers how it was made. `loss.backward()` walks back through that history and fills
`.grad` of every tensor: the backpropagation of chapter 5. tools/test_nets.py compares each operation with
numerical slopes.
"""

import numpy as np


def unbroadcast(grad, shape):
    """Add up the slopes of an array that NumPy had stretched to a larger shape."""
    while grad.ndim > len(shape):
        grad = grad.sum(0)
    for axis, n in enumerate(shape):
        if n == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis, keepdims=True)
    return grad


class T:
    """An array with a history."""

    __array_priority__ = 100  # NumPy leaves `array * T` to us

    def __init__(self, data, parents=(), back=None):
        self.data = np.asarray(data, float)
        self.parents, self.back, self.grad = parents, back, None

    @property
    def shape(self):
        return self.data.shape

    def add_grad(self, g):
        g = unbroadcast(g, self.data.shape)
        self.grad = g if self.grad is None else self.grad + g

    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            t, done = stack.pop()
            if done:
                order.append(t)
            elif id(t) not in seen:
                seen.add(id(t))
                stack.append((t, True))
                stack += [(p, False) for p in t.parents]
        self.grad = np.ones_like(self.data)
        for t in reversed(order):
            if t.back and t.grad is not None:
                t.back(t.grad)

    def __add__(self, other):
        other = as_t(other)

        def back(g):
            self.add_grad(g), other.add_grad(g)

        return T(self.data + other.data, (self, other), back)

    def __mul__(self, other):
        other = as_t(other)

        def back(g):
            self.add_grad(g * other.data), other.add_grad(g * self.data)

        return T(self.data * other.data, (self, other), back)

    def __truediv__(self, other):
        other = as_t(other)

        def back(g):
            self.add_grad(g / other.data), other.add_grad(-g * self.data / other.data**2)

        return T(self.data / other.data, (self, other), back)

    def __matmul__(self, other):
        def back(g):
            self.add_grad(g @ other.data.swapaxes(-1, -2)), other.add_grad(self.data.swapaxes(-1, -2) @ g)

        return T(self.data @ other.data, (self, other), back)

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + -as_t(other)

    def __rsub__(self, other):
        return -self + other

    __radd__, __rmul__ = __add__, __mul__

    def __getitem__(self, key):
        def back(g):
            whole = np.zeros_like(self.data)
            np.add.at(whole, key, g)
            self.add_grad(whole)

        return T(self.data[key], (self,), back)

    def reshape(self, *shape):
        return T(self.data.reshape(*shape), (self,), lambda g: self.add_grad(g.reshape(self.data.shape)))

    def swap(self, a=-1, b=-2):
        return T(self.data.swapaxes(a, b), (self,), lambda g: self.add_grad(g.swapaxes(a, b)))

    def sum(self, axis=None, keepdims=False):
        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.add_grad(np.broadcast_to(g, self.data.shape))

        return T(self.data.sum(axis, keepdims=keepdims), (self,), back)

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis, keepdims)
        return total * (total.data.size / self.data.size)

    def map(self, value, slope):
        """Any function applied to each number, given its values and its slopes."""
        return T(value, (self,), lambda g: self.add_grad(g * slope))


def as_t(x):
    return x if isinstance(x, T) else T(x)


# --- activation functions and other maps ---


def erf(x):
    from scipy.special import erf as f

    return f(x)


ACTIVATIONS = {  # name -> (values, slopes)
    "sigmoid": (lambda x: logistic(x), lambda x: logistic(x) * (1 - logistic(x))),
    "tanh": (np.tanh, lambda x: 1 - np.tanh(x) ** 2),
    "relu": (lambda x: np.maximum(x, 0), lambda x: (x > 0) * 1.0),
    "gelu": (
        lambda x: x * (1 + erf(x / np.sqrt(2))) / 2,
        lambda x: (1 + erf(x / np.sqrt(2))) / 2 + x * np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi),
    ),
    "linear": (lambda x: x, lambda x: np.ones_like(x)),
}


def logistic(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def act(x, name):
    value, slope = ACTIVATIONS[name]
    return x.map(value(x.data), slope(x.data))


def relu(x):
    return act(x, "relu")


def tanh(x):
    return act(x, "tanh")


def sigmoid(x):
    return act(x, "sigmoid")


def exp(x):
    y = np.exp(x.data)
    return x.map(y, y)


def log(x):
    return x.map(np.log(x.data), 1 / x.data)


def sqrt(x):
    y = np.sqrt(x.data)
    return x.map(y, 0.5 / y)


def shares(z, axis=-1):
    """Softmax of a plain array."""
    e = np.exp(z - z.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def softmax(x):
    p = shares(x.data)
    return T(p, (x,), lambda g: x.add_grad(p * (g - (g * p).sum(-1, keepdims=True))))


def concat(parts, axis=-1):
    cuts = np.cumsum([p.shape[axis] for p in parts])[:-1]

    def back(g):
        for part, piece in zip(parts, np.split(g, cuts, axis), strict=True):
            part.add_grad(piece)

    return T(np.concatenate([p.data for p in parts], axis), tuple(parts), back)


# --- images: arrays of (examples, channels, height, width) ---


def conv(x, w, pad=0):
    """Slide the kernels w (out, in, k, k) over the images x."""
    k = w.shape[-1]
    padded = np.pad(x.data, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), (2, 3))  # n, in, h, w, k, k
    n, channels, h, v = windows.shape[:4]
    rows = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * v, -1)
    flat = w.data.reshape(w.shape[0], -1)

    def back(g):
        g = g.transpose(0, 2, 3, 1).reshape(n * h * v, -1)
        w.add_grad((g.T @ rows).reshape(w.shape))
        if x.parents or x.back:  # the pictures themselves need no slope
            pieces = (g @ flat).reshape(n, h, v, channels, k, k)
            whole = np.zeros_like(padded)
            for a in range(k):
                for b in range(k):
                    whole[:, :, a : a + h, b : b + v] += pieces[..., a, b].transpose(0, 3, 1, 2)
            x.add_grad(whole[:, :, pad : padded.shape[2] - pad, pad : padded.shape[3] - pad])

    return T((rows @ flat.T).reshape(n, h, v, -1).transpose(0, 3, 1, 2), (x, w), back)


def max_pool(x, size=2):
    n, c, h, v = x.shape
    blocks = x.data.reshape(n, c, h // size, size, v // size, size)
    top = blocks.max((3, 5), keepdims=True)
    first = (blocks == top) / (blocks == top).sum((3, 5), keepdims=True)

    def back(g):
        x.add_grad((first * g[:, :, :, None, :, None]).reshape(x.shape))

    return T(top[:, :, :, 0, :, 0], (x,), back)


# --- losses ---


def cross_entropy(logits, labels, smoothing=0.0):
    """Softmax and cross-entropy in one step: its slope is share − truth (chapter 4)."""
    z = logits.data - logits.data.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    truth = np.eye(z.shape[-1])[labels]
    truth = truth * (1 - smoothing) + smoothing / z.shape[-1]
    n = np.prod(z.shape[:-1])
    return T(-(truth * logp).sum() / n, (logits,), lambda g: logits.add_grad(g * (np.exp(logp) - truth) / n))


def binary_cross_entropy(logits, truth):
    z = logits.data
    loss = np.maximum(z, 0) - z * truth + np.log1p(np.exp(-np.abs(z)))
    return T(loss.mean(), (logits,), lambda g: logits.add_grad(g * (logistic(z) - truth) / z.size))


def squared_error(prediction, truth):
    miss = prediction - truth
    return (miss * miss).mean()


# --- layers ---

GAIN = {"relu": 2.0, "gelu": 2.0, "tanh": 1.0, "sigmoid": 1.0, "linear": 1.0}


class Dense:
    def __init__(self, rng, inputs, outputs, activation="linear", spread=None):
        spread = np.sqrt(GAIN[activation] / inputs) if spread is None else spread  # He or Xavier (chapter 9)
        self.w, self.b = T(rng.normal(0, 1, (inputs, outputs)) * spread), T(np.zeros(outputs))
        self.activation = activation

    def __call__(self, x):
        return act(x @ self.w + self.b, self.activation)

    @property
    def params(self):
        return [self.w, self.b]


class BatchNorm:
    def __init__(self, size, keep=0.9):
        self.gamma, self.beta = T(np.ones(size)), T(np.zeros(size))
        self.mean, self.var, self.keep = np.zeros(size), np.ones(size), keep

    def __call__(self, x, training=True):
        if not training:
            return (x - self.mean) / np.sqrt(self.var + 1e-5) * self.gamma + self.beta
        mean = x.mean(0, keepdims=True)
        gap = x - mean
        var = (gap * gap).mean(0, keepdims=True)
        self.mean = self.keep * self.mean + (1 - self.keep) * mean.data[0]
        self.var = self.keep * self.var + (1 - self.keep) * var.data[0]
        return gap / sqrt(var + 1e-5) * self.gamma + self.beta

    @property
    def params(self):
        return [self.gamma, self.beta]


class MLP:
    """Dense layers of the given sizes, with one activation in between and a linear end."""

    def __init__(self, rng, sizes, activation="relu", spread=None, dropout=0.0):
        self.layers = [Dense(rng, a, b, activation if i < len(sizes) - 2 else "linear", spread)
                       for i, (a, b) in enumerate(zip(sizes, sizes[1:], strict=False))]  # fmt: skip
        self.dropout, self.rng = dropout, rng

    def __call__(self, x, training=False):
        x = as_t(x)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if training and self.dropout and i < len(self.layers) - 1:
                x = x * ((self.rng.random(x.shape) >= self.dropout) / (1 - self.dropout))
        return x

    @property
    def params(self):
        return [p for layer in self.layers for p in layer.params]


# --- optimizers: call the object with the list of parameters after backward() ---


class SGD:
    def __init__(self, rate, momentum=0.0, decay=0.0):
        self.rate, self.momentum, self.decay, self.speed = rate, momentum, decay, {}

    def __call__(self, params):
        for k, p in enumerate(params):
            g = p.grad + self.decay * p.data
            self.speed[k] = g = self.momentum * self.speed.get(k, 0) + g
            p.data = p.data - self.rate * g
            p.grad = None


class RMSProp:
    def __init__(self, rate, beta=0.99):
        self.rate, self.beta, self.square = rate, beta, {}

    def __call__(self, params):
        for k, p in enumerate(params):
            self.square[k] = self.beta * self.square.get(k, 0) + (1 - self.beta) * p.grad**2
            p.data = p.data - self.rate * p.grad / (np.sqrt(self.square[k]) + 1e-8)
            p.grad = None


class Adam:
    """`decay` is decoupled as in AdamW; `l2` goes through the gradient as in the older version."""

    def __init__(self, rate, b1=0.9, b2=0.999, decay=0.0, l2=0.0):
        self.rate, self.b1, self.b2, self.decay, self.l2 = rate, b1, b2, decay, l2
        self.m, self.v, self.t = {}, {}, 0

    def __call__(self, params):
        self.t += 1
        for k, p in enumerate(params):
            g = p.grad + self.l2 * p.data
            self.m[k] = self.b1 * self.m.get(k, 0) + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v.get(k, 0) + (1 - self.b2) * g**2
            m, v = self.m[k] / (1 - self.b1**self.t), self.v[k] / (1 - self.b2**self.t)
            p.data = p.data * (1 - self.rate * self.decay) - self.rate * m / (np.sqrt(v) + 1e-8)
            p.grad = None


def clip(params, limit):
    """Shrink all slopes together so that the length of the whole gradient is at most `limit`."""
    size = np.sqrt(sum((p.grad**2).sum() for p in params))
    for p in params:
        p.grad = p.grad * min(1, limit / (size + 1e-12))
    return size


def batches(rng, n, size):
    """Endless random batches; every epoch sees each row once."""
    while True:
        order = rng.permutation(n)
        for at in range(0, n - size + 1, size):
            yield order[at : at + size]


# --- data ---


def digits(seed=0, train=1300):
    """1,797 real handwritten digits of 8 × 8 pixels, values 0 to 1, split into two parts."""
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng(seed).permutation(len(X))
    X, y = X[order] / 16, y[order]
    return X[:train], y[:train], X[train:], y[train:]


def spirals(rng, n, noise=0.12, turns=1.5):
    """Two interleaved spirals with n points each."""
    t = np.sqrt(rng.uniform(0.02, 1, (2, n))) * turns * 2 * np.pi
    X = np.concatenate([np.c_[s * t[k] * np.cos(t[k]), s * t[k] * np.sin(t[k])] for k, s in enumerate((1, -1))])
    X = X / (turns * 2 * np.pi) * 2 + rng.normal(0, noise / 2, (2 * n, 2))
    return X, np.repeat([0, 1], n)


def accuracy(net, X, y):
    return (net(X).data.argmax(-1) == y).mean()
