# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.11", "scikit-learn>=1.10", "scipy>=1.18"]
# ///
"""Check the gradients of src/computed/dl/nets.py against numerical slopes: uv run tools/test_nets.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from computed.dl import nets as N  # noqa: E402

rng = np.random.default_rng(0)


def check(name, f, *arrays):
    """f maps tensors to a tensor. Compare d(sum of weights · f)/d(every input) with nudges in both directions."""
    weights = rng.normal(size=f(*map(N.T, arrays)).shape)

    def total(*values):
        # `+ 0.0` gives each input a history, so that conv() also works out the slope of its pictures
        return (f(*[N.T(v) + 0.0 for v in values]) * weights).sum()

    inputs = [N.T(a) for a in arrays]
    (f(*[t + 0.0 for t in inputs]) * weights).sum().backward()
    worst = 0.0
    for k, a in enumerate(arrays):
        for at in np.ndindex(a.shape):
            up, down = [v.copy() for v in arrays], [v.copy() for v in arrays]
            up[k][at] += 1e-5
            down[k][at] -= 1e-5
            slope = (total(*up).data - total(*down).data) / 2e-5
            worst = max(worst, abs(slope - inputs[k].grad[at]) / max(1, abs(slope)))
    print(f"{'ok  ' if worst < 1e-6 else 'FAIL'} {name}: {worst:.1e}")
    return worst < 1e-6


a, b, c = rng.normal(size=(3, 4)), rng.normal(size=(3, 4)) + 3, rng.normal(size=(4, 2))
seq, pictures, kernels = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 2, 6, 6)), rng.normal(size=(3, 2, 3, 3))
labels = np.array([1, 0, 3])


def norm(x):
    layer = N.BatchNorm(4)
    layer.gamma, layer.beta = N.T([1.0, 2, 0.5, 1]), N.T([0.0, 1, 2, 3])
    return layer(x)


results = [
    check("add, stretched", lambda x, y: x + y, a, b[0]),
    check("multiply", lambda x, y: x * y, a, b[:, :1]),
    check("subtract", lambda x, y: 1 - x - y, a, b),
    check("divide", lambda x, y: x / y, a, b),
    check("matrix product", lambda x, y: x @ y, a, c),
    check("matrix product, many", lambda x, y: x @ y.swap(), seq, seq + 1),
    check("matrix product, stretched", lambda x, y: x @ y, seq, c),
    check("pick rows", lambda x: x[np.array([0, 2, 0])], a),
    check("reshape", lambda x: x.reshape(2, 6), a),
    check("mean", lambda x: x.mean(0), a),
    check("mean, kept", lambda x: x.mean(1, keepdims=True), a),
    *[check(name, lambda x, name=name: N.act(x, name), a) for name in N.ACTIVATIONS],
    check("exp", N.exp, a),
    check("log", N.log, b),
    check("sqrt", N.sqrt, b),
    check("softmax", N.softmax, seq),
    check("concat", lambda x, y: N.concat([x, y]), a, b),
    check("convolution", lambda x, w: N.conv(x, w), pictures, kernels),
    check("convolution, padded", lambda x, w: N.conv(x, w, 1), pictures, kernels),
    check("max pooling", N.max_pool, pictures),
    check("cross-entropy", lambda x: N.cross_entropy(x, labels), a),
    check("cross-entropy, smoothed", lambda x: N.cross_entropy(x, labels, 0.1), a),
    check("binary cross-entropy", lambda x: N.binary_cross_entropy(x, (b > 3) * 1.0), a),
    check("squared error", lambda x: N.squared_error(x, b), a),
    check("batch norm", norm, a),
]

# one training run per optimizer: each must solve XOR
X, y = np.array([(0, 0), (0, 1), (1, 0), (1, 1.0)]), np.array([0, 1, 1, 0])
for name, optimizer in [("SGD", N.SGD(0.3)), ("momentum", N.SGD(0.05, 0.9)), ("RMSProp", N.RMSProp(0.01)),
                        ("Adam", N.Adam(0.02)), ("AdamW", N.Adam(0.02, decay=0.01))]:  # fmt: skip
    net = N.MLP(np.random.default_rng(3), (2, 8, 2), "tanh")
    for _ in range(800):
        loss = N.cross_entropy(net(X), y)
        loss.backward()
        optimizer(net.params)
    results.append(bool(loss.data < 0.05))
    print(f"{'ok  ' if results[-1] else 'FAIL'} {name} learns XOR: loss {loss.data:.4f}")

# batch norm must behave the same after training, given the statistics of all rows
layer, x = N.BatchNorm(4, keep=0.0), rng.normal(3, 2, (500, 4))
results.append(bool(np.allclose(layer(N.T(x)).data, layer(N.T(x), training=False).data)))
print(f"{'ok  ' if results[-1] else 'FAIL'} batch norm, training and inference agree")
sys.exit(not all(results))
