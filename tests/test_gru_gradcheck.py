import numpy as np

from backend.prediction.nn import GRUClassifier, sigmoid


def test_gru_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    B, T, D, H = 3, 5, 4, 6
    P = {k: v.astype(np.float64) for k, v in GRUClassifier.init(D, H, rng).items()}
    for k in P:
        P[k] = P[k] + rng.normal(0, 0.1, P[k].shape)
    x = rng.normal(size=(B, T, D))
    mask = np.ones((B, T)); mask[1, 3:] = 0
    y = np.array([1.0, 0.0, 1.0])

    def loss(PP):
        lg, _ = GRUClassifier.forward(PP, x, mask)
        p = sigmoid(lg)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    lg, cache = GRUClassifier.forward(P, x, mask, cache=True)
    G = GRUClassifier.backward(P, (sigmoid(lg) - y) / B, cache, mask)
    eps = 1e-6
    for k in P:
        idx = tuple(rng.integers(0, s) for s in P[k].shape)
        Pp = {kk: vv.copy() for kk, vv in P.items()}; Pp[k][idx] += eps
        Pm = {kk: vv.copy() for kk, vv in P.items()}; Pm[k][idx] -= eps
        num = (loss(Pp) - loss(Pm)) / (2 * eps)
        assert abs(num - G[k][idx]) < 1e-5 + 1e-3 * abs(num), (k, num, G[k][idx])
