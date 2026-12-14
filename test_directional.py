"""Independent checks on the transform, noise generator, derivatives and loss."""

import unittest

import numpy as np
from scipy.fft import dctn
from directional import design, moments, contrast, normal_equations, direct
from benchmark import MODELS, noise


class TestDirectional(unittest.TestCase):
    def test_mirror_and_moment(self):
        rng = np.random.default_rng(111)
        for k in (2, 8, 16, 32):
            z = rng.normal(size=(k, k))
            T = lambda a: dctn(a, norm="ortho") ** 2
            np.testing.assert_allclose(T(z), T(z[:, ::-1]), atol=1e-13)
            np.testing.assert_allclose(
                moments(z)[[0, 1, 3, 2]], moments(z[:, ::-1]), atol=1e-13
            )
        # Directly transform the analytic stationary 2x2 covariance.
        p, q = 0.30, 0.10
        S = np.eye(4)
        S[0, 3] = S[3, 0] = p
        S[1, 2] = S[2, 1] = q
        D = dctn(np.eye(4).reshape(4, 2, 2), axes=(1, 2), norm="ortho").reshape(4, 4).T
        R = D @ S @ D.T
        np.testing.assert_allclose(np.diag(R), [1.2, 0.8, 0.8, 1.2])
        self.assertAlmostEqual(-R[1, 2], (p - q) / 2)

    def test_noise(self):
        rng = np.random.default_rng(234)
        for model in MODELS:
            z, truth = noise(model, 800, rng)
            self.assertAlmostEqual(np.mean(z * z), 1, delta=0.01)
            for func in (moments, direct):
                np.testing.assert_allclose(func(z), truth, atol=0.01)
            if model == "lag2":
                self.assertAlmostEqual(
                    np.mean(z[:-2, :-2] * z[2:, 2:]), 0.4, delta=0.01
                )

    def test_derivative_and_loss(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(2, 7, size=(10, 11))
        z, lags = noise("mixed", 11, rng)
        z = z[:10]
        y = x + z
        F, a = design(y)
        h = np.array([lags, lags[[0, 1, 3, 2]]])
        G, b, w, s = normal_equations(F, a, h)
        # Compute J_F contracted with each center's full covariance row.
        L = [(0, 0, 1), (1, 1, 0.3), (-1, -1, 0.3), (1, -1, 0.1), (-1, 1, 0.1)]
        eps = 1e-5
        numerical = np.zeros_like(F)
        for i in range(len(F)):
            r, c = np.unravel_index(i, (8, 9))
            direction = np.zeros_like(x)
            for dr, dc, t in L:
                direction[1 + r + dr, 1 + c + dc] = t
            plus, minus = (design(y + v * eps * direction)[0][i] for v in (1, -1))
            numerical[i] = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(numerical.mean(0), b[0], atol=2e-10)
        loss = lambda u: 1 + u @ G @ u - 2 * u @ b[0]
        self.assertAlmostEqual(loss(w[1]) - loss(w[0]), s * (2 * contrast(lags)) ** 2)
        n = z[1:-1, 1:-1].ravel()
        val = np.mean(n * n) + w[1] @ G @ w[1] - 2 * w[1] @ F.T @ n / len(n)
        rebuilt = y[1:-1, 1:-1] - (F @ w[1]).reshape(8, 9)
        self.assertAlmostEqual(np.mean((x[1:-1, 1:-1] - rebuilt) ** 2), val)


if __name__ == "__main__":
    unittest.main()
