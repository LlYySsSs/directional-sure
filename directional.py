"""Local SURE-LET and three ways of supplying the diagonal contrast.

All intensities and covariances are in units of the marginal noise SD and
variance, respectively. Index order is horizontal, vertical, SE, SW.
"""

import numpy as np

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
WIDTHS = (np.inf, 1.5, 3.0)
Q75 = 0.6744897501960817


def moments(z):
    """Average the four 2x2 DCT powers and one signed cross product.

    Uses overlapping valid blocks. The cross moment equals the signed
    diagonal contrast in expectation for stationary zero-mean noise.
    """
    a, b, c, e = z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]
    A, B = (a + b + c + e) / 2, (a - b + c - e) / 2
    C, D = (a + b - c - e) / 2, (a - b - c + e) / 2
    p, q, r, s = (np.mean(t * t) for t in (A, B, C, D))
    h, v = (p - q + r - s) / 4, (p + q - r - s) / 4
    m, d = (p - q - r + s) / 4, -np.mean(B * C)
    return np.array([h, v, m + d, m - d])


def direct(z):
    """Empirical lag products, using every valid pixel pair."""
    return np.array(
        [
            np.mean(z[:, :-1] * z[:, 1:]),
            np.mean(z[:-1] * z[1:]),
            np.mean(z[:-1, :-1] * z[1:, 1:]),
            np.mean(z[:-1, 1:] * z[1:, :-1]),
        ]
    )


def replace_d(lags, d):
    h, v, a, b = lags
    m = (a + b) / 2
    return np.array([h, v, m + d, m - d])


def contrast(lags):
    return (lags[2] - lags[3]) / 2


def differences(y):
    """Estimate using observations alone, assuming no higher diagonal lags."""
    first, fourth, robust = [], [], []
    for a in (y, y[:, ::-1]):
        d = a[1:, 1:] - a[:-1, :-1]
        first.append(1 - np.mean(d * d) / 2)
        for _ in range(3):
            d = d[1:, 1:] - d[:-1, :-1]
        fourth.append((1 - np.mean(d * d) / 70) * 5 / 8)
        robust.append((1 - (np.median(np.abs(d)) / Q75) ** 2 / 70) * 5 / 8)

    def md(t):
        return np.clip([(t[0] + t[1]) / 2, (t[0] - t[1]) / 2], -0.25, 0.25)

    return md(first)[1], md(fourth)[1], md(robust)


def design(y):
    """Compute centered residual features and their average derivatives."""
    center = y[1:-1, 1:-1]
    F = np.empty((center.size, len(DIRECTIONS) * len(WIDTHS)), order="F")
    slopes = np.empty(F.shape[1])
    for j, (r, c) in enumerate(DIRECTIONS):
        diffs = np.stack(
            [
                center
                - y[
                    1 + k * r : y.shape[0] - 1 + k * r,
                    1 + k * c : y.shape[1] - 1 + k * c,
                ]
                for k in (-1, 1)
            ]
        )
        for t, scale in enumerate(WIDTHS):
            i = len(WIDTHS) * j + t
            if t == 0:
                col, slopes[i] = diffs.mean(0), 1.0
            else:
                u = (diffs / scale) ** 2
                gate = np.exp(-0.5 * u)
                col, slopes[i] = (diffs * gate).mean(0), np.mean((1 - u) * gate)
            F[:, i] = col.ravel()
    return F, slopes


def normal_equations(F, slopes, lags):
    """Solve for each supplied covariance row. No clean image is used."""
    G = (F.T @ F) / len(F)
    b = (1 - np.repeat(np.atleast_2d(lags), len(slopes) // 4, axis=1)) * slopes
    v = -np.repeat([0.0, 0.0, 1.0, -1.0], len(slopes) // 4) * slopes
    sol = np.linalg.solve(G, np.vstack((b, v)).T).T
    return G, b, sol[:-1], v @ sol[-1]


def denoise(y, lags):
    """Return the valid interior in normalized intensity units."""
    F, a = design(y)
    _, _, w, _ = normal_equations(F, a, lags)
    return y[1:-1, 1:-1] - (F @ w[0]).reshape(y.shape[0] - 2, y.shape[1] - 2)
