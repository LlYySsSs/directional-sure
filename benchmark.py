"""Run the synthetic correlated Gaussian benchmark on natural images."""

from argparse import ArgumentParser
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import time

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
from directional import (
    contrast,
    design,
    differences,
    moments,
    direct,
    normal_equations,
    replace_d,
)
from fetch_data import list_files, check

SEEDS = (17, 37, 73)
# First-lag correlations in SE and SW, followed by the displacement step.
MODELS = dict(
    main=(0.4, 0.0, 1),
    mixed=(0.3, 0.1, 1),
    balanced=(0.2, 0.2, 1),
    weak=(0.1, 0.0, 1),
    negative=(-0.4, 0.0, 1),
    white=(0.0, 0.0, 1),
    lag2=(0.4, 0.0, 2),
)
CASES = [
    (key, sd) for key in MODELS for sd in ((15, 25, 50) if key == "main" else (25,))
]
SCORED = ("white", "even", "full", "med4", "joint")
SIZES = (8, 16, 32, 64)


def load_image(path):
    with Image.open(path) as im:
        w, h = im.size
        assert min(w, h) >= 256
        i, j = (w - 256) // 2, (h - 256) // 2
        crop = im.convert("L").crop((i, j, i + 256, j + 256))
        return np.asarray(crop, dtype=np.float64)


def noise(model, size, rng):
    """Mix independent unit-variance moving averages without wrap-around."""
    p, q, k = MODELS[model]
    z = np.zeros((size, size))
    # Equal two-tap filters have autocorrelation +/- 1/2 at their shift.
    for rho, dc in ((p, k), (q, -k)):
        if rho:
            u = rng.standard_normal((size + k, size + k))
            j = max(0, -dc)
            z += np.sqrt(abs(rho)) * (
                u[:size, j : j + size] + np.sign(rho) * u[k:, j + dc : j + dc + size]
            )
    rem = 1 - 2 * (abs(p) + abs(q))
    assert rem >= 0
    if rem:
        z += np.sqrt(rem) * rng.standard_normal(z.shape)
    return z, np.array([0.0, 0.0, p, q]) * (k == 1)


def sample(idx, seed, model, mirror):
    # Shared Gaussian draw across noise levels and methods. Independent tile.
    rng = np.random.default_rng([seed, idx, list(MODELS).index(model)])
    z, lags = noise(model, 256, rng)
    tile, _ = noise(model, 64, rng)
    if mirror:
        z, lags = z[:, ::-1], lags[[0, 1, 3, 2]]
    return z, lags, tile


def estimates(y, lags, tile, mirror):
    d = contrast(lags)
    m = np.mean(lags[2:])
    d1, d4, (mr, dr) = differences(y)
    options = dict(
        white=np.zeros(4),
        even=replace_d(lags, 0.0),
        full=lags,
        swap=replace_d(lags, -d),
        first=replace_d(lags, d1),
        mean4=replace_d(lags, d4),
        med4=replace_d(lags, dr),
        sign=replace_d(lags, abs(m) * np.sign(dr)),
        joint=np.array([0.0, 0.0, mr + dr, mr - dr]),
    )
    for n in SIZES:
        t = tile[:n, :n]
        f = moments(t[:, ::-1] if mirror else t)
        options[f"power{n}"] = replace_d(f, 0.0)
        options[f"cross{n}"] = f
        options[f"direct{n}"] = direct(t[:, ::-1] if mirror else t)
    return options


def score(x, idx, seed, model, sd, mirror, visuals=False):
    z, lags, tile = sample(idx, seed, model, mirror)
    y = x / sd + z
    options = estimates(y, lags, tile, mirror)
    names, h = list(options), np.array(list(options.values()))
    F, a = design(y)
    G, b, w, sens = normal_equations(F, a, h)
    ref = names.index("full")
    S = w - w[ref]
    gap = np.sum((S @ G) * S, axis=1)
    # A direct evaluation of the full-covariance objective checks the formula.
    q = 1 + np.sum((w @ G) * w, axis=1) - 2 * w @ b[ref]
    ds = np.array([contrast(l) for l in h])
    err = np.max(np.abs(q[1:8] - q[ref] - sens * (ds[1:8] - ds[ref]) ** 2))
    assert err < 1e-9
    # Access to clean truth starts here for evaluation and the LS oracle.
    clean = x[1:-1, 1:-1]
    n = z[1:-1, 1:-1].ravel()
    f = F.T @ n / len(n)
    oracle = np.linalg.solve(G, f)
    mse0 = n @ n / len(n)
    mse = mse0 + np.sum(w * (w @ G), axis=1) - 2 * w @ f
    psnr = lambda e: 10 * np.log10((255.0 / sd) ** 2 / e)
    if visuals:
        preds = {
            key: (y[1:-1, 1:-1] - (F @ wi).reshape(clean.shape)) * sd
            for key, wi in zip(names, w)
        }
        return dict(clean=clean, noisy=y[1:-1, 1:-1] * sd, **preds)
    row = dict(
        seed=seed,
        model=model,
        sd=sd,
        flip=mirror,
        d=ds[ref],
        d1=ds[4],
        d4=ds[5],
        dr=ds[6],
        mr=np.mean(h[8, 2:]),
        sensitivity=sens,
        error=err,
        gap=gap[1] * sd**2,
        delta_mse=(mse[1] - mse[2]) * sd**2,
        mse_full=mse[2] * sd**2,
        mse_med4=mse[6] * sd**2,
        mse_even=mse[1] * sd**2,
        condition=np.linalg.cond(G),
        noisy=psnr(mse0),
        oracle=psnr(mse0 - f @ oracle),
    )
    row.update(zip(names, psnr(mse)))
    assert max(psnr(mse)) <= row["oracle"] + 1e-8
    # Linear-only restriction and an insensitive, axis-only negative control.
    for key, cols in [("linear", np.arange(0, 12, 3)), ("axes", np.arange(6))]:
        B = F[:, cols]
        sub = G[np.ix_(cols, cols)]
        W = np.linalg.solve(sub, b[1:3, cols].T).T
        vals = psnr(np.mean((n[:, None] - B @ W.T) ** 2, axis=0))
        row[key + "_even"], row[key + "_full"] = vals
    if model == "main":
        for key in SCORED:
            pred = (y[1:-1, 1:-1] - (F @ w[names.index(key)]).reshape(clean.shape)) * sd
            row["ssim_" + key] = structural_similarity(clean, pred, data_range=255)
    return row


def one_image(task):
    i, root, key, rel, quick = task
    path = root / rel
    if not check(path, key):
        raise ValueError(f"File missing or modified: {path}")
    x = load_image(path)
    ds, name = rel.split("/")
    return [
        dict(dataset=ds, image=name, **score(x, i, seed, model, sd, flip))
        for seed in (SEEDS[:1] if quick else SEEDS)
        for model, sd in CASES
        for flip in range(2)
    ]


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("regenerated/runs.csv"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--quick", action="store_true", help="One image and seed")
    args = p.parse_args()
    tasks = [
        (i, args.data, k, rel, args.quick) for i, (k, rel) in enumerate(list_files())
    ]
    if args.quick:
        tasks = tasks[:1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with args.out.open("w", newline="") as dest, ProcessPoolExecutor(
        args.workers
    ) as pool:
        for i, rows in enumerate(pool.map(one_image, tasks)):
            if i == 0:
                writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            dest.flush()
            print(
                f"{i+1}/{len(tasks)} {rows[0]['image']} {time.monotonic()-start:.1f}s",
                flush=True,
            )
