"""Exploratory experiment motivated by failure at displacement (2,2)."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
from math import comb
import numpy as np
from benchmark import load_image, sample, MODELS, SEEDS
from directional import (
    design,
    direct,
    differences,
    normal_equations,
    replace_d,
    contrast,
)
from fetch_data import list_files, MANIFEST, check


def axial(y, k=4):
    """Average the two filtered contrasts after correcting known attenuation."""
    energy = comb(2 * k, k)
    r2 = comb(2 * k, k + 2) / energy
    est = [contrast(direct(np.diff(y, n=k, axis=ax))) / energy for ax in (0, 1)]
    return np.clip(np.mean(est) / (1 - r2), -0.25, 0.25)


def field(idx, seed, model, flip):
    if model == "both":
        rng = np.random.default_rng([seed, idx, len(MODELS) + 1])
        z = np.sqrt(0.2) * rng.standard_normal((256, 256))
        for k in (1, 2):
            u = rng.standard_normal((258, 256 + k))
            z += np.sqrt(0.2) * (u[:-2, :-k] + u[2:, k:])
        return (z[:, ::-1] if flip else z), np.zeros(4)
    if model == "oblique":
        rng = np.random.default_rng([seed, idx, len(MODELS)])
        u = rng.standard_normal((258, 257))
        z = np.sqrt(0.4) * (u[:-2, :-1] + u[2:, 1:]) + np.sqrt(
            0.2
        ) * rng.standard_normal((256, 256))
        return (z[:, ::-1] if flip else z), np.zeros(4)
    return sample(idx, seed, model, flip)[:2]


def measure(x, idx, seed, model, flip):
    z, lags = field(idx, seed, model, flip)
    y = x / 25 + z
    first, _, (_, robust) = differences(y)
    ds = dict(
        even=0.0,
        full=contrast(lags),
        first=first,
        med4=robust,
        ax2=axial(y, 2),
        ax4=axial(y, 4),
    )
    values = [first, robust, ds["ax4"]]
    ds.update(average=np.mean(values), median=np.median(values))
    F, a = design(y)
    _, _, w, _ = normal_equations(F, a, [replace_d(lags, d) for d in ds.values()])
    errors = z[1:-1, 1:-1].reshape(-1, 1) - F @ w.T
    psnr = 10 * np.log10((255 / 25) ** 2 / np.mean(errors**2, axis=0))
    return dict(
        model=model,
        seed=seed,
        flip=flip,
        **dict(zip(ds, psnr)),
        **{"d_" + key: val for key, val in ds.items()},
    )


def one(task):
    i, root, key, rel = task
    if not check(root / rel, key):
        raise ValueError(rel)
    x = load_image(root / rel)
    ds, name = rel.split("/")
    return [
        dict(dataset=ds, image=name, **measure(x, i, seed, model, flip))
        for model in (*MODELS, "oblique", "both")
        for seed in SEEDS
        for flip in range(2)
    ]


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("regenerated/followup.csv"))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    files = [*list_files(), *list_files(MANIFEST.with_name("holdout.txt"))]
    tasks = [(i, args.data, k, rel) for i, (k, rel) in enumerate(files)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as dest, ProcessPoolExecutor(
        args.workers
    ) as pool:
        for i, rows in enumerate(pool.map(one, tasks)):
            if i == 0:
                writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            print(f"{i+1}/{len(files)}", flush=True)
