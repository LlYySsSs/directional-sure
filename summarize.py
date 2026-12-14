"""Validate and aggregate the two run files. The paired unit is an image."""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np

ID = ["dataset", "image"]
KEY = ID + ["model", "seed", "flip"]
GROUP = ["model", "sd"]


def interval(d, a, b):
    diff = d[a] - d[b]
    per_image = diff.groupby([d[k] for k in ID]).mean().to_numpy()
    rng = np.random.default_rng(2026)
    means = rng.choice(per_image, (10000, len(per_image))).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [
        len(per_image),
        per_image.mean(),
        lo,
        hi,
        int((per_image > 0).sum()),
        diff.groupby(d.seed).mean().std(ddof=1),
    ]


def data(path, stem):
    p = path / (stem + ".csv")
    return pd.read_csv(p if p.exists() else path / (stem + ".csv.gz"))


def aggregate(path, out):
    out.mkdir(exist_ok=True, parents=True)
    r = data(path, "runs")
    e = data(path, "followup")
    assert len(r) == 5616 and len(e) == 6588
    assert not r.duplicated(KEY + ["sd"]).any() and not e.duplicated(KEY).any()
    assert r.groupby(ID).size().eq(54).all() and e.groupby(ID).size().eq(54).all()
    assert r.drop(columns=r.filter(like="ssim_")).notna().all().all()
    assert r.loc[r.model == "main"].notna().all().all() and e.notna().all().all()
    assert r.error.max() < 1e-9 and (r.axes_full - r.axes_even).abs().max() < 1e-10
    a = r.query("sd==25").merge(e, on=KEY, suffixes=("_a", "_b"), validate="1:1")
    assert len(a) == 4368
    for key in ("first", "even", "med4", "full"):
        np.testing.assert_allclose(a[key + "_a"], a[key + "_b"], atol=1e-9, rtol=0)
    print(
        "Unique observations:",
        len(e) + len(r) - len(a),
        "Max objective error:",
        r.error.max(),
    )
    r["mae_med4"] = (r.dr - r.d).abs()
    r["mae_mean4"] = (r.d4 - r.d).abs()
    r["mae_first"] = (r.d1 - r.d).abs()
    for k in ["med4", "ax2", "ax4", "average", "median", "first"]:
        e["mae_" + k] = (e["d_" + k] - e.d_full).abs()
    e["cohort"] = np.where(e.dataset == "McMaster", "McMaster", "Original")

    def table(df, group, name):
        df.drop(columns=["seed", "flip"]).groupby(group).mean(numeric_only=True).to_csv(
            out / (name + ".csv"), float_format="%.8f"
        )

    table(r, GROUP, "conditions")
    table(r, ["dataset"] + GROUP, "datasets")
    table(e, ["cohort", "model"], "extensions")
    rows, concordance = [], []
    for (model, sd), g in r.groupby(GROUP):
        for method in ["full", "med4", "joint", "first", "mean4", "sign", "cross32"]:
            base = "power32" if method == "cross32" else "even"
            rows.append(
                ["Original", model, sd, method, base, *interval(g, method, base)]
            )
        m = g.groupby(ID).mean(numeric_only=True)
        if m.gap.mean() > 0:
            concordance.append(
                [
                    model,
                    sd,
                    m.gap.mean(),
                    m.delta_mse.mean(),
                    m.gap.corr(m.delta_mse),
                    (m.gap - m.delta_mse).abs().mean(),
                ]
            )
    for (cohort, model), g in e.groupby(["cohort", "model"]):
        for method in ("ax2", "ax4", "median", "average"):
            rows.append(
                [cohort, model, 25, method, "even", *interval(g, method, "even")]
            )
    cols = [
        "cohort",
        "model",
        "sd",
        "test",
        "baseline",
        "images",
        "gain",
        "lower",
        "upper",
        "wins",
        "seed_sd",
    ]
    stats = pd.DataFrame(rows, columns=cols)
    stats.to_csv(out / "paired.csv", index=False, float_format="%.8f")
    pd.DataFrame(
        concordance, columns=["model", "sd", "predicted", "observed", "pearson", "mae"]
    ).to_csv(out / "concordance.csv", index=False, float_format="%.8f")
    print(
        stats.query(
            "model=='main' and cohort=='Original' and test in ['med4','full','joint']"
        )
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("regenerated"))
    opts = p.parse_args()
    aggregate(opts.input, opts.out)
