"""Regenerate the paper plots using the saved observations and local images."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from benchmark import load_image, sample, score
from fetch_data import list_files
from summarize import data, ID

navy, blue, orange, teal = "#17364B", "#3365A3", "#C6531A", "#00796D"
mpl.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": navy,
        "axes.edgecolor": navy,
        "axes.linewidth": 0.7,
        "text.color": navy,
        "ytick.color": navy,
        "xtick.color": navy,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 8.5,
        "mathtext.fontset": "dejavusans",
    }
)


def save(fig, dest, name):
    fig.savefig(dest / (name + ".pdf"), bbox_inches="tight", pad_inches=0.035, dpi=300)
    plt.close(fig)


def mirror(dest):
    fig, ax = plt.subplots(
        2, 4, figsize=(3.26, 1.78), gridspec_kw={"width_ratios": [1, 1, 1, 0.70]}
    )
    fig.subplots_adjust(
        wspace=0.18, hspace=0.16, top=0.82, bottom=0.03, left=0.02, right=0.98
    )
    z, _, _ = sample(0, 17, "main", False)
    cmap = LinearSegmentedColormap.from_list("scale", ["#EFF5F7", "#78C4C2", navy])
    for i in range(2):
        for a in ax[i]:
            a.axis("off")
        patch = z[82:114, 82:114]
        ax[i, 0].imshow(
            patch[:, ::-1] if i else patch,
            cmap="gray",
            vmin=-2.3,
            vmax=2.3,
            interpolation="nearest",
        )
        r = np.diag([0.4, 1, 0.4])
        ax[i, 1].imshow(r[:, ::-1] if i else r, cmap=cmap, vmin=0, vmax=1)
        for u in range(3):
            for v in range(3):
                val = (r[:, ::-1] if i else r)[u, v]
                if val:
                    ax[i, 1].text(
                        v,
                        u,
                        "1" if val == 1 else ".4",
                        ha="center",
                        va="center",
                        size=7.2,
                        color="white" if val == 1 else navy,
                    )
        P = np.array([[1.2, 0.8], [0.8, 1.2]])
        ax[i, 2].imshow(P, cmap=cmap, vmin=0.7, vmax=1.5)
        for u in range(2):
            for v in range(2):
                ax[i, 2].text(v, u, f"{P[u,v]:.1f}", ha="center", va="center", size=7.5)
        ax[i, 3].text(
            0.5,
            0.5,
            ["+0.2", "−0.2"][i],
            size=10,
            ha="center",
            va="center",
            color=[teal, orange][i],
            weight="bold",
        )
    for j, t in enumerate(["Noise", "Local lags", "Powers", "Contrast"]):
        ax[0, j].set_title(t, pad=4, fontsize=7.8)
    save(fig, dest, "mirror")


def diagnostics(df, dest):
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.15))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.20, top=0.84, wspace=0.45)
    g = df[(df.model == "main") & (df.sd == 25)]
    m = g.groupby(ID).mean(numeric_only=True)
    a = axes[0]
    a.plot([20, 130], [20, 130], color=navy, lw=0.9, ls="--")
    a.scatter(m.gap, m.delta_mse, s=9, color=teal, alpha=0.72, edgecolor="none")
    a.set(
        xlim=(20, 130),
        ylim=(20, 130),
        xticks=[25, 50, 75, 100, 125],
        yticks=[25, 50, 75, 100, 125],
        xlabel="Predicted SURE gap",
        ylabel="Observed MSE gap",
    )
    a.set_title("(a)  Image means", loc="left")
    a.text(0.06, 0.83, f"$r = {m.gap.corr(m.delta_mse):.3f}$", transform=a.transAxes)
    a = axes[1]
    res = m.delta_mse - m.gap
    a.hist(res, bins=np.arange(-5, 5.5, 0.5), color=blue, edgecolor="white", lw=0.45)
    a.axvline(0, color=navy, lw=1, ls="--")
    a.set(
        xlabel="Observed − predicted",
        ylabel="Images",
        xticks=[-4, -2, 0, 2, 4],
        yticks=[0, 4, 8, 12, 16],
    )
    a.set_title("(b)  Residuals", loc="left")
    a = axes[2]
    ns = [8, 16, 32, 64]
    a.axhline(g.full.mean(), color=navy, ls=":", lw=1.1, label="Known")
    for key, color, label, mark in [
        ("power", orange, "Power", "s"),
        ("cross", teal, "Power + cross", "o"),
    ]:
        a.plot(
            range(4),
            [g[key + str(k)].mean() for k in ns],
            color=color,
            lw=1.6,
            marker=mark,
            ms=4,
            label=label,
        )
    a.set(
        xticks=range(4),
        xticklabels=ns,
        xlabel="Calibration side (pixels)",
        ylabel="PSNR (dB)",
        ylim=(23, 26.35),
        yticks=[23, 24, 25, 26],
    )
    a.set_title("(c)  Noise-only tile", loc="left")
    a.legend(
        loc="center right", bbox_to_anchor=(1.05, 0.50), fontsize=6.35, handlelength=1.6
    )
    save(fig, dest, "diagnostics")


def examples(df, root, dest):
    m = df[(df.model == "main") & (df.sd == 25)].groupby(ID).mean(numeric_only=True)
    rank = (m.med4 - m.even).sort_values()
    paths = [p for _, p in list_files()]
    fig, axes = plt.subplots(3, 5, figsize=(6.84, 3.97))
    fig.subplots_adjust(
        wspace=0.03, hspace=0.045, left=0.06, right=0.997, top=0.94, bottom=0.005
    )
    for i, q in enumerate([0, 52, 103]):
        group, name = rank.index[q]
        path = group + "/" + name
        x = load_image(root / path)
        z = score(x, paths.index(path), 17, "main", 25, 0, visuals=True)
        for j, key in enumerate(["clean", "noisy", "white", "even", "med4"]):
            a = axes[i, j]
            a.set_xticks([])
            a.set_yticks([])
            for edge in a.spines.values():
                edge.set_visible(False)
            a.imshow(
                z[key][63:191, 63:191],
                vmin=0,
                vmax=255,
                cmap="gray",
                interpolation="nearest",
            )
            if i == 0:
                a.set_title(["Clean", "Noisy", "White", "Even", "Even + D4"][j], pad=4)
            if not j:
                a.set_ylabel(
                    ["Lowest gain", "Middle gain", "Highest gain"][i], weight="bold"
                )
            txt = (
                name[:-4]
                if not j
                else f"{10*np.log10(255**2/np.mean((z[key]-z['clean'])**2)):.2f}"
            )
            a.text(
                0.965,
                0.04,
                txt,
                color="white",
                va="bottom",
                ha="right",
                transform=a.transAxes,
                fontsize=7.2,
                bbox=dict(
                    boxstyle="square,pad=.20",
                    facecolor="#091C2C",
                    edgecolor="none",
                    alpha=0.9,
                ),
            )
    save(fig, dest, "examples")


def stress(ext, dest):
    keys = ["lag2", "oblique", "both"]
    a = (
        ext.query("dataset!='McMaster'")
        .groupby("model")
        .mean(numeric_only=True)
        .loc[keys]
    )
    fig, ax = plt.subplots(figsize=(3.28, 1.92))
    for i, (key, label, col) in enumerate(
        zip(
            ["first", "med4", "ax4", "median"],
            ["D1", "D4", "A4", "Median"],
            [navy, orange, blue, teal],
        )
    ):
        ax.bar(
            np.arange(3) + (i - 1.5) * 0.20,
            a.full - a[key],
            width=0.175,
            label=label,
            color=col,
        )
    ax.set_xticks(range(3), ["Lag (2, 2)", "Lag (2, 1)", "Both"])
    ax.set_ylabel("PSNR loss (dB)")
    ax.set_ylim(0, 0.85)
    ax.legend(
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.96),
        columnspacing=1.1,
        handlelength=1,
        fontsize=7.2,
    )
    save(fig, dest, "stress")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("regenerated/figures"))
    opt = p.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    d = data(opt.input, "runs")
    mirror(opt.out)
    diagnostics(d, opt.out)
    examples(d, opt.data, opt.out)
    stress(data(opt.input, "followup"), opt.out)
