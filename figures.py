"""Render the actual PolyCH outputs as a reproducible, static GitHub gallery."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np

from estimate import invert
from experiment import ROOT, csv_read, simulate
from research.morphology import s2
from viewer import historical

INK, TEAL, RUST, BLUE = "#153446", "#00776e", "#b74419", "#376297"
FIELD = LinearSegmentedColormap.from_list("phi", ["#102743", "#147e7b", "#ffe394"])
SIGNED = LinearSegmentedColormap.from_list("signed", ["#164c80", "#f6f8f8", "#ab3816"])
HEAT = LinearSegmentedColormap.from_list("error", ["#f2f7f4", "#88cec2", "#156d75", "#122e4b"])
TIME = r"Time  $10^6 t$"


def save(fig, folder, name):
    path = folder / (name + ".png")
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=.14, facecolor="white")
    plt.close(fig)
    print(path)


def field(ax, u, caption, low=0., high=1., cmap=FIELD):
    im = ax.imshow(u, cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
    ax.set_title(caption, loc="left", fontsize=11, pad=7)
    ax.set_axis_off()
    return im


def graph(ax, x, y, color, title, label=TIME):
    ax.plot(x, y, color=color, lw=2.1)
    ax.set_title(title, loc="left", fontsize=11, weight="bold")
    ax.set(xlim=(x[0], x[-1]), xlabel=label)
    ax.grid(axis="y", alpha=.2)
    ax.yaxis.set_major_locator(MaxNLocator(5))


def evolution(dest, u, x, col):
    fig = plt.figure(figsize=(11, 3.65), layout="constrained")
    grid = fig.add_gridspec(1, 4)
    axes = [fig.add_subplot(grid[i]) for i in range(4)]
    begin = np.flatnonzero(col["sigma"] >= .02)[0]
    top = col["edges"].argmax()
    titles = ["Initial field", "Onset", "Most crossings", "Final field"]
    for ax, i, title in zip(axes, [0, begin, top, len(x)-1], titles):
        im = field(ax, u[i], f"{x[i]:03.0f}    {title}")
    fig.colorbar(im, ax=axes, orientation="horizontal", shrink=.64, aspect=52,
                 pad=.02, label=r"Polymer volume fraction  $\phi$")
    fig.suptitle(r"Spinodal decomposition    /    $10^6 t$     ·     $128 \times 128$"
                 r"     ·     $\phi_0=0.40$     ·     $\chi_{\rm FH}=4$     ·     seed 42")
    save(fig, dest, "evolution")

    fig, axs = plt.subplots(3, 2, figsize=(11, 8.6), layout="constrained")
    panels = [("sigma", "A    Concentration contrast   σ", TEAL),
              ("F", "B    Free energy   F", RUST),
              ("edges", "C    Interface crossings   P", BLUE),
              ("euler", r"D    Euler characteristic   $\chi_E$", RUST),
              ("length", "E    First minimum   L", TEAL)]
    for ax, (key, title, color) in zip(axs.flat, panels):
        graph(ax, x, col[key], color, title)
        for i, accent in [(begin, TEAL), (top, BLUE)]:
            ax.axvline(x[i], ls=":", color=accent, lw=1.2)
            ax.scatter(x[i], col[key][i], c=accent, s=27, zorder=5)
        ax.set_xticks([0, 40, 80, 120, 160, 200, 240])
    ax = axs[-1, -1]
    for i, color in [(top, BLUE), (-1, RUST)]:
        r, _, y = s2(u[i] >= .41)
        ax.plot(r, y, label=f"{x[i]:.0f}", color=color, lw=1.8)
        ax.axvline(col["length"][i], color=color, ls=":", lw=1.3)
    ax.set_title(r"F    Radial correlation   $S_2(r)/S_2(0)$", loc="left", fontsize=11, weight="bold")
    ax.set(xlim=(0, .12), xlabel=r"Distance  $r$")
    ax.legend(title=r"$10^6t$", frameon=False, ncol=2)
    ax.grid(axis="y", alpha=.2)
    fig.suptitle(f"Recorded observables    /    onset at {x[begin]:.0f}     ·     P maximum at {x[top]:.0f}")
    save(fig, dest, "curves")

    # One tile per saved time, always on the same scale. No interpolation in time.
    fig, axs = plt.subplots(8, 8, figsize=(12, 13.6))
    fig.subplots_adjust(left=.015, right=.985, wspace=.06, hspace=.23, top=.945, bottom=.01)
    fig.suptitle(r"All 61 saved fields    /    labels give $10^6 t$    ·    interval of 20 steps", y=.984)
    for i, ax in enumerate(axs.flat):
        ax.set_axis_off()
        if i < len(x):
            im = ax.imshow(u[i], vmin=0, vmax=1, cmap=FIELD, interpolation="nearest")
            ax.set_title(f"{x[i]:.0f}", fontsize=10, pad=4)
    fig.colorbar(im, cax=fig.add_axes([.663, .071, .28, .014]), orientation="horizontal",
                 label=r"Polymer volume fraction  $\phi$")
    save(fig, dest, "frames")


def stability(dest, u, x, col):
    # Hold all other defaults fixed, including the initial random noise.
    meta, rows, stable = simulate(chi=1.9)
    np.testing.assert_array_equal(stable[0], u[0])
    np.testing.assert_allclose([r["time"]*1e6 for r in rows], x)
    fig = plt.figure(figsize=(11, 3.4), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.55))
    axes = [fig.add_subplot(grid[0,i]) for i in (0, 1)]
    field(axes[0], stable[-1], r"Stable    /    $\chi=1.9$")
    im = field(axes[1], u[-1], r"Unstable    /    $\chi=4$")
    fig.colorbar(im, ax=axes, orientation="horizontal", pad=.04, aspect=36,
                 shrink=.85, label=r"Polymer volume fraction  $\phi$")
    ax = fig.add_subplot(grid[0, 2])
    ax.semilogy(x, [row["sigma"] for row in rows], color=BLUE, lw=2.3, label=r"$\chi=1.9$")
    ax.semilogy(x, col["sigma"], color=TEAL, lw=2.3, label=r"$\chi=4$")
    ax.axhline(.02, color=RUST, lw=1.2, ls="--", label=r"$\sigma=0.02$")
    ax.set(xlabel=TIME, xlim=(0, x[-1]), ylabel=r"Standard deviation  $\sigma$")
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=9, columnspacing=.9)
    ax.set_ylim(2e-4, 2)
    ax.grid(axis="y", alpha=.2)
    fig.suptitle(rf"Same initial field    /    $\chi_{{\rm spin}}={meta['spin']:.4f}$    ·    final fields at $10^6t=240$")
    save(fig, dest, "stability")


def scan(dest, folder):
    rows = csv_read(folder / "scan.csv")
    if len(rows) != 8:
        raise ValueError("Expected eight rows from main.py scan")
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.7), layout="constrained")
    for row in rows:
        p, c, seed = row["phi"], row["chi"], row["seed"]
        ax = axes[int(seed)-42, 2*int(p == "0.45") + int(c == "4.2")]
        path = folder / f"phi{p}_chi{c}_s{seed}" / "fields.npz"
        with np.load(path) as data:
            if not np.isclose(data["t"][-1], 240e-6, rtol=0, atol=1e-12):
                raise ValueError("Unexpected end time")
            last = data["fields"][-1]
        pk = float(row["peak"]) * 1e6
        cap = rf"$\phi_0={p}$   $\chi={c}$" + f"\nseed {seed}    ·    P peak {pk:.0f}"
        im = field(ax, last, cap)
    fig.suptitle(r"Eight runs    /    final fields at $10^6t=240$    ·    peak times in $10^6t$")
    fig.colorbar(im, ax=axes, orientation="horizontal", shrink=.64, aspect=52,
                 pad=.02, label=r"Polymer volume fraction  $\phi$")
    save(fig, dest, "scan")


def inverse(dest, u, time):
    fig = plt.figure(figsize=(10.8, 6.3), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1.35, 1))
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    a, b = u[4:6]
    for i in (4, 5):
        im = field(axes[i-4], u[i], rf"Frame {i}    /    $10^6t={time[i]*1e6:.0f}$", .389, .411)
    fig.colorbar(im, ax=axes[:2], shrink=.86, label=r"$\phi$", ticks=[.39, .4, .41])
    scale = np.max(abs(b-a))
    im = field(axes[2], (b-a)*1000, r"Change    /    $10^3(B-A)$", -scale*1000, scale*1000, SIGNED)
    fig.colorbar(im, ax=axes[2], shrink=.86)
    vals = [invert(p, q, dt) for p, q, dt in zip(u, u[1:], np.diff(time))]
    ax = fig.add_subplot(grid[1, :])
    graph(ax, 1e6*time[1:], vals, TEAL, "Two-frame estimate over 60 consecutive pairs", r"Later frame   $10^6t$")
    ax.axhline(4, ls="--", lw=1.2, color=RUST, label=r"Input $\chi_{\rm FH}=4$")
    ax.scatter(time[5]*1e6, vals[4], c=RUST, zorder=5)
    ax.annotate(f"4 → 5     {vals[4]:.6f}", (time[5]*1e6, vals[4]), xytext=(41, 2.9),
                arrowprops=dict(arrowstyle="->", color=INK))
    ax.legend(frameon=False, loc="lower right")
    ax.set_ylabel(r"Estimated $\chi_{\rm FH}$")
    fig.suptitle("Inferring the interaction parameter    /    20 solver steps per pair")
    save(fig, dest, "inverse")


def scores(dest, source):
    fig, axes = plt.subplots(2, 1, figsize=(10.7, 6.7), layout="constrained")
    keys = ["physics2", "ridge1", "ridge2", "cnn1", "cnn2"]
    for ax, name in zip(axes, ["benchmark", "holdout"]):
        rows = csv_read(source / name / "mae.csv")
        values = np.array([[float(r[k]) for k in keys] for r in rows])
        if np.any(values > .4):
            raise ValueError("Check benchmark settings and extend the MAE scale")
        im = ax.imshow(values, cmap=HEAT, vmin=0, vmax=.4, aspect="auto")
        for (i, j), v in np.ndenumerate(values):
            text = f"{v:.2e}" if v < .0001 else f"{v:.4f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=12,
                    color="white" if v > .19 else INK, weight="bold" if v == values[i].min() else "normal")
        ax.set_xticks(range(5), ["Physics / 2", "Ridge / 1", "Ridge / 2", "CNN / 1", "CNN / 2"])
        ax.set_yticks(range(len(rows)), [f"{r['lag']}  |  {float(r['noise']):.4f}" for r in rows])
        ax.set_ylabel("Steps  |  noise SD")
        ax.set_title(name.capitalize(), loc="left", weight="bold", pad=9)
        ax.tick_params(length=0, pad=6)
    fig.colorbar(im, ax=axes, label="Mean absolute error", shrink=.88)
    fig.suptitle("Inverse accuracy    /    16 cases per row    ·    columns give method and frame count")
    save(fig, dest, "errors")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), layout="constrained", sharex=True)
    for ax, group in zip(axes, ["benchmark", "holdout"]):
        rows = csv_read(source / group / "pooling.csv")
        labels = []
        for i, (base, test) in enumerate(zip(rows[::2], rows[1::2])):
            assert base["squared"] == "0" and test["squared"] == "1"
            assert (base["lag"], base["noise"]) == (test["lag"], test["noise"])
            for j in (1, 2):
                key = "cnn" + str(j)
                y = i*2.5 + j
                a, b = float(base[key]), float(test[key])
                ax.plot([a,b], [y,y], color="#a9bfc6", lw=2, zorder=1)
                ax.scatter(a, y, color=RUST, marker="s", s=50, label="Mean" if not labels else None)
                ax.scatter(b, y, color=TEAL, s=55, label="Mean square" if not labels else None)
                labels.append((y, f"{base['lag']}  /  {float(base['noise']):.4f}  /  {j}"))
        ax.set_yticks(*zip(*labels))
        ax.invert_yaxis()
        ax.set_ylim(10.4, .1)
        ax.grid(axis="x", alpha=.22)
        ax.set(xlabel="Mean absolute error", xlim=(0, None))
        ax.set_title(group.capitalize(), loc="left", weight="bold")
        ax.legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1.03,1.14))
    fig.suptitle("Pooling control    /    steps  ·  noise SD  ·  frame count", y=1.065)
    save(fig, dest, "pooling")


def comparison(dest):
    refs = historical()
    keys = ["chi", "P", "H", "Q", "peak", "edgeRate", "voteEdge"]
    labels = ["Euler", "Edges", "Topology", "Dissipation", "Interface", "Growth", "Median"]
    err = np.array([[100*(r[k]/r["ref"]-1) for k in keys] for r in refs.values()])
    fig, ax = plt.subplots(figsize=(10.6, 11.4), layout="constrained")
    ticks = [k.replace("phi0", r"$\phi_0$ = ").replace("chi", r"$\chi$ = ")
             .replace("M", "M = ").replace("kappa", r"$\kappa$ = ")
             .replace("mp", r"$m_p$ = ") for k in refs]
    ax.imshow(err, cmap=SIGNED, norm=TwoSlopeNorm(0, -85, 85), aspect="auto")
    for (i, j), v in np.ndenumerate(err):
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=10,
                color="white" if abs(v) > 47 else INK)
    for i in [6, 10, 14, 18]:
        ax.axhline(i+.5, color="white", lw=2)
    ax.set_yticks(range(len(ticks)), ticks)
    ax.set_xticks(range(len(keys)), [f"{k}\n{m:.2f}%" for k, m in zip(labels, abs(err).mean(0))])
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=7)
    ax.set_title("Signed time error (%)    /    blue = early    ·    red = late    ·    headers show MAPE",
                 pad=16, fontsize=13)
    save(fig, dest, "comparison")


def draw(source, dest):
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#b8cbd0",
                         "xtick.color": INK, "ytick.color": INK, "font.size": 10.5,
                         "figure.titlesize": 14, "axes.titlesize": 12,
                         "axes.spines.top": False, "axes.spines.right": False})
    for item in ("demo/fields.npz", "scan/scan.csv", "benchmark/mae.csv", "holdout/mae.csv"):
        if not (source / item).is_file():
            raise SystemExit(f"Missing {item}. Run demo, scan, benchmark and holdout first.")
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(source / "demo/fields.npz") as data:
        u, t = data["fields"], data["t"]
        if (u.shape != (61,128,128) or not np.allclose(t, np.arange(61)*4e-6, rtol=0, atol=1e-12)
                or not all(data[k] == v for k,v in dict(chi=4, phi=.4, seed=42, amplitude=.005).items())):
            raise ValueError("Run main.py demo with default settings first.")
    rows = csv_read(source / "demo/curve.csv")
    col = {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}
    np.testing.assert_allclose(col["time"], t)
    np.testing.assert_allclose(col["sigma"], u.std(axis=(1,2)))
    evolution(dest, u, 1e6*t, col)
    stability(dest, u, 1e6*t, col)
    scan(dest, source / "scan")
    inverse(dest, u, t)
    scores(dest, source)
    comparison(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "out")
    parser.add_argument("--dest", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    draw(args.source, args.dest)
