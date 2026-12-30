"""Phase 1 charts. Static images: values are labelled directly, one colour for one series."""
import matplotlib.pyplot as plt
import numpy as np

BLUE, INK, SOFT, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": "white",
                     "savefig.bbox": "tight", "savefig.dpi": 160})


def bars(names, values, title, path, fmt="{:.0f}", xlabel=""):
    """Horizontal bars with the value written at each end."""
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(names) + 1.1))
    y = np.arange(len(names))[::-1]
    ax.barh(y, values, height=0.62, color=BLUE)
    top = max([*values, 1e-9])
    for yy, v in zip(y, values):
        ax.text(v + top * 0.012, yy, fmt.format(v), va="center", color=INK)
    ax.set(yticks=y, yticklabels=names, title=title, xlabel=xlabel, xlim=(0, top * 1.14))
    ax.tick_params(left=False, bottom=False, labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    fig.savefig(path)
    return fig


def histograms(series, title, path, bins=30):
    """One small panel per measure; each has its own unit, so each has its own axis. A line marks the median."""
    n = len(series)
    cols = min(n, 3)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.5 * rows + 0.4), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax, (name, v) in zip(axes.ravel(), series.items()):
        v = np.asarray([x for x in v if x is not None], float)
        ax.hist(v, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
        ax.axvline(np.median(v), color=INK, lw=1)
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel(f"median {np.median(v):.3g}")
        ax.tick_params(axis="y", colors=SOFT)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("receipts")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def gallery(images, captions, title, path, cols=3):
    rows = -(-len(images) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 4.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, im, c in zip(axes.ravel(), images, captions):
        ax.imshow(im)
        ax.set_title(c, fontsize=9, fontweight="normal")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    return fig


# ---------------------------------------------------------------- confidence charts
ORANGE, AQUA = "#f47230", "#00b894"


def risk_coverage(curves, title, path, targets=(5, 2)):
    """One panel per data set. curves: {panel: {name: (coverage, risk)}}. Colour belongs to the score, not its rank."""
    fig, axes = plt.subplots(1, len(curves), figsize=(4.6 * len(curves), 3.5), sharey=True, squeeze=False)
    for ax, (panel, lines) in zip(axes[0], curves.items()):
        for (name, (cover, risk)), colour in zip(lines.items(), (BLUE, ORANGE, AQUA)):
            skip = max(1, len(cover) // 50)              # the first few answers jump about and say little
            ax.plot(100 * cover[skip:], 100 * risk[skip:], color=colour, lw=2, label=name)
        for t in targets:
            ax.axhline(t, color=SOFT, lw=0.8, ls=(0, (4, 3)))
            ax.text(101, t, f"{t}%\ntarget", color=SOFT, fontsize=8, va="center")
        ax.set(title=panel, xlabel="answers accepted (%)", xlim=(0, 100))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("wrong among accepted (%)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    return fig


def right_and_wrong(conf, correct, title, path):
    """Where right and wrong answers fall. Shares, because right answers far outnumber wrong ones."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    names = ["below 0.5", "0.5 to 0.9", "0.9 to 0.99", "0.99 to 0.999", "above 0.999"]
    band = np.digitize(conf, [0.5, 0.9, 0.99, 0.999])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for k, (mask, colour, name) in enumerate(((correct, BLUE, "right"), (~correct, ORANGE, "wrong"))):
        share = 100 * np.bincount(band[mask], minlength=5) / max(mask.sum(), 1)
        bars_ = ax.bar(np.arange(5) + (k - 0.5) * 0.4, share, 0.38, color=colour, label=f"{name} ({mask.sum()} answers)")
        ax.bar_label(bars_, fmt="%.0f%%", fontsize=8.5, color=INK, padding=2)
    ax.set(xticks=range(5), xticklabels=names, title=title, xlabel="confidence", ylim=(0, 112))
    ax.tick_params(left=False, labelleft=False, bottom=False)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path)
    return fig


def weights(names, values, title, path):
    """Signed bars: blue raises confidence, orange lowers it. The sign is also written on each bar."""
    order = np.argsort(np.abs(values))
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(names) + 1.0))
    v = np.asarray(values)[order]
    ax.barh(range(len(v)), v, height=0.62, color=[BLUE if x > 0 else ORANGE for x in v])
    room = 0.02 * max(np.abs(v).max(), 1e-9)
    for y, x in enumerate(v):
        ax.text(x + (room if x >= 0 else -room), y, f"{x:+.2f}", va="center", ha="left" if x >= 0 else "right", fontsize=8.5)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set(yticks=range(len(v)), yticklabels=np.asarray(names)[order], title=title)
    ax.margins(x=0.14)
    ax.tick_params(left=False, bottom=False, labelbottom=False)
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.savefig(path)
    return fig
