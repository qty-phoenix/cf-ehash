"""Two-row figure of full and level-ablated reconstructions for UVFData2 frame 414.

Run with Python, Matplotlib and NumPy. The default input is the archived
near32 directory in this checkout. Use --source to supply a different path
to the same data.npz and metrics.csv. The optional nature-figure alignment
auditor is detected on PYTHONPATH. All coordinates in the layout are in mm.
"""
from pathlib import Path
import argparse
import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[4] / "results/level_6plus6_ep301_frame0259/near32"
CROP = np.s_[:, 80:560]
WIDTH_MM = 183
HEIGHT_MM = 68
PANEL = 24
GAP = 2
LEFT = 1.5
INK, COARSE, FINE = "#142C43", "#24678F", "#B24C1A"
SIGNED = LinearSegmentedColormap.from_list(
    "signed", ["#72e6fa", "#247598", "#101825", "#C05B24", "#FFDB62"]
)
ERROR_SCALE = Normalize(vmin=-0.10, vmax=0.10, clip=True)
ROW_IDS = [["gt", *[f"L{i}" for i in range(1, 7)]],
           ["full", *[f"L{i}" for i in range(7, 13)]]]


def read_frame(source):
    with (source / "metrics.csv").open(newline="") as f:
        metrics = {r["condition"]: r for r in csv.DictReader(f)}
    with np.load(source / "data.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for row in ROW_IDS for name in row}
    for name, value in data.items():
        if value.shape != (480, 640) or not np.isfinite(value).all():
            raise ValueError(f"Invalid source image {name}")
    gt, full = data["gt"], data["full"]
    base = np.abs(full - gt)
    panels = {"gt": gt[CROP], "full": full[CROP]}
    for i in range(1, 13):
        key = f"L{i}"
        # Compute on the original frame first, exactly as in crop480/plot.py.
        delta = np.abs(data[key] - gt) - base
        np.testing.assert_allclose(delta.mean(), float(metrics[key]["delta_mae"]),
                                   atol=1e-7, rtol=0)
        panels[key] = delta[CROP]
    return panels, metrics


def verify_layout(fig, axes, scale, output):
    fig.canvas.draw()
    rects = np.array([ax.get_window_extent().bounds for ax in axes])
    rects = rects.reshape(2, 7, 4) * 25.4 / fig.dpi
    np.testing.assert_allclose(rects[:, :, 2:], PANEL, atol=1e-6)
    np.testing.assert_allclose(rects[0, :, 0], rects[1, :, 0], atol=1e-6)
    np.testing.assert_allclose(np.diff(rects[:, :, 0], axis=1), PANEL + GAP, atol=1e-6)
    np.testing.assert_allclose(np.diff(rects[:, :, 1], axis=1), 0, atol=1e-6)
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ModuleNotFoundError as exc:
        if exc.name != "audit_panel_alignment":
            raise
        return
    require_matplotlib_panel_alignment(
        fig, exclude_axes=[scale], panel_ids=ROW_IDS[0] + ROW_IDS[1],
        row_groups=ROW_IDS, column_groups=[list(pair) for pair in zip(*ROW_IDS)],
        json_out=output / "figure2.alignment.json", strict=True,
    )


def draw(source, output):
    panels, metrics = read_frame(source)
    output.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7.2, "text.color": INK, "figure.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "frame414-publication",
    })
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), dpi=300)

    def box(x, y, w, h):
        return fig.add_axes([x / WIDTH_MM, 1 - (y + h) / HEIGHT_MM,
                             w / WIDTH_MM, h / HEIGHT_MM])

    def label(x, y, text, align="left", color=INK, weight="normal"):
        fig.text(x / WIDTH_MM, 1 - y / HEIGHT_MM, text, va="center",
                 ha=align, color=color, weight=weight)

    axes = []
    for row, keys in enumerate(ROW_IDS):
        top = (4.8, 34.6)[row]
        color = (COARSE, FINE)[row]
        for col, key in enumerate(keys):
            x = LEFT + col * (PANEL + GAP)
            # Keep Agg's ceil(width) at 960 px even with floating-point roundoff.
            side = PANEL - 1e-8
            ax = box(x, top, side, side)
            axes.append(ax)
            ax.set_axis_off()
            if col == 0:
                title = ("Ground Truth", "Full Reconstruction")[row]
                label(x + PANEL / 2, top - 2.3, title, "center", weight="bold")
                gray = np.rint(np.clip(panels[key], 0, 1) * 255).astype(np.uint8)
                pixels = np.repeat(gray[..., None], 3, axis=2)
            else:
                label(x, top - 2.3, key, color=color, weight="bold")
                label(x + PANEL, top - 2.3, "Grid " + metrics[key]["masked_grid"], "right")
                pixels = SIGNED(ERROR_SCALE(panels[key]), bytes=True)
            ax.imshow(pixels, interpolation="none", aspect="auto")

    for y, group, description, color in [
        (61.8, "L1–6", "Shared coarse levels", COARSE),
        (65.4, "L7–12", "Expert-specific fine levels", FINE),
    ]:
        label(LEFT, y, group, color=color, weight="bold")
        label(LEFT + 9, y, description, color=color, weight="bold")

    # Align the shared scale with the three central columns of the five-column key.
    start = LEFT + 3 * (PANEL + GAP)
    span = 3 * PANEL + 2 * GAP
    scale = box(start, 60.9, span, 2.2)
    scale.imshow(np.linspace(-.1, .1, 256)[None, :], norm=ERROR_SCALE,
                 cmap=SIGNED, aspect="auto", interpolation="nearest")
    scale.set_axis_off()
    label(start - 3, 62, "Error Decrease", "right")
    label(start + span + 3, 62, "Error Increase")
    for x, text in [(start, "≤ −0.10"), (start + span / 2, "0"), (start + span, "≥ +0.10")]:
        label(x, 65.4, text, "center")

    verify_layout(fig, axes, scale, output)
    fig.savefig(output / "figure2.pdf", metadata={"CreationDate": None})
    fig.savefig(output / "figure2.svg", metadata={"Date": None})
    # 1016 dpi gives exactly two output pixels per input pixel at 24 mm.
    fig.savefig(output / "figure2.png", dpi=1016)
    fig.savefig(output / "preview.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    draw(args.source, args.output)
