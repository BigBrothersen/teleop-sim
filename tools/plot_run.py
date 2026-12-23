#!/usr/bin/env python3
"""Plot one run of teleop_sim.

    python tools/plot_run.py logs/nominal.csv --out plots/

Writes <run>_path.png and <run>_error.png, plus <run>_timing.png when the log has real timing
(simulated-time runs do not).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt
import numpy as np

# These must match the C++ side (parameter table in brief.md).
TICK_S = 0.001
CIRCLE_CENTRE_M = (0.35, 0.20)   # intended tip path
CIRCLE_RADIUS_M = 0.02
CIRCLE_FREQ_HZ = 0.25
SETTLE_S = 1.0                   # RMS errors are measured after this time, while Following
STATES = ["Ready", "Following", "Holding", "SafeHold"]   # LogRecord::state = 0, 1, 2, 3
FOLLOWING = 1

SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
STATE_FILL = {0: "#f3f3f3", 2: "#fdf0d0", 3: "#f9dcdc"}   # Following stays white

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlelocation": "left", "axes.titlesize": 12, "font.size": 10,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "legend.frameon": False,
})


def load(path):
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    if data.dtype.names is None or "tick" not in data.dtype.names or data.size == 0:
        sys.exit(f"{path}: no data rows")
    return data


def intended_path(t):
    """Where the tip should be: the surgeon's circle without tremor, noise or filter delay."""
    angle = 2 * np.pi * CIRCLE_FREQ_HZ * t
    return (CIRCLE_CENTRE_M[0] + CIRCLE_RADIUS_M * np.cos(angle),
            CIRCLE_CENTRE_M[1] + CIRCLE_RADIUS_M * np.sin(angle))


def spans(mask):
    """(first, last) index of every run of True values."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    return list(zip(edges[::2], edges[1::2] - 1))


def rms(error, t, state):
    """RMS over the cycles where the arm should be tracking: a frozen arm is not a tracking error."""
    settled = error[(t >= SETTLE_S) & (state == FOLLOWING) & np.isfinite(error)]
    return float(np.sqrt(np.mean(settled ** 2))) if settled.size else float("nan")


def plot_path(d, run, out):
    fig, (whole, zoom) = plt.subplots(1, 2, figsize=(11, 5.6))
    for ax in (whole, zoom):
        ax.plot(d["raw_x"] * 1e3, d["raw_y"] * 1e3, color=BLUE, lw=1.0,
                label="Scaled hand, with tremor")
        ax.plot(d["tip_x"] * 1e3, d["tip_y"] * 1e3, color=ORANGE, lw=2.0, label="Instrument tip")
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
    whole.set_title("Whole run")

    # Zoom on the top of the circle.
    cx, cy = CIRCLE_CENTRE_M[0] * 1e3, (CIRCLE_CENTRE_M[1] + CIRCLE_RADIUS_M) * 1e3
    zoom.set_xlim(cx - 5, cx + 5)
    zoom.set_ylim(cy - 5, cy + 5)
    zoom.set_title("Top of the circle, 10 mm window")
    whole.add_patch(plt.Rectangle((cx - 5, cy - 5), 10, 10, fill=False, ec=INK_2, lw=1.0))

    fig.suptitle(f"{run}: hand path and instrument tip path", x=0.02, ha="left", fontsize=14)
    handles, labels = whole.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2)
    save(fig, out / f"{run}_path.png")


def plot_error(d, run, out):
    t = (d["tick"] + 1) * TICK_S         # tick 0 already advances the hand by 1 ms
    target_err = np.hypot(d["tip_x"] - d["target_x"], d["tip_y"] - d["target_y"]) * 1e3

    fig, ax = plt.subplots(figsize=(11, 4.8))
    if not run.startswith("unreachable"):             # there the hand leaves the circle on purpose
        ix, iy = intended_path(t)
        path_err = np.hypot(d["tip_x"] - ix, d["tip_y"] - iy) * 1e3
        path_rms = rms(path_err, t, d["state"])
        ax.plot(t, path_err, color=BLUE, lw=2.0,
                label=f"Against the intended path (RMS {path_rms:.2f} mm)")
        print(f"RMS error against the intended path: {path_rms:.3f} mm")
    target_rms = rms(target_err, t, d["state"])
    ax.plot(t, target_err, color=ORANGE, lw=2.0,
            label=f"Against the filtered target (RMS {target_rms:.2f} mm)")
    print(f"RMS error against the filtered target: {target_rms:.3f} mm")

    ax.set_xlim(0, t[-1])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance (mm)")
    ax.set_title(f"RMS counts Following cycles after {SETTLE_S:g} s", fontsize=10, color=INK_2, pad=22)
    top = ax.get_xaxis_transform()       # x in seconds, y as a fraction of the axes

    for state, name in enumerate(STATES):
        for first, last in spans(d["state"] == state):
            if state in STATE_FILL:
                ax.axvspan(t[first], t[last], color=STATE_FILL[state], lw=0, zorder=0)
            if t[last] - t[first] > 0.06 * t[-1]:
                ax.text((t[first] + t[last]) / 2, 1.015, name, transform=top, ha="center",
                        va="bottom", color=INK_2)

    events = [(t[first], f"NaN sensor, {last - first + 1} cycles")
              for first, last in spans(~np.isfinite(d["q1"]) | ~np.isfinite(d["q2"]))]
    gaps = np.diff(d["tick"])
    events += [(t[i], f"stall, {int(gaps[i]) - 1} missed cycles") for i in np.flatnonzero(gaps > 1)]
    for when, what in events:
        ax.axvline(when, color=INK_2, lw=1.5, ls=(0, (4, 2.7)))
        ax.annotate(what, (when, 0.97), xycoords=top, xytext=(5, 0), textcoords="offset points",
                    va="top", color=INK)

    fig.suptitle(f"{run}: tracking error", x=0.02, ha="left", fontsize=14)
    fig.legend(loc="upper right", ncols=2)
    save(fig, out / f"{run}_error.png")


def plot_timing(d, run, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, column, title in ((axes[0], "lateness_us", "Wake-up lateness"),
                              (axes[1], "prev_step_us", "Step time")):
        values = d[column][1:] if column == "prev_step_us" else d[column]   # first cycle has none
        p99, worst = np.percentile(values, 99), values.max()
        ax.hist(values, bins=60, color=BLUE, rwidth=0.9)
        ax.set_yscale("log")             # the rare slow cycles are the interesting ones
        ax.axvline(p99, color=INK_2, lw=1.5, ls=(0, (4, 2.7)))
        ax.annotate(f"p99 {p99:.1f} µs", (p99, 0.97), xycoords=ax.get_xaxis_transform(),
                    xytext=(5, 0), textcoords="offset points", va="top", color=INK)
        ax.set_title(f"{title}, max {worst:.1f} µs")
        ax.set_xlabel("µs")
        ax.set_ylabel("Cycles (log scale)")
        print(f"{title}: p99 {p99:.1f} us, max {worst:.1f} us")
    fig.suptitle(f"{run}: loop timing", x=0.02, ha="left", fontsize=14)
    save(fig, out / f"{run}_timing.png")


def save(fig, path):
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description="Plot one run of teleop_sim.")
    parser.add_argument("csv", type=Path, help="log file, for example logs/nominal.csv")
    parser.add_argument("--out", type=Path, default=Path("plots"), help="output folder")
    args = parser.parse_args()
    if not args.csv.is_file():
        sys.exit(f"{args.csv}: no such file")

    data = load(args.csv)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_path(data, args.csv.stem, args.out)
    plot_error(data, args.csv.stem, args.out)
    if data["lateness_us"].any():
        plot_timing(data, args.csv.stem, args.out)


if __name__ == "__main__":
    main()
