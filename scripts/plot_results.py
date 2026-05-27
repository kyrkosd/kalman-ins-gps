#!/usr/bin/env python3
"""
plot_results.py  --  Visualise Kalman filter INS/GPS fusion results.

Usage (run from the project root):
    python scripts/plot_results.py

Reads : results/sim_output.csv
Writes: results/trajectory.png
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "sim_output.csv")
OUT_PATH = os.path.join("results", "trajectory.png")


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def load_csv(path: str) -> dict:
    """Read the simulation CSV into a dict of numpy arrays."""
    if not os.path.exists(path):
        print(f"ERROR: '{path}' not found.\n"
              "Build and run the C++ simulation first:\n"
              "  cmake --build build --config Release\n"
              "  .\\build\\Release\\kalman_sim.exe")
        sys.exit(1)

    raw = np.genfromtxt(path, delimiter=",", names=True)
    return {name: raw[name] for name in raw.dtype.names}


# ---------------------------------------------------------------------------
# Outage window detection
# ---------------------------------------------------------------------------
def detect_outage(t: np.ndarray, gps_available: np.ndarray,
                  gps_rate: float = 1.0, dt: float = 0.1):
    """
    Return (t_start, t_end) of the GPS outage, or (None, None) if none found.

    GPS epochs are every gps_rate seconds.  During an outage, those epochs
    have gps_available == 0.  Steps between epochs always have gps_available
    == 0, so we must filter to epoch times first.
    """
    eps = dt * 0.5
    epoch_mask = (t % gps_rate) < eps          # rows that are GPS epochs
    denied_at_epoch = epoch_mask & (gps_available == 0)

    if not denied_at_epoch.any():
        return None, None

    denied_t = t[denied_at_epoch]
    return float(denied_t.min()), float(denied_t.max())


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def make_figure(d: dict) -> plt.Figure:
    t         = d["t"]
    true_px   = d["true_px"];  true_py  = d["true_py"]
    est_px    = d["est_px"];   est_py   = d["est_py"]
    std_px    = d["std_px"];   std_py   = d["std_py"]
    gps_avail = d["gps_available"]
    gps_mx    = d["gps_meas_px"]
    gps_my    = d["gps_meas_py"]

    # Errors
    err_px   = est_px - true_px
    err_py   = est_py - true_py
    err_norm = np.hypot(err_px, err_py)

    # GPS fix scatter (valid rows only)
    gps_mask = gps_avail.astype(bool)
    gps_sx   = gps_mx[gps_mask]
    gps_sy   = gps_my[gps_mask]

    # Outage
    out_start, out_end = detect_outage(t, gps_avail)
    arc_mask = np.zeros(len(t), dtype=bool)
    if out_start is not None:
        arc_mask = (t >= out_start) & (t <= out_end)

    # ---- Layout ----
    fig = plt.figure(figsize=(14, 9))
    fig.suptitle("Kalman Filter  ·  INS / GPS Fusion", fontsize=13, fontweight="bold")

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.50, wspace=0.35,
                           left=0.07, right=0.97, top=0.92, bottom=0.07)

    ax_traj = fig.add_subplot(gs[:, 0])
    ax_ex   = fig.add_subplot(gs[0, 1])
    ax_ey   = fig.add_subplot(gs[1, 1])
    ax_norm = fig.add_subplot(gs[2, 1])

    # ----------------------------------------------------------------
    # Panel A — 2-D trajectory
    # ----------------------------------------------------------------
    ax_traj.plot(true_px, true_py, "C0-",  lw=1.5, label="True trajectory", zorder=2)
    ax_traj.plot(est_px,  est_py,  "C1--", lw=1.5, label="KF estimate",     zorder=3)
    ax_traj.scatter(gps_sx, gps_sy, s=8, c="C2", alpha=0.6,
                    label="GPS fix", zorder=4)

    if arc_mask.any():
        ax_traj.plot(true_px[arc_mask], true_py[arc_mask],
                     color="salmon", lw=5, alpha=0.55,
                     label="GPS-denied arc", zorder=1)

    # Annotate start point
    ax_traj.plot(true_px[0], true_py[0], "ko", ms=6, zorder=5)
    ax_traj.annotate("start", xy=(true_px[0], true_py[0]),
                     xytext=(8, 6), textcoords="offset points", fontsize=8)

    ax_traj.set_xlabel("x  (m)")
    ax_traj.set_ylabel("y  (m)")
    ax_traj.set_title("Trajectory (x – y plane)")
    ax_traj.legend(fontsize=8, loc="lower right")
    ax_traj.set_aspect("equal")
    ax_traj.grid(True, alpha=0.3)

    # ----------------------------------------------------------------
    # Shared helper: shade the outage window on a time-series axis
    # ----------------------------------------------------------------
    def shade(ax):
        if out_start is not None:
            ax.axvspan(out_start, out_end, alpha=0.12, color="red",
                       label="GPS outage", zorder=0)

    # ----------------------------------------------------------------
    # Panel B — x position error with ±2σ
    # ----------------------------------------------------------------
    ax_ex.plot(t, err_px, color="C1", lw=0.9, label="x error")
    ax_ex.fill_between(t, -2 * std_px, 2 * std_px,
                       alpha=0.25, color="C1", label="±2σ")
    ax_ex.axhline(0, color="k", lw=0.5, ls="--")
    shade(ax_ex)
    ax_ex.set_ylabel("error  (m)")
    ax_ex.set_title("x position error  +  ±2σ bounds")
    ax_ex.legend(fontsize=7, loc="upper left", ncol=3)
    ax_ex.grid(True, alpha=0.3)
    ax_ex.tick_params(labelbottom=False)

    # ----------------------------------------------------------------
    # Panel C — y position error with ±2σ
    # ----------------------------------------------------------------
    ax_ey.plot(t, err_py, color="C0", lw=0.9, label="y error")
    ax_ey.fill_between(t, -2 * std_py, 2 * std_py,
                       alpha=0.25, color="C0", label="±2σ")
    ax_ey.axhline(0, color="k", lw=0.5, ls="--")
    shade(ax_ey)
    ax_ey.set_ylabel("error  (m)")
    ax_ey.set_title("y position error  +  ±2σ bounds")
    ax_ey.legend(fontsize=7, loc="upper left", ncol=3)
    ax_ey.grid(True, alpha=0.3)
    ax_ey.tick_params(labelbottom=False)

    # ----------------------------------------------------------------
    # Panel D — position error magnitude
    # ----------------------------------------------------------------
    ax_norm.plot(t, err_norm, color="C3", lw=1.0, label="|pos error|")
    shade(ax_norm)
    ax_norm.set_xlabel("time  (s)")
    ax_norm.set_ylabel("error  (m)")
    ax_norm.set_title("Position error magnitude")
    ax_norm.legend(fontsize=7, loc="upper left", ncol=2)
    ax_norm.grid(True, alpha=0.3)

    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    data = load_csv(CSV_PATH)
    fig  = make_figure(data)

    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved: {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
