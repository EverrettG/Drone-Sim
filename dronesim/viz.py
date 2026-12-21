"""Figures and animation. Imports matplotlib lazily so the core package stays numpy-only."""
from __future__ import annotations

import numpy as np

from .avoidance import LABELS
from .quad import quat_to_rot

# Colour-blind-safe categorical palette; colour is tied to the policy everywhere.
COLORS = {"none": "#2a78d6", "potential_field": "#eb6834", "rvo": "#1baf7a"}
MARKERS = {"none": "o", "potential_field": "s", "rvo": "^"}
SHORT = {"none": "No avoidance", "potential_field": "Potential field", "rvo": "RVO"}
CRITICAL = "#d03b3b"
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "lines.linewidth": 2.0, "lines.markersize": 7,
        "legend.frameon": False,
    })
    return plt


def mean_ci(x, n_boot: int = 2000, seed: int = 0):
    """Mean and 95 % bootstrap confidence interval, ignoring NaNs."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n_boot, x.size)).mean(axis=1)
    return x.mean(), *np.percentile(boots, [2.5, 97.5])


def _series(ax, x, groups, color, marker, label):
    stats = np.array([mean_ci(g) for g in groups])
    ok = ~np.isnan(stats[:, 0])
    x = np.asarray(x)[ok]
    stats = stats[ok]
    ax.fill_between(x, stats[:, 1], stats[:, 2], color=color, alpha=0.15, linewidth=0)
    ax.plot(x, stats[:, 0], color=color, marker=marker, markeredgecolor=SURFACE, markeredgewidth=1.5,
            label=label, clip_on=False, zorder=3)
    return x, stats


def _end_labels(ax, ends, min_gap_frac=0.075):
    """Direct labels at the right end of each line, nudged apart so they never overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    over = ys[-1] - (hi - 0.02 * (hi - lo))
    if over > 0:
        ys = [y - over for y in ys]
    for (x, _, text), y in zip(ends, ys):
        ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK2, annotation_clip=False)


def plot_fleet_study(rows: list[dict], path: str, subtitle: str = ""):
    """Small multiples: losses, completion and transit time against fleet size."""
    plt = _style()
    sizes = sorted({r["n"] for r in rows})
    policies = [p for p in COLORS if any(r["policy"] == p for r in rows)]
    panels = [
        ("loss_rate", 100.0, "Drones lost", "% of fleet", None),
        ("arrival_rate", 100.0, "Drones that reached their goal", "% of fleet", (0, 100)),
        ("mean_arrival_time", 1.0, "Transit time of drones that arrived", "seconds", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for ax, (key, scale, title, unit, ylim) in zip(axes, panels):
        ends = []
        for pol in policies:
            groups = [[r[key] * scale for r in rows if r["policy"] == pol and r["n"] == n] for n in sizes]
            x, st = _series(ax, sizes, groups, COLORS[pol], MARKERS[pol], LABELS[pol])
            if len(x):
                ends.append((x[-1], st[-1, 0], SHORT[pol]))
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xlabel("Fleet size (drones in a 20 x 20 x 6 m volume)")
        ax.set_xticks(sizes)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=0)
            ax.set_ylim(top=ax.get_ylim()[1] * 1.1)
        ax.set_xlim(sizes[0] - 1, sizes[-1] + 1)
        _end_labels(ax, ends)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.045, 0.93), ncol=3, fontsize=9.5)
    fig.suptitle("Avoidance policy vs traffic density", x=0.05, y=0.995, ha="left", fontsize=14, fontweight="bold")
    if subtitle:
        fig.text(0.95, 0.975, subtitle, ha="right", va="top", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0.03, 0, 0.94, 0.9), w_pad=5.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_margin_study(rows: list[dict], path: str, subtitle: str = ""):
    """Trade study: RVO safety margin against losses and transit time (single series)."""
    plt = _style()
    margins = sorted({r["margin"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    for ax, (key, scale, title, unit) in zip(axes, [
        ("loss_rate", 100.0, "Drones lost", "% of fleet"),
        ("mean_arrival_time", 1.0, "Transit time of drones that arrived", "seconds"),
    ]):
        groups = [[r[key] * scale for r in rows if r["margin"] == m] for m in margins]
        _series(ax, margins, groups, COLORS["rvo"], MARKERS["rvo"], "RVO")
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xlabel("Safety margin added to combined radius (m)")
        ax.set_xticks(margins)
        ax.set_ylim(bottom=0)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.1)
    fig.suptitle("RVO safety margin: what it buys and what it costs", x=0.06, y=0.995, ha="left",
                 fontsize=14, fontweight="bold")
    if subtitle:
        fig.text(0.06, 0.915, subtitle, ha="left", va="top", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0.03, 0, 0.98, 0.88), w_pad=4)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_separation(results: dict, path: str):
    """Closest pair distance over time for one scenario flown under each policy."""
    plt = _style()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    contact = 2.0 * next(iter(results.values())).config.quad.radius
    t_end = max(r.t[-1] for r in results.values())
    ends = []
    for pol, r in results.items():
        ok = np.isfinite(r.min_sep)
        ax.plot(r.t[ok], r.min_sep[ok], color=COLORS[pol], label=LABELS[pol])
        ends.append((r.t[ok][-1], r.min_sep[ok][-1], SHORT[pol]))
        hits = [c.t for c in r.contacts]
        if hits:
            ax.plot(hits, np.full(len(hits), contact), linestyle="none", marker="x", markersize=8,
                    markeredgewidth=2, color=COLORS[pol], zorder=4)
    ax.axhline(contact, color=CRITICAL, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.annotate(f"contact ({contact:.2f} m)     x = impact", (t_end * 1.02, contact), xytext=(-4, -12),
                textcoords="offset points", ha="right", fontsize=9, color=INK2)
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0.4, 9)
    ax.set_xlim(0, t_end * 1.02)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Closest pair, centre to centre (m)")
    ax.set_title("Minimum separation in the fleet")
    ax.legend(loc="lower right", fontsize=9, bbox_to_anchor=(1.0, 0.12))
    for x, y, text in ends:
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK2, annotation_clip=False)
    fig.subplots_adjust(right=0.86)
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def animate(results: dict, path: str, stride: int = 2, trail_s: float = 1.6, draw_scale: float = 3.0):
    """Side-by-side 3-D replay of the same scenario under each policy, saved as a GIF."""
    plt = _style()
    from matplotlib.animation import FuncAnimation, PillowWriter

    pols = list(results)
    first = results[pols[0]]
    n = first.p.shape[1]
    dt_log = first.t[1] - first.t[0]
    n_frames = max(len(r.t) for r in results.values())
    trail = int(trail_s / dt_log)
    P = first.config.quad
    arm = P.arm * draw_scale
    arms_body = arm / np.sqrt(2) * np.array([[1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0]], dtype=float)

    pts = np.concatenate([first.starts, first.goals])
    half = max(np.abs(pts[:, :2]).max() * 1.12, 6.0)
    z_top = max(pts[:, 2].max() + 5.0, 12.0)

    fig = plt.figure(figsize=(13.2, 5.0))
    art = []
    for col, pol in enumerate(pols):
        r = results[pol]
        ax = fig.add_subplot(1, len(pols), col + 1, projection="3d")
        ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_zlim(0, z_top)
        ax.set_box_aspect((2 * half, 2 * half, z_top), zoom=1.3)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0)); axis._axinfo["grid"]["color"] = GRID
            axis.set_ticklabels([]); axis.line.set_color(GRID)
        ax.tick_params(length=0)
        ax.scatter(*r.goals.T, s=14, facecolors="none", edgecolors=MUTED, linewidths=0.8, depthshade=False)
        ax.text2D(0.5, 0.985, LABELS[pol], transform=ax.transAxes, ha="center", va="top",
                  fontsize=12, fontweight="bold", color=INK)
        status = ax.text2D(0.5, 0.915, "", transform=ax.transAxes, ha="center", va="top", fontsize=9.5, color=INK2)
        trails = [ax.plot([], [], [], color=COLORS[pol], linewidth=1.0, alpha=0.45)[0] for _ in range(n)]
        arm_lines = [ax.plot([], [], [], color=INK, linewidth=1.3)[0] for _ in range(2 * n)]
        (alive,) = ax.plot([], [], [], linestyle="none", marker="o", markersize=6.5, color=COLORS[pol],
                           markeredgecolor=SURFACE, markeredgewidth=0.8)
        (dead,) = ax.plot([], [], [], linestyle="none", marker="x", markersize=7, markeredgewidth=2, color=CRITICAL)
        (flash,) = ax.plot([], [], [], linestyle="none", marker="*", markersize=15, color=CRITICAL,
                           markeredgecolor=SURFACE, markeredgewidth=0.6)
        art.append((ax, r, status, trails, arm_lines, alive, dead, flash))
    fig.text(0.5, 0.035, "o powered     x disabled by impact     * impact          "
             f"same starts and goals in every panel, airframes drawn at {draw_scale:g}x",
             ha="center", fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.06, wspace=0.0)

    def update(frame):
        k_req = frame * stride
        for ax, r, status, trails, arm_lines, alive, dead, flash in art:
            k = min(k_req, len(r.t) - 1)
            p, pw = r.p[k], r.powered[k]
            R = quat_to_rot(r.q[k])
            lo = max(0, k - trail)
            for i in range(n):
                seg = r.p[lo:k + 1, i]
                trails[i].set_data_3d(seg[:, 0], seg[:, 1], seg[:, 2])
                tips = p[i] + arms_body @ R[i].T
                arm_lines[2 * i].set_data_3d(*tips[:2].T)
                arm_lines[2 * i + 1].set_data_3d(*tips[2:].T)
            alive.set_data_3d(*p[pw].T)
            dead.set_data_3d(*p[~pw].T)
            t = r.t[k]
            recent = np.array([c.point for c in r.contacts if 0.0 <= t - c.t < 0.35]).reshape(-1, 3)
            flash.set_data_3d(*recent.T)
            hits = sum(c.t <= t for c in r.contacts)
            status.set_text(f"t = {t:4.1f} s    impacts {hits}    lost {int((~pw).sum())}/{n}")
            ax.view_init(elev=24, azim=-62 + 0.25 * frame)
        return []

    frames = int(np.ceil(n_frames / stride)) + 12          # hold the final state briefly
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=round(1.0 / (dt_log * stride))), dpi=72)
    plt.close(fig)
