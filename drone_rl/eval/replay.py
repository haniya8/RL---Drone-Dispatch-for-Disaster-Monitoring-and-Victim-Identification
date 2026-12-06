"""Trajectory replay / animation (Member 4).

Renders the frames the env records when ``cfg.record`` is true (see
``DroneEnv._record``): drone positions, fire, flood, and which victims have
been reported, over the static terrain and stations. matplotlib is imported
lazily. Needs no policy and nothing from training.
"""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import BLOCKED_ROAD, DEPLETED, OPEN, RUBBLE

# terrain base colours
_TERRAIN_COLORS = {OPEN: "#f5f5f0", BLOCKED_ROAD: "#c9a227", RUBBLE: "#8d7b68"}


def statics_from_env(env) -> dict:
    """Extract the static layers needed for rendering from a reset env."""
    s = env.state_obj
    return {
        "terrain": s.terrain.copy(),
        "stations": s.stations.copy(),
        "victims": [v.pos for v in s.victims],
        "H": s.cfg.grid_h,
        "W": s.cfg.grid_w,
    }


def _lazy_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _terrain_rgb(terrain: np.ndarray) -> np.ndarray:
    H, W = terrain.shape
    img = np.zeros((H, W, 3), float)
    for val, hexc in _TERRAIN_COLORS.items():
        mask = terrain == val
        rgb = tuple(int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5))
        img[mask] = rgb
    return img


def render_frame(frame: dict, statics: dict, ax) -> None:
    """Draw a single recorded frame onto a matplotlib Axes."""
    terrain = statics["terrain"]
    img = _terrain_rgb(terrain)
    ax.clear()
    ax.imshow(img, origin="upper", interpolation="nearest")

    fire = np.argwhere(frame["fire"])
    flood = np.argwhere(frame["flood"])
    if len(flood):
        ax.scatter(flood[:, 1], flood[:, 0], marker="s", s=90,
                   c="#2b7bba", edgecolors="none", alpha=0.8)
    if len(fire):
        ax.scatter(fire[:, 1], fire[:, 0], marker="s", s=90,
                   c="#e34a33", edgecolors="none", alpha=0.85)

    st = np.argwhere(statics["stations"])
    if len(st):
        ax.scatter(st[:, 1], st[:, 0], marker="P", s=120, c="#2ca25f",
                   edgecolors="k", linewidths=0.5, label="station")

    reported = frame.get("reported", [])
    for i, (r, c) in enumerate(statics["victims"]):
        done = reported[i] if i < len(reported) else False
        ax.scatter(c, r, marker="*", s=130,
                   c="#1a9850" if done else "#d73027",
                   edgecolors="k", linewidths=0.4)

    for a, (r, c) in frame["pos"].items():
        depleted = frame.get("status", {}).get(a) == DEPLETED
        ax.scatter(c, r, marker="o", s=70,
                   c="#555555" if depleted else "#3060d0",
                   edgecolors="w", linewidths=1.0)
        ax.annotate(a.split("_")[-1], (c, r), color="white", fontsize=7,
                    ha="center", va="center")

    ax.set_title(f"t = {frame['t']}")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, statics["W"] - 0.5)
    ax.set_ylim(statics["H"] - 0.5, -0.5)


def save_frame(trajectory: list, statics: dict, index: int,
               save_path: str) -> None:
    """Render one frame (by index; -1 = last) to an image file."""
    plt = _lazy_mpl()
    fig, ax = plt.subplots(figsize=(6, 6))
    render_frame(trajectory[index], statics, ax)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def animate(trajectory: list, statics: dict, save_path: str | None = None,
            fps: int = 5):
    """Build an animation of the recorded trajectory.

    If ``save_path`` ends in ``.gif`` it is written with Pillow; ``.mp4`` needs
    ffmpeg. Returns the ``FuncAnimation`` object (keep a reference to display).
    """
    if not trajectory:
        raise ValueError("empty trajectory; run with EnvConfig(record=True)")
    plt = _lazy_mpl()
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, ax = plt.subplots(figsize=(6, 6))

    def _update(i):
        render_frame(trajectory[i], statics, ax)
        return []

    anim = FuncAnimation(fig, _update, frames=len(trajectory),
                         interval=1000 / max(fps, 1), blit=False)
    if save_path:
        if save_path.endswith(".gif"):
            anim.save(save_path, writer=PillowWriter(fps=fps))
        else:
            anim.save(save_path, fps=fps)
        plt.close(fig)
    return anim
