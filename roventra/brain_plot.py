"""Interactive 3D Matplotlib DAG plot of unified Failure-Solution Brain Nodes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np

DEFAULT_BRAIN_PATH = Path("logs/qraezev_brain.json")

STANDARD_VIEWS: dict[str, tuple[float, float]] = {
    "Iso": (25.0, -45.0),
    "Front": (0.0, -90.0),
    "Back": (0.0, 90.0),
    "Left": (0.0, 180.0),
    "Right": (0.0, 0.0),
    "Top": (90.0, -90.0),
    "Bottom": (-90.0, -90.0),
}


def _node_parameter_vector(entry: dict) -> list[float]:
    """Extract all n numeric parameters from a node's failure & solution dicts."""
    vec: list[float] = []
    for section in ("failure", "solution"):
        data = entry.get(section, {})
        for key in sorted(data.keys()):
            val = data[key]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                vec.append(float(val))
    return vec


def project_nd_to_3d(
    vectors: list[list[float]] | np.ndarray,
    bound: float = 0.95,
) -> list[tuple[float, float, float]]:
    """Project n-dimensional parameter vectors to 3D space (PCA/SVD) and normalize to [-bound, +bound]^3."""
    if len(vectors) == 0:
        return []
    mat = np.asarray(vectors, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    n_samples, n_dims = mat.shape

    # Deterministic orthonormal n x 3 fallback basis for small sample counts (N < 3)
    rng = np.random.default_rng(42)
    q_basis, _ = np.linalg.qr(rng.standard_normal((max(n_dims, 3), 3)))
    fallback_basis = q_basis[:n_dims, :3]

    if n_samples == 1:
        raw_3d = mat @ fallback_basis
        norm = float(np.linalg.norm(raw_3d))
        if norm > 1e-9:
            raw_3d = (raw_3d / norm) * 0.35
        return [(float(raw_3d[0, 0]), float(raw_3d[0, 1]), float(raw_3d[0, 2]))]

    # Standardize each of the n parameter dimensions (zero mean, unit variance where std > 0)
    mean = mat.mean(axis=0)
    centered = mat - mean
    std = centered.std(axis=0)
    safe_std = np.where(std > 1e-9, std, 1.0)
    standardized = centered / safe_std

    if n_samples >= 3 and n_dims >= 3:
        _, singular_vals, vt = np.linalg.svd(standardized, full_matrices=False)
        basis = vt[:3].T  # (n_dims, 3)
        # Ensure consistent sign orientation across live updates
        for col in range(basis.shape[1]):
            if basis[0, col] < 0:
                basis[:, col] *= -1.0
        if np.sum(singular_vals > 1e-9) < 3:
            # Blend in orthonormal fallback along zero-variance directions
            projected = standardized @ basis
            for col in range(3):
                if col >= len(singular_vals) or singular_vals[col] <= 1e-9:
                    projected[:, col] = standardized @ fallback_basis[:, col]
        else:
            projected = standardized @ basis
    else:
        projected = standardized @ fallback_basis

    raw_points = [(float(row[0]), float(row[1]), float(row[2])) for row in projected]
    return _normalize_points_3d(raw_points, bound=bound)


def _halton(index: int, base: int) -> float:
    """Return the index-th Halton low-discrepancy number in [0, 1)."""
    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def compute_even_random_cube_layout(
    failure_nodes: list[dict],
    layout_state: dict | None = None,
    bound: float = 0.95,
) -> dict[str, tuple[float, float, float]]:
    """Spread nodes randomly and evenly across the [-bound, +bound]^3 cube with no optimization."""
    if not failure_nodes:
        return {}

    state = layout_state if layout_state is not None else {}
    positions: dict[str, tuple[float, float, float]] = state.setdefault("positions", {})
    if "shift" not in state:
        rng = np.random.default_rng()
        state["shift"] = (
            float(rng.random()),
            float(rng.random()),
            float(rng.random()),
        )
    sx, sy, sz = state["shift"]

    for idx, entry in enumerate(failure_nodes, start=1):
        nid = str(entry["node_id"])
        if nid not in positions:
            ux = (_halton(idx, 2) + sx) % 1.0
            uy = (_halton(idx, 3) + sy) % 1.0
            uz = (_halton(idx, 5) + sz) % 1.0
            positions[nid] = (
                bound * (2.0 * ux - 1.0),
                bound * (2.0 * uy - 1.0),
                bound * (2.0 * uz - 1.0),
            )

    return {
        str(entry["node_id"]): positions[str(entry["node_id"])]
        for entry in failure_nodes
    }


def _compute_axis_bounds(
    points: list[tuple[float, float, float]],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    """Compute (min, max) bounds for X, Y, Z axes."""
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return ((min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs)))


def _normalize_points_3d(
    points: list[tuple[float, float, float]],
    bound: float = 0.95,
) -> list[tuple[float, float, float]]:
    """Independently min-max normalize X, Y, Z coordinates into [-bound, +bound]."""
    bounds = _compute_axis_bounds(points)
    return _apply_bounds_3d(points, bounds, bound=bound)


def _apply_bounds_3d(
    points: list[tuple[float, float, float]],
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None,
    bound: float = 0.95,
) -> list[tuple[float, float, float]]:
    """Map points into [-bound, +bound]^3 using fixed per-axis (min, max) bounds."""
    if not points or bounds is None:
        return points

    def scale(val: float, lo: float, hi: float) -> float:
        span = hi - lo
        if span <= 1e-9:
            return 0.0
        return max(-1.0, min(1.0, bound * (2.0 * (val - lo) / span - 1.0)))

    bx, by, bz = bounds
    return [(scale(p[0], *bx), scale(p[1], *by), scale(p[2], *bz)) for p in points]


def load_brain_plot_data(brain_path: Path = DEFAULT_BRAIN_PATH) -> dict:
    """Load saved 3D DAG brain JSON, or return an empty structure."""
    if brain_path.exists():
        return json.loads(brain_path.read_text(encoding="utf-8"))
    return {"failure_nodes": [], "failure_edges": []}


def _init_brain_axes(ax, labels: tuple[str, str, str]) -> None:
    """Configure normalized 3D cube axes for a brain plot."""
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_zlim(-1.0, 1.0)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_zlabel(labels[2])


def _draw_single_brain_subplot(
    ax,
    coords_by_id: dict[str, tuple[float, float, float]],
    failure_nodes: list[dict],
    failure_edges: list[dict],
    title: str,
    axis_labels: tuple[str, str, str],
    initialized: bool,
) -> None:
    """Draw red neurons and ultra-thin translucent blue connections on one 3D subplot."""
    prev_elev = getattr(ax, "elev", None)
    prev_azim = getattr(ax, "azim", None)
    prev_xlim = ax.get_xlim3d() if initialized else (-1.0, 1.0)
    prev_ylim = ax.get_ylim3d() if initialized else (-1.0, 1.0)
    prev_zlim = ax.get_zlim3d() if initialized else (-1.0, 1.0)

    ax.cla()
    _init_brain_axes(ax, axis_labels)

    if failure_nodes:
        xs = [coords_by_id[str(e["node_id"])][0] for e in failure_nodes]
        ys = [coords_by_id[str(e["node_id"])][1] for e in failure_nodes]
        zs = [coords_by_id[str(e["node_id"])][2] for e in failure_nodes]
        ax.scatter(
            xs,
            ys,
            zs,
            c="#dc2626",
            s=32,
            alpha=0.92,
            edgecolors="#7f1d1d",
            linewidths=0.6,
            label="Neurons (Failure-Solution)",
        )

    # Ultra-thin translucent connection lines (NO arrows)
    for edge in failure_edges:
        src = str(edge["source_id"])
        dst = str(edge["target_id"])
        if src not in coords_by_id or dst not in coords_by_id:
            continue
        c1 = coords_by_id[src]
        c2 = coords_by_id[dst]
        strength = max(0.05, min(1.0, float(edge.get("strength", 0.5))))
        ax.plot(
            [c1[0], c2[0]],
            [c1[1], c2[1]],
            [c1[2], c2[2]],
            color="#2563eb",
            alpha=0.14 + 0.24 * strength,
            linewidth=0.25 + 0.35 * strength,
        )

    ax.set_title(title, fontsize=10.5)
    if failure_nodes:
        ax.legend(loc="upper left", fontsize=8.5)

    ax.set_xlim3d(prev_xlim)
    ax.set_ylim3d(prev_ylim)
    ax.set_zlim3d(prev_zlim)
    if initialized and prev_elev is not None and prev_azim is not None:
        ax.view_init(elev=prev_elev, azim=prev_azim)


def _append_brain_contents(ax_proj, ax_wiring, data: dict, state: dict) -> None:
    """Update both 3D plots: (1) nD->3D Parameter Projection and (2) Wiring-Minimized 3D Brain."""
    failure_nodes = data.get("failure_nodes", [])
    failure_edges = data.get("failure_edges", [])

    sig = (len(failure_nodes), len(failure_edges))
    if state.get("last_sig") == sig and state.get("initialized"):
        return

    initialized = bool(state.get("initialized"))
    n_dims = len(_node_parameter_vector(failure_nodes[0])) if failure_nodes else 9

    # Plot 1: nD -> 3D PCA/SVD projection normalized to [-1, +1]^3
    proj_coords: dict[str, tuple[float, float, float]] = {}
    if failure_nodes:
        nd_vectors = [_node_parameter_vector(entry) for entry in failure_nodes]
        norm_points = project_nd_to_3d(nd_vectors, bound=0.95)
        for entry, coord in zip(failure_nodes, norm_points):
            proj_coords[str(entry["node_id"])] = coord

    # Plot 2: Randomly & evenly spread across the 3D cube (no connection-length calculation)
    spread_state = state.setdefault("spread_layout", {})
    spread_coords = compute_even_random_cube_layout(
        failure_nodes, layout_state=spread_state, bound=0.95
    )

    edge_count = sum(
        1
        for e in failure_edges
        if str(e["source_id"]) in proj_coords and str(e["target_id"]) in proj_coords
    )

    _draw_single_brain_subplot(
        ax_proj,
        proj_coords,
        failure_nodes,
        failure_edges,
        title=f"Parameter Projection ({n_dims}D->3D Norm | {len(failure_nodes)} Nodes, {edge_count} Edges)",
        axis_labels=(
            f"PC1 ({n_dims}D->3D)",
            f"PC2 ({n_dims}D->3D)",
            f"PC3 ({n_dims}D->3D)",
        ),
        initialized=initialized,
    )
    _draw_single_brain_subplot(
        ax_wiring,
        spread_coords,
        failure_nodes,
        failure_edges,
        title=f"3D Brain Network (Evenly Spread Cube | {len(failure_nodes)} Nodes)",
        axis_labels=("Cube X", "Cube Y", "Cube Z"),
        initialized=initialized,
    )

    state["last_sig"] = sig
    state["initialized"] = True


def plot_brain_3d(
    brain_path: Path = DEFAULT_BRAIN_PATH,
    save_path: Path | None = None,
    show: bool = True,
) -> Path | None:
    """Render side-by-side interactive 3D Matplotlib Brain plots with SolidWorks-style view controls."""
    fig = plt.figure(figsize=(15.5, 7.6))
    ax_proj = fig.add_subplot(121, projection="3d")
    ax_wiring = fig.add_subplot(122, projection="3d")
    fig.subplots_adjust(left=0.04, right=0.97, top=0.92, bottom=0.14, wspace=0.08)

    plot_state: dict = {}
    _append_brain_contents(ax_proj, ax_wiring, load_brain_plot_data(brain_path), plot_state)
    ax_proj.view_init(*STANDARD_VIEWS["Iso"])
    ax_wiring.view_init(*STANDARD_VIEWS["Iso"])

    buttons: list[Button] = []
    live_timer = None
    if show:
        view_names = list(STANDARD_VIEWS.keys()) + ["Live: ON"]
        btn_width = 0.095
        gap = 0.012
        start_x = 0.08
        live_enabled = True
        last_mtime_ns = (
            brain_path.stat().st_mtime_ns if brain_path.exists() else None
        )

        def set_view(name: str) -> None:
            elev, azim = STANDARD_VIEWS[name]
            ax_proj.view_init(elev=elev, azim=azim)
            ax_wiring.view_init(elev=elev, azim=azim)
            fig.canvas.draw_idle()

        def refresh_data(_event=None, force: bool = True) -> None:
            nonlocal last_mtime_ns
            if not brain_path.exists():
                return
            try:
                mtime_ns = brain_path.stat().st_mtime_ns
                if not force and mtime_ns == last_mtime_ns:
                    return
                data = load_brain_plot_data(brain_path)
            except (OSError, json.JSONDecodeError):
                return

            last_mtime_ns = mtime_ns
            _append_brain_contents(ax_proj, ax_wiring, data, plot_state)
            fig.canvas.draw_idle()

        def toggle_live(_event=None) -> None:
            nonlocal live_enabled
            live_enabled = not live_enabled
            buttons[-1].label.set_text("Live: ON" if live_enabled else "Live: OFF")
            fig.canvas.draw_idle()

        for idx, label in enumerate(view_names):
            btn_ax = fig.add_axes([start_x + idx * (btn_width + gap), 0.03, btn_width, 0.05])
            btn = Button(btn_ax, label)
            if label == "Live: ON":
                btn.on_clicked(toggle_live)
            else:
                btn.on_clicked(lambda _ev, v=label: set_view(v))
            buttons.append(btn)

        def on_timer() -> None:
            if live_enabled:
                refresh_data(force=False)

        live_timer = fig.canvas.new_timer(interval=500)
        live_timer.add_callback(on_timer)
        live_timer.start()

        def on_scroll(event) -> None:
            target_ax = event.inaxes
            if target_ax not in (ax_proj, ax_wiring):
                return
            scale = 0.88 if event.button == "up" else 1.14
            for getter, setter in (
                (target_ax.get_xlim3d, target_ax.set_xlim3d),
                (target_ax.get_ylim3d, target_ax.set_ylim3d),
                (target_ax.get_zlim3d, target_ax.set_zlim3d),
            ):
                lo, hi = getter()
                mid = 0.5 * (lo + hi)
                half = max(0.35, min(8.0, 0.5 * (hi - lo) * scale))
                setter((mid - half, mid + half))
            fig.canvas.draw_idle()

        key_map = {
            "1": "Iso",
            "2": "Front",
            "3": "Back",
            "4": "Left",
            "5": "Right",
            "6": "Top",
            "7": "Bottom",
        }

        def on_key(event) -> None:
            if event.key in key_map:
                set_view(key_map[event.key])
            elif event.key == "r":
                refresh_data(force=True)
            elif event.key == "l":
                toggle_live()

        fig.canvas.mpl_connect("scroll_event", on_scroll)
        fig.canvas.mpl_connect("key_press_event", on_key)
        _wrap_fig_savefig_graph_only(fig, buttons)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight", pad_inches=0.15)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def _wrap_fig_savefig_graph_only(fig, buttons: list[Button]) -> None:
    """Wrap fig.savefig so toolbar Save and Ctrl+S export only the tight 3D graph."""
    orig_savefig = fig.savefig

    def save_graph_only(*args, **kwargs):
        for btn in buttons:
            btn.ax.set_visible(False)
        fig.subplots_adjust(bottom=0.05)
        kwargs.setdefault("bbox_inches", "tight")
        kwargs.setdefault("pad_inches", 0.15)
        try:
            return orig_savefig(*args, **kwargs)
        finally:
            for btn in buttons:
                btn.ax.set_visible(True)
            fig.subplots_adjust(bottom=0.14)
            fig.canvas.draw_idle()

    fig.savefig = save_graph_only


if __name__ == "__main__":
    plot_brain_3d(show=True)
