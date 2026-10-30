from typing import Any, Callable, Optional
import numpy as np

from .base import NetworkSnapshot, VisualAdapter


def get_node_status_color(direct: bool, mesh_connected: bool) -> str:
    if direct and mesh_connected:
        return "#3498db"
    if mesh_connected:
        return "#2ecc71"
    return "#e74c3c"


class DesktopMatplotlibAdapter(VisualAdapter):
    def __init__(self, ax=None, on_render_callback: Optional[Callable[[], None]] = None) -> None:
        self.ax = ax
        self.on_render_callback = on_render_callback
        self.last_snapshot: Optional[NetworkSnapshot] = None

    def set_axes(self, ax) -> None:
        self.ax = ax

    def on_simulation_start(self, initial_state: dict[str, Any]) -> None:
        pass

    def on_frame(self, snapshot: NetworkSnapshot) -> None:
        self.last_snapshot = snapshot
        if self.ax is not None:
            self.render(snapshot)
            if self.on_render_callback:
                self.on_render_callback()

    def on_simulation_end(self, final_results: dict[str, Any]) -> None:
        pass

    def render(self, snapshot: NetworkSnapshot) -> None:
        if self.ax is None:
            return

        from matplotlib.patches import Rectangle

        self.ax.clear()

        for obs in snapshot.obstacles:
            x, y, w, h = obs["x"], obs["y"], obs["w"], obs["h"]
            self.ax.add_patch(Rectangle((x, y), w, h, color="#e74c3c", alpha=0.35, zorder=1))

        positions = np.array(snapshot.positions, dtype=float)
        if len(positions) == 0:
            return

        parents = np.array(snapshot.parent, dtype=int)
        direct_links = np.array(snapshot.direct_links, dtype=bool)

        for i in range(1, len(positions)):
            p = int(parents[i])
            if p != -1 and p < len(positions):
                self.ax.annotate(
                    "",
                    xy=(positions[p, 0], positions[p, 1]),
                    xytext=(positions[i, 0], positions[i, 1]),
                    arrowprops=dict(
                        arrowstyle="->",
                        color="#27ae60",
                        alpha=0.45,
                        lw=1.6,
                        connectionstyle="arc3,rad=0.04",
                    ),
                    zorder=2,
                )

        for i in range(1, len(positions)):
            if i < len(direct_links) and direct_links[i]:
                self.ax.plot(
                    [positions[i, 0], positions[0, 0]],
                    [positions[i, 1], positions[0, 1]],
                    color="#2980b9",
                    alpha=0.25,
                    linewidth=1.0,
                    linestyle="--",
                    zorder=1,
                )

        if len(positions) > 1:
            colors = [
                get_node_status_color(
                    bool(direct_links[i]) if i < len(direct_links) else False,
                    int(parents[i]) != -1 if i < len(parents) else False,
                )
                for i in range(1, len(positions))
            ]
            self.ax.scatter(
                positions[1:, 0],
                positions[1:, 1],
                c=colors,
                s=50,
                edgecolors="#2c3e50",
                alpha=0.85,
                zorder=3,
                label="Sensors",
            )

        self.ax.scatter(
            positions[0, 0],
            positions[0, 1],
            c="#f1c40f",
            s=320,
            marker="*",
            edgecolors="#2c3e50",
            zorder=5,
            label="Gateway",
        )

        title = f"Time: {snapshot.time:.1f}s | Event: {snapshot.event.upper()} | PDR: {snapshot.pdr:.1f}%"
        self.ax.set_title(title, fontsize=10, fontweight="bold")
        self.ax.grid(True, linestyle=":", alpha=0.6)
