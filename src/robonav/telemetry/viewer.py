"""Turns a recorded drive into a picture and an animation."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw into files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from robonav.robot_spec import ROBOT_RADIUS
from robonav.sim.scenario import Scenario

COLORS = {"navigating": "#257de0", "blocked": "#eda100", "safety stop": "#dc3c3d"}
OTHER = "#666666"        # idle, goal reached, failed
STEPS_PER_FRAME = 4      # 0.4 s of driving per picture ...
FRAMES_PER_SECOND = 10   # ... ten pictures a second: four times real time


class DriveViewer:
    def __init__(self, room: Scenario, steps: list[dict]):
        self.steps = steps
        self.time = np.array([s["time"] for s in steps])
        self.x = np.array([s["x"] for s in steps])
        self.y = np.array([s["y"] for s in steps])
        self.colors = [COLORS.get(s["state"], OTHER) for s in steps]

        self.figure = plt.figure(figsize=(10, 5.4), layout="constrained")
        grid = self.figure.add_gridspec(2, 2, width_ratios=[1.15, 1])
        self.title = self.figure.suptitle("", x=0.02, ha="left")
        self._draw_room(self.figure.add_subplot(grid[:, 0]), room)
        speed = self.figure.add_subplot(grid[0, 1])
        nearest = self.figure.add_subplot(grid[1, 1], sharex=speed)
        self._draw_line(speed, "v", "Measured speed (m/s)")
        self._draw_line(nearest, "nearest", "Nearest obstacle (m)")
        nearest.set_xlabel("Time (s)")
        self.cursors = [ax.axvline(0, color="#191919", lw=1) for ax in (speed, nearest)]
        self.figure.canvas.draw()                # arrange everything once ...
        self.figure.set_layout_engine("none")    # ... not again for every frame

    def _draw_room(self, ax, room: Scenario) -> None:
        size = room.world.size
        ax.set(xlim=(0, size), ylim=(0, size), aspect="equal", xlabel="x (m)", ylabel="y (m)")
        for o in room.world.obstacles:
            ax.add_patch(plt.Circle((o.x, o.y), o.radius, color="#c4c4c4"))
        ax.plot(room.start.x, room.start.y, "s", color="#191919", ms=7, label="start")
        ax.plot(room.goal_x, room.goal_y, "*", color="#008a17", ms=16, label="goal")
        for state, color in COLORS.items():
            ax.plot([], [], "o", color=color, ms=5, label=state)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=5, frameon=False,
                  fontsize=8, handletextpad=0.2, columnspacing=1.0)
        self.trail = ax.scatter([], [], s=9)
        self.body = ax.add_patch(plt.Circle((0, 0), ROBOT_RADIUS, fc="white", ec="#191919", lw=1.5,
                                            zorder=3))
        self.nose, = ax.plot([], [], color="#191919", lw=2, zorder=4)

    def _draw_line(self, ax, name: str, title: str) -> None:
        ax.plot(self.time, [s[name] for s in self.steps], color=COLORS["navigating"], lw=1.5)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(color="#e8e8e8")
        ax.spines[["top", "right"]].set_visible(False)

    def show(self, i: int) -> None:
        """Draw everything as it was at step i."""
        step = self.steps[i]
        x, y, theta = step["x"], step["y"], step["theta"]
        self.trail.set_offsets(np.column_stack([self.x[:i + 1], self.y[:i + 1]]))
        self.trail.set_color(self.colors[:i + 1])
        self.body.center = (x, y)
        self.nose.set_data([x, x + ROBOT_RADIUS * np.cos(theta)],
                           [y, y + ROBOT_RADIUS * np.sin(theta)])
        for cursor in self.cursors:
            cursor.set_xdata([step["time"]] * 2)
        reason = f"   supervisor: {step['reason']}" if step["reason"] else ""
        self.title.set_text(f"{step['time']:5.1f} s   {step['state']}{reason}")

    def save(self, path: str | Path) -> None:
        """.png = the last moment with the whole path, .gif = the whole drive."""
        last = len(self.steps) - 1
        if Path(path).suffix == ".gif":
            frames = [*range(0, last, STEPS_PER_FRAME), *[last] * 10]  # hold the end for 1 s
            movie = FuncAnimation(self.figure, self.show, frames=frames, init_func=lambda: None)
            movie.save(path, writer=PillowWriter(fps=FRAMES_PER_SECOND), dpi=80)
        else:
            self.show(last)
            self.figure.savefig(path, dpi=120)