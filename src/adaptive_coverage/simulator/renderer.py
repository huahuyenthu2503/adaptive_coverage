from adaptive_coverage.simulator.data_manager import ResultManager, LogManager
from adaptive_coverage.environment.environment import Environment
from adaptive_coverage.utils.utils import ray_intersects_aabb

import os

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle


class Renderer:
    """
    Fast obstacle-aware, sensing-limited visibility Voronoi renderer.

    Core idea:
    - Discretize free space into a regular grid.
    - A grid cell belongs to robot i iff:
        1) the cell is in free space,
        2) the cell is within sensing_range of robot i,
        3) the cell has line-of-sight (LOS) to robot i,
        4) among all robots satisfying 1-3, i is the nearest.
    - Voronoi boundaries are extracted directly from ownership changes on the grid.

    Benefits:
    - no wall-crossing boundaries,
    - sensing-limited regions,
    - non-LOS robot pairs still compete naturally in common visible regions,
    - stable and much easier to reason about than pairwise bisector clipping.
    """

    def __init__(
        self,
        env: Environment,
        agent_size: float,
        critical_ratio: float,
        sensing_range: float,
        screen_size: tuple,
        trajectories_filepath,
        result_manager: ResultManager,
        log_manager: LogManager,
        controller: str = "voronoi",
        agent_color: str = "red",
        agent_sensing_color: str = "blue",
        heading_color: str = "green",
        index_color: str = "black",
        occupied_color: str = "red",
        assigned_color: str = "blue",
        unassigned_color: str = "black",
        penalty_color: str = "green",
        res_dir: str = "",
        linewidth: int = 1,
        show_sensing_range: bool = False,
        show_connections: bool = False,
        show_trajectories: bool = False,
        show_goal: bool = True,
        save_video: bool = False,
    ):
        self.env = env
        self.agent_size = agent_size
        self.critical_ratio = critical_ratio
        self.sensing_range = sensing_range
        self.screen_size = screen_size
        self.controller = controller
        self.linewidth = linewidth
        self.show_sensing_range = show_sensing_range
        self.show_connections = show_connections
        self.show_trajectories = show_trajectories
        self.show_goal = show_goal

        self.trajectories_filepath = trajectories_filepath
        self.result_manager = result_manager
        self.log_manager = log_manager
        self.res_dir = res_dir

        self.agent_color = agent_color
        self.agent_sensing_color = agent_sensing_color
        self.heading_color = heading_color
        self.index_color = index_color
        self.occupied_color = occupied_color
        self.assigned_color = assigned_color
        self.unassigned_color = unassigned_color
        self.penalty_color = penalty_color

        self.current_timestep = 0
        self.num_timesteps = 0
        self.num_agents = 0
        self.video_writer = None
        self.save_video = save_video

        if self.save_video:
            if self.result_manager:
                self.video_writer = imageio.get_writer(self.result_manager.video_path, fps=30)
            else:
                self.video_writer = imageio.get_writer(os.path.join(self.res_dir, "playback.mp4"), fps=30)

        # ------------------------------
        # Performance / accuracy knobs.
        # ------------------------------
        # 0.20 is a good balance for env6-scale maps.
        # Reduce to 0.15 for more detail, increase to 0.25/0.30 for faster video.
        self.grid_step = 0.05
        self._smooth_iterations = 2
        self._polyline_cache = {}

        # Fast covered-area overlay.
        # owner_grid >= 0 means that grid cell is covered / assigned to one robot.
        self.show_covered_area = True
        self.covered_overlay_alpha = 1
        self.covered_overlay_rgb = (207, 232, 255)  # light blue
        self._covered_overlay_cache = {}
        self._owner_grid_cache = {}
        self._grid_overlay_cache_limit = 16

        self.EPS = 1e-9
        self._grid_ready = False
        self._voronoi_cache = {}

        # Static precomputed environment data.
        self._outer_path = None
        self._obstacles = None
        self._x_edges = None
        self._y_edges = None
        self._x_centers = None
        self._y_centers = None
        self._free_mask = None
        self._free_indices = None
        self._free_points = None
        self._full_index = None

    # ------------------------------------------------------------------
    # Data I/O
    # ------------------------------------------------------------------
    def load_data(self):
        if not os.path.exists(self.trajectories_filepath):
            print(f"Trajectory file not found: {self.trajectories_filepath}")
            return False

        self.trajectories_data = np.load(self.trajectories_filepath)
        self.num_agents, self.num_timesteps, _ = self.trajectories_data.shape
        return True

    def _output_dir(self):
        if self.result_manager is not None:
            return self.result_manager.res_dir
        return self.res_dir if self.res_dir else os.getcwd()

    def _log(self, msg):
        if self.log_manager is not None:
            self.log_manager.log(msg)
        else:
            print(msg)

    # ------------------------------------------------------------------
    # Basic drawing
    # ------------------------------------------------------------------
    def draw_environment(self, ax):
        ax.add_patch(
            Polygon(
                self.env.vertices,
                closed=True,
                edgecolor="black",
                facecolor="white",
                zorder=0,
            )
        )
        self._redraw_obstacles(ax)

    def _redraw_obstacles(self, ax):
        for x, y, w, h in getattr(self.env, "obstacles", []):
            ax.add_patch(
                Rectangle(
                    (x, y),
                    w,
                    h,
                    edgecolor="black",
                    # facecolor="#5f5f5f",
                    facecolor="black",
                    linewidth=1,
                    zorder=10,
                )
            )

    def draw_agent(self, ax, idx, pos, goal, penalty):
        """
        Draw robot and goal.

        penalty:
            0 -> normal robot
            1 -> old penalty color
            2 -> Case-1 generated safe-point marker:
                 color ONLY this robot and its generated safe point.
        """
        case1_color = "#ff00ff"  # hồng tím, dễ nhìn

        if penalty == 2:
            color = case1_color
        elif penalty == 1:
            color = self.penalty_color
        else:
            color = self.agent_color

        ax.add_patch(Circle(pos, self.agent_size, color=color, zorder=20))
        ax.text(
            pos[0] + self.agent_size,
            pos[1] - self.agent_size,
            str(idx),
            color=self.index_color,
            fontsize=8,
            zorder=21,
        )

        # Case-1 safe point phải hiện kể cả khi show_goal=False,
        # vì đây là điểm debug được tạo riêng.
        if penalty == 2:
            ax.add_patch(
                Circle(
                    goal,
                    self.agent_size * 0.95,
                    color=case1_color,
                    alpha=0.95,
                    zorder=22,
                )
            )
            ax.add_patch(
                Circle(
                    goal,
                    self.agent_size * 1.45,
                    fill=False,
                    edgecolor=case1_color,
                    linewidth=max(self.linewidth * 1.5, 1.2),
                    zorder=23,
                )
            )
        elif self.show_goal:
            ax.add_patch(Circle(goal, self.agent_size / 2, color="green", zorder=19))

    def draw_heading(self, ax, pos, yaw):
        b = pos + 2 * self.agent_size * np.array([np.cos(yaw), np.sin(yaw)])
        ax.plot(
            [pos[0], b[0]],
            [pos[1], b[1]],
            color=self.heading_color,
            linewidth=self.linewidth,
            zorder=21,
        )

    def draw_sensing(self, ax, pos):
        circ = Circle(
            pos,
            self.sensing_range,
            fill=False,
            edgecolor=self.agent_sensing_color,
            facecolor=self.agent_sensing_color,
            linewidth=self.linewidth,
            alpha=0.5,
            zorder=2,
        )
        circ.set_clip_path(PathPatch(MplPath(self.env.vertices), transform=ax.transData))
        ax.add_patch(circ)

    def draw_connections(self, ax):
        obstacles = getattr(self.env, "obstacles", [])
        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                pos_i = self.trajectories_data[i, self.current_timestep, :2]
                pos_j = self.trajectories_data[j, self.current_timestep, :2]
                rij = np.linalg.norm(pos_i - pos_j)
                if rij <= self.sensing_range and not ray_intersects_aabb(pos_i, pos_j, obstacles):
                    ax.plot(
                        [pos_i[0], pos_j[0]],
                        [pos_i[1], pos_j[1]],
                        color=self.agent_color,
                        linestyle="solid",
                        linewidth=1,
                        alpha=0.6,
                        zorder=4,
                    )

    def draw_trajectories(self, ax):
        for i in range(self.num_agents):
            traj = self.trajectories_data[i, : self.current_timestep + 1, :2]
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                color=self.agent_color,
                linewidth=0.8,
                alpha=0.7,
                zorder=3,
            )

    # ------------------------------------------------------------------
    # Grid preparation
    # ------------------------------------------------------------------
    def _prepare_grid(self):
        if self._grid_ready:
            return

        vertices = np.asarray(self.env.vertices, dtype=float)
        self._outer_path = MplPath(vertices)
        self._obstacles = np.asarray(getattr(self.env, "obstacles", []), dtype=float)
        if self._obstacles.size == 0:
            self._obstacles = self._obstacles.reshape(0, 4)

        min_x = float(np.min(vertices[:, 0]))
        max_x = float(np.max(vertices[:, 0]))
        min_y = float(np.min(vertices[:, 1]))
        max_y = float(np.max(vertices[:, 1]))

        step = float(self.grid_step)
        self._x_edges = np.arange(min_x, max_x + step, step)
        self._y_edges = np.arange(min_y, max_y + step, step)
        if self._x_edges[-1] < max_x - self.EPS:
            self._x_edges = np.append(self._x_edges, max_x)
        if self._y_edges[-1] < max_y - self.EPS:
            self._y_edges = np.append(self._y_edges, max_y)

        self._x_centers = 0.5 * (self._x_edges[:-1] + self._x_edges[1:])
        self._y_centers = 0.5 * (self._y_edges[:-1] + self._y_edges[1:])

        xx, yy = np.meshgrid(self._x_centers, self._y_centers)
        centers = np.column_stack([xx.ravel(), yy.ravel()])

        inside_outer = self._outer_path.contains_points(centers)
        free_mask = inside_outer.copy()

        if len(self._obstacles) > 0:
            px = centers[:, 0]
            py = centers[:, 1]
            for x, y, w, h in self._obstacles:
                block = (px >= x - self.EPS) & (px <= x + w + self.EPS) & (py >= y - self.EPS) & (py <= y + h + self.EPS)
                free_mask &= ~block

        self._free_mask = free_mask.reshape(len(self._y_centers), len(self._x_centers))
        self._free_indices = np.flatnonzero(free_mask)
        self._free_points = centers[self._free_indices]

        # full-index map: grid -> flattened free-point index, -1 for blocked / outside.
        self._full_index = np.full(self._free_mask.size, -1, dtype=int)
        self._full_index[self._free_indices] = np.arange(len(self._free_indices), dtype=int)
        self._full_index = self._full_index.reshape(self._free_mask.shape)

        self._grid_ready = True

    # ------------------------------------------------------------------
    # LOS / geometry kernels
    # ------------------------------------------------------------------
    def _segment_intersects_rect_batch(self, p0, p1_batch, rect):
        """
        Vectorized segment-vs-axis-aligned-rectangle test using slab clipping.
        Returns a boolean array of shape (len(p1_batch),).
        """
        x0, y0 = float(p0[0]), float(p0[1])
        x1 = p1_batch[:, 0]
        y1 = p1_batch[:, 1]
        dx = x1 - x0
        dy = y1 - y0

        xmin, ymin, w, h = rect
        xmax = xmin + w
        ymax = ymin + h

        # X axis interval
        tx_min = np.full_like(dx, -np.inf, dtype=float)
        tx_max = np.full_like(dx, np.inf, dtype=float)
        mask_x = np.abs(dx) > self.EPS
        tx1 = np.empty_like(dx, dtype=float)
        tx2 = np.empty_like(dx, dtype=float)
        tx1[mask_x] = (xmin - x0) / dx[mask_x]
        tx2[mask_x] = (xmax - x0) / dx[mask_x]
        tx_min[mask_x] = np.minimum(tx1[mask_x], tx2[mask_x])
        tx_max[mask_x] = np.maximum(tx1[mask_x], tx2[mask_x])

        outside_parallel_x = (~mask_x) & ((x0 < xmin - self.EPS) | (x0 > xmax + self.EPS))

        # Y axis interval
        ty_min = np.full_like(dy, -np.inf, dtype=float)
        ty_max = np.full_like(dy, np.inf, dtype=float)
        mask_y = np.abs(dy) > self.EPS
        ty1 = np.empty_like(dy, dtype=float)
        ty2 = np.empty_like(dy, dtype=float)
        ty1[mask_y] = (ymin - y0) / dy[mask_y]
        ty2[mask_y] = (ymax - y0) / dy[mask_y]
        ty_min[mask_y] = np.minimum(ty1[mask_y], ty2[mask_y])
        ty_max[mask_y] = np.maximum(ty1[mask_y], ty2[mask_y])

        outside_parallel_y = (~mask_y) & ((y0 < ymin - self.EPS) | (y0 > ymax + self.EPS))

        t_enter = np.maximum(tx_min, ty_min)
        t_exit = np.minimum(tx_max, ty_max)

        # Touching the rectangle is considered blocked for LOS.
        hit = (t_enter <= t_exit + self.EPS) & (t_exit >= 0.0 - self.EPS) & (t_enter <= 1.0 + self.EPS)
        hit &= ~outside_parallel_x
        hit &= ~outside_parallel_y
        return hit

    def _visible_mask_from_robot(self, robot_pos):
        """
        Returns a boolean mask over self._free_points:
        True where the free cell center is within sensing range and visible from robot_pos.
        """
        points = self._free_points
        if len(points) == 0:
            return np.zeros(0, dtype=bool)

        dx = points[:, 0] - robot_pos[0]
        dy = points[:, 1] - robot_pos[1]
        dist2 = dx * dx + dy * dy
        in_range = dist2 <= (self.sensing_range * self.sensing_range + self.EPS)
        if not np.any(in_range):
            return in_range

        visible = in_range.copy()
        candidate_idx = np.flatnonzero(in_range)
        candidate_pts = points[candidate_idx]

        for rect in self._obstacles:
            blocked_local = self._segment_intersects_rect_batch(robot_pos, candidate_pts, rect)
            if np.any(blocked_local):
                visible[candidate_idx[blocked_local]] = False
                # keep candidate_pts unchanged; visibility mask controls final state

        return visible

    # ------------------------------------------------------------------
    # Grid-based Voronoi core
    # ------------------------------------------------------------------
    @staticmethod
    def _should_draw_boundary(a, b):
        # -2: blocked / outside
        # -1: free but uncovered
        # >=0: robot id
        if a == b:
            return False
        if a == -2 or b == -2:
            # Walls / outer boundary already drawn explicitly.
            return False
        if a == -1 and b == -1:
            return False
        return True

    def _extract_boundary_segments(self, owner_grid):
        """
        Extract merged axis-aligned boundary segments from ownership changes.
        Segments are returned as list of 2x2 numpy arrays [[x0,y0],[x1,y1]].
        """
        segments = []
        ny, nx = owner_grid.shape
        xe = self._x_edges
        ye = self._y_edges

        # Vertical boundaries between columns c and c+1.
        for c in range(nx - 1):
            left = owner_grid[:, c]
            right = owner_grid[:, c + 1]
            draw = np.fromiter((self._should_draw_boundary(a, b) for a, b in zip(left, right)), dtype=bool, count=ny)
            r = 0
            while r < ny:
                if not draw[r]:
                    r += 1
                    continue
                r0 = r
                r += 1
                while r < ny and draw[r]:
                    r += 1
                x = xe[c + 1]
                y0 = ye[r0]
                y1 = ye[r]
                segments.append(np.array([[x, y0], [x, y1]], dtype=float))

        # Horizontal boundaries between rows r and r+1.
        for r in range(ny - 1):
            bottom = owner_grid[r, :]
            top = owner_grid[r + 1, :]
            draw = np.fromiter((self._should_draw_boundary(a, b) for a, b in zip(bottom, top)), dtype=bool, count=nx)
            c = 0
            while c < nx:
                if not draw[c]:
                    c += 1
                    continue
                c0 = c
                c += 1
                while c < nx and draw[c]:
                    c += 1
                y = ye[r + 1]
                x0 = xe[c0]
                x1 = xe[c]
                segments.append(np.array([[x0, y], [x1, y]], dtype=float))

        return segments


    def _point_key(self, p):
        q = max(self.grid_step * 0.25, 1e-6)
        return (int(round(float(p[0]) / q)), int(round(float(p[1]) / q)))

    def _segments_to_polylines(self, segments):
        if not segments:
            return []

        nodes = {}
        pts = {}
        edges = []

        def add_node(p):
            k = self._point_key(p)
            if k not in nodes:
                nodes[k] = []
                pts[k] = np.asarray(p, dtype=float)
            return k

        for seg in segments:
            p0 = np.asarray(seg[0], dtype=float)
            p1 = np.asarray(seg[1], dtype=float)
            if np.linalg.norm(p1 - p0) <= self.EPS:
                continue
            k0 = add_node(p0)
            k1 = add_node(p1)
            eid = len(edges)
            edges.append((k0, k1))
            nodes[k0].append(eid)
            nodes[k1].append(eid)

        if not edges:
            return []

        used = [False] * len(edges)
        polylines = []

        def other_end(eid, k):
            a, b = edges[eid]
            return b if a == k else a

        def walk(start_key, start_eid):
            poly = [pts[start_key].copy()]
            curr_key = start_key
            eid = start_eid
            prev_eid = None
            while eid is not None and not used[eid]:
                used[eid] = True
                nxt = other_end(eid, curr_key)
                poly.append(pts[nxt].copy())
                curr_key = nxt
                next_eid = None
                for cand in nodes[curr_key]:
                    if cand == eid or used[cand]:
                        continue
                    next_eid = cand
                    break
                prev_eid = eid
                eid = next_eid
            return np.asarray(poly, dtype=float)

        # First trace open chains from degree != 2 nodes.
        for k, adj in nodes.items():
            if len(adj) != 2:
                for eid in adj:
                    if not used[eid]:
                        poly = walk(k, eid)
                        if len(poly) >= 2:
                            polylines.append(poly)

        # Then trace remaining closed loops.
        for eid, (k0, k1) in enumerate(edges):
            if used[eid]:
                continue
            poly = walk(k0, eid)
            if len(poly) >= 2:
                # close loop explicitly if needed
                if np.linalg.norm(poly[0] - poly[-1]) > self.grid_step * 0.6:
                    poly = np.vstack([poly, poly[0]])
                polylines.append(poly)

        return polylines

    def _chaikin_smooth(self, polyline, iterations=2):
        if polyline is None or len(polyline) < 3 or iterations <= 0:
            return polyline

        closed = np.linalg.norm(polyline[0] - polyline[-1]) <= self.grid_step * 0.6
        pts = np.asarray(polyline, dtype=float)

        if closed:
            pts = pts[:-1]

        for _ in range(iterations):
            if len(pts) < 2:
                break
            new_pts = []
            n = len(pts)
            if closed:
                for i in range(n):
                    p = pts[i]
                    q = pts[(i + 1) % n]
                    new_pts.append(0.75 * p + 0.25 * q)
                    new_pts.append(0.25 * p + 0.75 * q)
            else:
                new_pts.append(pts[0])
                for i in range(n - 1):
                    p = pts[i]
                    q = pts[i + 1]
                    new_pts.append(0.75 * p + 0.25 * q)
                    new_pts.append(0.25 * p + 0.75 * q)
                new_pts.append(pts[-1])
            pts = np.asarray(new_pts, dtype=float)

        if closed:
            pts = np.vstack([pts, pts[0]])
        return pts

    def _trim_grid_overlay_caches(self):
        """
        Giới hạn cache overlay/owner_grid để xem video không bị ngốn RAM quá nhiều.
        Chỉ giữ một số timestep gần nhất.
        """
        limit = int(getattr(self, "_grid_overlay_cache_limit", 16))

        while len(self._covered_overlay_cache) > limit:
            oldest = next(iter(self._covered_overlay_cache))
            self._covered_overlay_cache.pop(oldest, None)

        while len(self._owner_grid_cache) > limit:
            oldest = next(iter(self._owner_grid_cache))
            self._owner_grid_cache.pop(oldest, None)

    def _make_covered_overlay_from_owner_grid(self, owner_grid):
        """
        Tạo ảnh RGBA uint8 cho vùng đã bao phủ.
        Dùng uint8 để nhẹ RAM và vẽ bằng imshow nhanh hơn pcolormesh.
        """
        h, w = owner_grid.shape
        overlay = np.zeros((h, w, 4), dtype=np.uint8)

        covered = owner_grid >= 0
        r, g, b = self.covered_overlay_rgb
        a = int(round(255 * float(self.covered_overlay_alpha)))

        overlay[..., 0] = r
        overlay[..., 1] = g
        overlay[..., 2] = b
        overlay[..., 3] = np.where(covered, a, 0).astype(np.uint8)

        return overlay

    def _get_covered_overlay(self, timestep):
        """
        Lấy overlay vùng đã bao phủ theo timestep.
        Nếu chưa có thì dùng owner_grid đã cache từ _compute_voronoi_segments().
        """
        if timestep in self._covered_overlay_cache:
            return self._covered_overlay_cache[timestep]

        if timestep not in self._owner_grid_cache:
            # Force recompute if segments were cached earlier without owner_grid.
            self._voronoi_cache.pop(timestep, None)
            self._compute_voronoi_segments(timestep)

        owner_grid = self._owner_grid_cache.get(timestep)
        if owner_grid is None:
            return None

        overlay = self._make_covered_overlay_from_owner_grid(owner_grid)
        self._covered_overlay_cache[timestep] = overlay
        self._trim_grid_overlay_caches()
        return overlay

    def _draw_covered_area_fast(self, ax, timestep):
        """
        Vẽ lớp phủ xanh dương nhạt cho vùng đã bao phủ.
        Nhanh nhất cho video: imshow + RGBA uint8 + cache.
        """
        if not self.show_covered_area:
            return

        overlay = self._get_covered_overlay(timestep)
        if overlay is None:
            return

        ax.imshow(
            overlay,
            extent=[
                self._x_edges[0],
                self._x_edges[-1],
                self._y_edges[0],
                self._y_edges[-1],
            ],
            origin="lower",
            interpolation="nearest",
            zorder=1,
        )


    def _compute_voronoi_segments(self, timestep):
        if timestep in self._voronoi_cache:
            return self._voronoi_cache[timestep]

        self._prepare_grid()
        points = np.asarray(self.trajectories_data[:, timestep, :2], dtype=float)
        num_free = len(self._free_points)

        if num_free == 0 or len(points) == 0:
            owner_grid = np.full(self._free_mask.shape, -2, dtype=int)
            self._owner_grid_cache[timestep] = owner_grid
            self._covered_overlay_cache.pop(timestep, None)
            self._trim_grid_overlay_caches()
            self._voronoi_cache[timestep] = []
            return []

        # Best-owner search over free cells.
        best_owner = np.full(num_free, -1, dtype=int)
        best_dist2 = np.full(num_free, np.inf, dtype=float)

        for i, robot_pos in enumerate(points):
            visible = self._visible_mask_from_robot(robot_pos)
            if not np.any(visible):
                continue
            pts = self._free_points[visible]
            dx = pts[:, 0] - robot_pos[0]
            dy = pts[:, 1] - robot_pos[1]
            d2 = dx * dx + dy * dy
            idx = np.flatnonzero(visible)
            better = d2 < (best_dist2[idx] - self.EPS)
            if np.any(better):
                chosen = idx[better]
                best_dist2[chosen] = d2[better]
                best_owner[chosen] = i

        # Full ownership grid.
        owner_grid = np.full(self._free_mask.shape, -2, dtype=int)  # blocked / outside
        free_slots = self._full_index >= 0
        owner_grid[free_slots] = best_owner[self._full_index[free_slots]]  # -1 stays uncovered

        self._owner_grid_cache[timestep] = owner_grid
        self._covered_overlay_cache.pop(timestep, None)
        self._trim_grid_overlay_caches()

        segments = self._extract_boundary_segments(owner_grid)
        self._voronoi_cache[timestep] = segments
        return segments

    # ------------------------------------------------------------------
    # Frame rendering
    # ------------------------------------------------------------------
    def draw_voronoi(self, ax):
        t = self.current_timestep
        segments = self._compute_voronoi_segments(t)

        # Lớp phủ vùng đã bao phủ: dùng lại owner_grid đã tính, vẽ dưới biên Voronoi.
        self._draw_covered_area_fast(ax, t)

        if t not in self._polyline_cache:
            self._polyline_cache[t] = self._segments_to_polylines(segments)
        polylines = self._polyline_cache[t]

        lw = max(float(self.linewidth) * 1.1, 1)
        for poly in polylines:
            smooth = self._chaikin_smooth(poly, iterations=self._smooth_iterations)
            ax.plot(
                smooth[:, 0],
                smooth[:, 1],
                color="black",
                linewidth=lw,
                antialiased=True,
                solid_capstyle='round',
                solid_joinstyle='round',
                zorder=5,
            )

        # Redraw obstacles on top to keep walls visually solid.
        self._redraw_obstacles(ax)

    def create_fig_and_ax(self):
        fig, ax = plt.subplots(
            figsize=(self.screen_size[0] / 200, self.screen_size[1] / 200),
            dpi=220,
        )
        ax.set_aspect("equal")
        ax.set_facecolor("white")

        vertices = np.asarray(self.env.vertices, dtype=float)
        min_x, max_x = float(np.min(vertices[:, 0])), float(np.max(vertices[:, 0]))
        min_y, max_y = float(np.min(vertices[:, 1])), float(np.max(vertices[:, 1]))

        offset = max(self.agent_size, 1.0)
        ax.set_xlim(min_x - offset, max_x + offset)
        ax.set_ylim(min_y - offset, max_y + offset)

        # ax.grid(True, linestyle="--", linewidth=max(self.linewidth * 0.6, 0.4), alpha=0.18)
        ax.grid(True, linestyle="--", linewidth=self.linewidth, alpha=0.35)
        ax.set_xticks(np.arange(0, max_x + 1, 1))
        ax.set_yticks(np.arange(0, max_y + 1, 1))
        ax.axis("on")
        return fig, ax

    def render_frame(
        self,
        show_sensing_range=False,
        show_connections=False,
        show_trajectories=False,
    ):
        fig, ax = self.create_fig_and_ax()

        self.draw_environment(ax)

        if self.controller == "voronoi":
            self.draw_voronoi(ax)

        for i in range(self.num_agents):
            pos = self.trajectories_data[i, self.current_timestep, :2]
            yaw = self.trajectories_data[i, self.current_timestep, 2]
            goal = self.trajectories_data[i, self.current_timestep, 3:5]
            penalty = self.trajectories_data[i, self.current_timestep, 8]

            self.draw_agent(ax, i, pos, goal, penalty)
            self.draw_heading(ax, pos, yaw)

            if show_sensing_range:
                self.draw_sensing(ax, pos)

        if show_connections:
            self.draw_connections(ax)

        if show_trajectories:
            self.draw_trajectories(ax)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.renderer.buffer_rgba())
        frame = buf[:, :, :3]
        plt.close(fig)
        return frame

    # ------------------------------------------------------------------
    # Snapshot / run
    # ------------------------------------------------------------------
    def save_snapshot(self, timestep, tag):
        self.current_timestep = timestep

        snapshots = {
            "pos": (False, False, False),
            "pos_sensing": (True, False, False),
            "pos_conn": (False, True, False),
            "pos_conn_sensing": (True, True, False),
            "pos_traj": (False, False, True),
        }

        save_dir = self._output_dir()
        os.makedirs(save_dir, exist_ok=True)

        for name, (sensing, conn, traj) in snapshots.items():
            frame = self.render_frame(
                show_sensing_range=sensing,
                show_connections=conn,
                show_trajectories=traj,
            )
            save_path = os.path.join(save_dir, f"{tag}_{name}.png")
            plt.imsave(save_path, frame)
            self._log(f"Saved {save_path}")

    def save_final_snapshots(self):
        """
        Compatibility method for scripts/rerender_only.py.

        Always saves final images to:
            - final_pos.png
            - final_pos_sensing.png
            - final_pos_conn.png
            - final_pos_conn_sensing.png
            - final_pos_traj.png
        """
        if self.trajectories_data is None:
            if not self.load_data():
                return

        self.current_timestep = self.num_timesteps - 1
        save_dir = self._output_dir()
        os.makedirs(save_dir, exist_ok=True)

        snapshots = {
            "final_pos": (False, False, False),
            "final_pos_sensing": (True, False, False),
            "final_pos_conn": (False, True, False),
            "final_pos_conn_sensing": (True, True, False),
            "final_pos_traj": (False, False, True),
        }

        for name, (sensing, conn, traj) in snapshots.items():
            frame = self.render_frame(
                show_sensing_range=sensing,
                show_connections=conn,
                show_trajectories=traj,
            )
            save_path = os.path.join(save_dir, f"{name}.png")
            plt.imsave(save_path, frame)
            self._log(f"Saved {save_path}")

    def run(self):
        if not self.load_data():
            return

        # Prepare static grid once.
        self._prepare_grid()

        # Always save final images, even when result_manager is None.
        # This fixes rerender_only.py cases where only playback.mp4 was written.
        self.save_final_snapshots()

        # If a ResultManager exists, also keep the old start/final snapshot set.
        if self.result_manager:
            self.save_snapshot(0, "start")
            self.save_snapshot(self.num_timesteps - 1, "final")

        if self.save_video:
            for t in range(self.num_timesteps):
                self.current_timestep = t
                frame = self.render_frame()
                self.video_writer.append_data(frame)

            self.video_writer.close()
            if self.result_manager:
                self._log(f"Save playback video to {self.result_manager.video_path}")
            else:
                self._log("Save playback video")
                
# from adaptive_coverage.simulator.data_manager import ResultManager, LogManager
# from adaptive_coverage.environment.environment import Environment
# from adaptive_coverage.utils.utils import ray_intersects_aabb

# import os

# import imageio
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import numpy as np
# from matplotlib.path import Path as MplPath
# from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle


# class Renderer:
#     """
#     Fast obstacle-aware, sensing-limited visibility Voronoi renderer.

#     Core idea:
#     - Discretize free space into a regular grid.
#     - A grid cell belongs to robot i iff:
#         1) the cell is in free space,
#         2) the cell is within sensing_range of robot i,
#         3) the cell has line-of-sight (LOS) to robot i,
#         4) among all robots satisfying 1-3, i is the nearest.
#     - Voronoi boundaries are extracted directly from ownership changes on the grid.

#     Benefits:
#     - no wall-crossing boundaries,
#     - sensing-limited regions,
#     - non-LOS robot pairs still compete naturally in common visible regions,
#     - stable and much easier to reason about than pairwise bisector clipping.
#     """

#     def __init__(
#         self,
#         env: Environment,
#         agent_size: float,
#         critical_ratio: float,
#         sensing_range: float,
#         screen_size: tuple,
#         trajectories_filepath,
#         result_manager: ResultManager,
#         log_manager: LogManager,
#         controller: str = "voronoi",
#         agent_color: str = "red",
#         agent_sensing_color: str = "blue",
#         heading_color: str = "green",
#         index_color: str = "black",
#         occupied_color: str = "red",
#         assigned_color: str = "blue",
#         unassigned_color: str = "black",
#         penalty_color: str = "green",
#         res_dir: str = "",
#         linewidth: int = 1,
#         show_sensing_range: bool = False,
#         show_connections: bool = False,
#         show_trajectories: bool = False,
#         show_goal: bool = True,
#         save_video: bool = False,
#     ):
#         self.env = env
#         self.agent_size = agent_size
#         self.critical_ratio = critical_ratio
#         self.sensing_range = sensing_range
#         self.screen_size = screen_size
#         self.controller = controller
#         self.linewidth = linewidth
#         self.show_sensing_range = show_sensing_range
#         self.show_connections = show_connections
#         self.show_trajectories = show_trajectories
#         self.show_goal = show_goal

#         self.trajectories_filepath = trajectories_filepath
#         self.result_manager = result_manager
#         self.log_manager = log_manager
#         self.res_dir = res_dir

#         self.agent_color = agent_color
#         self.agent_sensing_color = agent_sensing_color
#         self.heading_color = heading_color
#         self.index_color = index_color
#         self.occupied_color = occupied_color
#         self.assigned_color = assigned_color
#         self.unassigned_color = unassigned_color
#         self.penalty_color = penalty_color

#         self.current_timestep = 0
#         self.num_timesteps = 0
#         self.num_agents = 0
#         self.video_writer = None
#         self.save_video = save_video

#         if self.save_video:
#             if self.result_manager:
#                 self.video_writer = imageio.get_writer(self.result_manager.video_path, fps=30)
#             else:
#                 self.video_writer = imageio.get_writer(os.path.join(self.res_dir, "playback.mp4"), fps=30)

#         # ------------------------------
#         # Performance / accuracy knobs.
#         # ------------------------------
#         # 0.20 is a good balance for env6-scale maps.
#         # Reduce to 0.15 for more detail, increase to 0.25/0.30 for faster video.
#         self.grid_step = 0.05
#         self._smooth_iterations = 2
#         self._polyline_cache = {}

#         # Fast covered-area overlay.
#         # owner_grid >= 0 means that grid cell is covered / assigned to one robot.
#         self.show_covered_area = True
#         self.covered_overlay_alpha = 1
#         self.covered_overlay_rgb = (207, 232, 255)  # light blue
#         self._covered_overlay_cache = {}
#         self._owner_grid_cache = {}
#         self._grid_overlay_cache_limit = 16

#         self.EPS = 1e-9
#         self._grid_ready = False
#         self._voronoi_cache = {}

#         # Static precomputed environment data.
#         self._outer_path = None
#         self._obstacles = None
#         self._x_edges = None
#         self._y_edges = None
#         self._x_centers = None
#         self._y_centers = None
#         self._free_mask = None
#         self._free_indices = None
#         self._free_points = None
#         self._full_index = None

#     # ------------------------------------------------------------------
#     # Data I/O
#     # ------------------------------------------------------------------
#     def load_data(self):
#         if not os.path.exists(self.trajectories_filepath):
#             print(f"Trajectory file not found: {self.trajectories_filepath}")
#             return False

#         self.trajectories_data = np.load(self.trajectories_filepath)
#         self.num_agents, self.num_timesteps, _ = self.trajectories_data.shape
#         return True

#     def _output_dir(self):
#         if self.result_manager is not None:
#             return self.result_manager.res_dir
#         return self.res_dir if self.res_dir else os.getcwd()

#     def _log(self, msg):
#         if self.log_manager is not None:
#             self.log_manager.log(msg)
#         else:
#             print(msg)

#     # ------------------------------------------------------------------
#     # Basic drawing
#     # ------------------------------------------------------------------
#     def draw_environment(self, ax):
#         ax.add_patch(
#             Polygon(
#                 self.env.vertices,
#                 closed=True,
#                 edgecolor="black",
#                 facecolor="white",
#                 zorder=0,
#             )
#         )
#         self._redraw_obstacles(ax)

#     def _redraw_obstacles(self, ax):
#         for x, y, w, h in getattr(self.env, "obstacles", []):
#             ax.add_patch(
#                 Rectangle(
#                     (x, y),
#                     w,
#                     h,
#                     edgecolor="black",
#                     # facecolor="#5f5f5f",
#                     facecolor="black",
#                     linewidth=1,
#                     zorder=10,
#                 )
#             )

#     def draw_agent(self, ax, idx, pos, goal, penalty):
#         """
#         Draw robot and goal.

#         penalty:
#             0 -> normal robot
#             1 -> old penalty color
#             2 -> Case-1 generated safe-point marker:
#                  color ONLY this robot and its generated safe point.
#         """
#         case1_color = "#ff00ff"  # hồng tím, dễ nhìn

#         if penalty == 2:
#             color = case1_color
#         elif penalty == 1:
#             color = self.penalty_color
#         else:
#             color = self.agent_color

#         ax.add_patch(Circle(pos, self.agent_size, color=color, zorder=20))
#         ax.text(
#             pos[0] + self.agent_size,
#             pos[1] - self.agent_size,
#             str(idx),
#             color=self.index_color,
#             fontsize=8,
#             zorder=21,
#         )

#         # Case-1 safe point phải hiện kể cả khi show_goal=False,
#         # vì đây là điểm debug được tạo riêng.
#         if penalty == 2:
#             ax.add_patch(
#                 Circle(
#                     goal,
#                     self.agent_size * 0.95,
#                     color=case1_color,
#                     alpha=0.95,
#                     zorder=22,
#                 )
#             )
#             ax.add_patch(
#                 Circle(
#                     goal,
#                     self.agent_size * 1.45,
#                     fill=False,
#                     edgecolor=case1_color,
#                     linewidth=max(self.linewidth * 1.5, 1.2),
#                     zorder=23,
#                 )
#             )
#         elif self.show_goal:
#             ax.add_patch(Circle(goal, self.agent_size / 2, color="green", zorder=19))

#     def draw_heading(self, ax, pos, yaw):
#         b = pos + 2 * self.agent_size * np.array([np.cos(yaw), np.sin(yaw)])
#         ax.plot(
#             [pos[0], b[0]],
#             [pos[1], b[1]],
#             color=self.heading_color,
#             linewidth=self.linewidth,
#             zorder=21,
#         )

#     def draw_sensing(self, ax, pos):
#         circ = Circle(
#             pos,
#             self.sensing_range,
#             fill=False,
#             edgecolor=self.agent_sensing_color,
#             facecolor=self.agent_sensing_color,
#             linewidth=self.linewidth,
#             alpha=0.5,
#             zorder=2,
#         )
#         circ.set_clip_path(PathPatch(MplPath(self.env.vertices), transform=ax.transData))
#         ax.add_patch(circ)

#     def draw_connections(self, ax):
#         obstacles = getattr(self.env, "obstacles", [])
#         for i in range(self.num_agents):
#             for j in range(i + 1, self.num_agents):
#                 pos_i = self.trajectories_data[i, self.current_timestep, :2]
#                 pos_j = self.trajectories_data[j, self.current_timestep, :2]
#                 rij = np.linalg.norm(pos_i - pos_j)
#                 if rij <= self.sensing_range and not ray_intersects_aabb(pos_i, pos_j, obstacles):
#                     ax.plot(
#                         [pos_i[0], pos_j[0]],
#                         [pos_i[1], pos_j[1]],
#                         color=self.agent_color,
#                         linestyle="solid",
#                         linewidth=1,
#                         alpha=0.6,
#                         zorder=4,
#                     )

#     def draw_trajectories(self, ax):
#         for i in range(self.num_agents):
#             traj = self.trajectories_data[i, : self.current_timestep + 1, :2]
#             ax.plot(
#                 traj[:, 0],
#                 traj[:, 1],
#                 color=self.agent_color,
#                 linewidth=0.8,
#                 alpha=0.7,
#                 zorder=3,
#             )

#     # ------------------------------------------------------------------
#     # Grid preparation
#     # ------------------------------------------------------------------
#     def _prepare_grid(self):
#         if self._grid_ready:
#             return

#         vertices = np.asarray(self.env.vertices, dtype=float)
#         self._outer_path = MplPath(vertices)
#         self._obstacles = np.asarray(getattr(self.env, "obstacles", []), dtype=float)
#         if self._obstacles.size == 0:
#             self._obstacles = self._obstacles.reshape(0, 4)

#         min_x = float(np.min(vertices[:, 0]))
#         max_x = float(np.max(vertices[:, 0]))
#         min_y = float(np.min(vertices[:, 1]))
#         max_y = float(np.max(vertices[:, 1]))

#         step = float(self.grid_step)
#         self._x_edges = np.arange(min_x, max_x + step, step)
#         self._y_edges = np.arange(min_y, max_y + step, step)
#         if self._x_edges[-1] < max_x - self.EPS:
#             self._x_edges = np.append(self._x_edges, max_x)
#         if self._y_edges[-1] < max_y - self.EPS:
#             self._y_edges = np.append(self._y_edges, max_y)

#         self._x_centers = 0.5 * (self._x_edges[:-1] + self._x_edges[1:])
#         self._y_centers = 0.5 * (self._y_edges[:-1] + self._y_edges[1:])

#         xx, yy = np.meshgrid(self._x_centers, self._y_centers)
#         centers = np.column_stack([xx.ravel(), yy.ravel()])

#         inside_outer = self._outer_path.contains_points(centers)
#         free_mask = inside_outer.copy()

#         if len(self._obstacles) > 0:
#             px = centers[:, 0]
#             py = centers[:, 1]
#             for x, y, w, h in self._obstacles:
#                 block = (px >= x - self.EPS) & (px <= x + w + self.EPS) & (py >= y - self.EPS) & (py <= y + h + self.EPS)
#                 free_mask &= ~block

#         self._free_mask = free_mask.reshape(len(self._y_centers), len(self._x_centers))
#         self._free_indices = np.flatnonzero(free_mask)
#         self._free_points = centers[self._free_indices]

#         # full-index map: grid -> flattened free-point index, -1 for blocked / outside.
#         self._full_index = np.full(self._free_mask.size, -1, dtype=int)
#         self._full_index[self._free_indices] = np.arange(len(self._free_indices), dtype=int)
#         self._full_index = self._full_index.reshape(self._free_mask.shape)

#         self._grid_ready = True

#     # ------------------------------------------------------------------
#     # LOS / geometry kernels
#     # ------------------------------------------------------------------
#     def _segment_intersects_rect_batch(self, p0, p1_batch, rect):
#         """
#         Vectorized segment-vs-axis-aligned-rectangle test using slab clipping.
#         Returns a boolean array of shape (len(p1_batch),).
#         """
#         x0, y0 = float(p0[0]), float(p0[1])
#         x1 = p1_batch[:, 0]
#         y1 = p1_batch[:, 1]
#         dx = x1 - x0
#         dy = y1 - y0

#         xmin, ymin, w, h = rect
#         xmax = xmin + w
#         ymax = ymin + h

#         # X axis interval
#         tx_min = np.full_like(dx, -np.inf, dtype=float)
#         tx_max = np.full_like(dx, np.inf, dtype=float)
#         mask_x = np.abs(dx) > self.EPS
#         tx1 = np.empty_like(dx, dtype=float)
#         tx2 = np.empty_like(dx, dtype=float)
#         tx1[mask_x] = (xmin - x0) / dx[mask_x]
#         tx2[mask_x] = (xmax - x0) / dx[mask_x]
#         tx_min[mask_x] = np.minimum(tx1[mask_x], tx2[mask_x])
#         tx_max[mask_x] = np.maximum(tx1[mask_x], tx2[mask_x])

#         outside_parallel_x = (~mask_x) & ((x0 < xmin - self.EPS) | (x0 > xmax + self.EPS))

#         # Y axis interval
#         ty_min = np.full_like(dy, -np.inf, dtype=float)
#         ty_max = np.full_like(dy, np.inf, dtype=float)
#         mask_y = np.abs(dy) > self.EPS
#         ty1 = np.empty_like(dy, dtype=float)
#         ty2 = np.empty_like(dy, dtype=float)
#         ty1[mask_y] = (ymin - y0) / dy[mask_y]
#         ty2[mask_y] = (ymax - y0) / dy[mask_y]
#         ty_min[mask_y] = np.minimum(ty1[mask_y], ty2[mask_y])
#         ty_max[mask_y] = np.maximum(ty1[mask_y], ty2[mask_y])

#         outside_parallel_y = (~mask_y) & ((y0 < ymin - self.EPS) | (y0 > ymax + self.EPS))

#         t_enter = np.maximum(tx_min, ty_min)
#         t_exit = np.minimum(tx_max, ty_max)

#         # Touching the rectangle is considered blocked for LOS.
#         hit = (t_enter <= t_exit + self.EPS) & (t_exit >= 0.0 - self.EPS) & (t_enter <= 1.0 + self.EPS)
#         hit &= ~outside_parallel_x
#         hit &= ~outside_parallel_y
#         return hit

#     def _visible_mask_from_robot(self, robot_pos):
#         """
#         Returns a boolean mask over self._free_points:
#         True where the free cell center is within sensing range and visible from robot_pos.
#         """
#         points = self._free_points
#         if len(points) == 0:
#             return np.zeros(0, dtype=bool)

#         dx = points[:, 0] - robot_pos[0]
#         dy = points[:, 1] - robot_pos[1]
#         dist2 = dx * dx + dy * dy
#         in_range = dist2 <= (self.sensing_range * self.sensing_range + self.EPS)
#         if not np.any(in_range):
#             return in_range

#         visible = in_range.copy()
#         candidate_idx = np.flatnonzero(in_range)
#         candidate_pts = points[candidate_idx]

#         for rect in self._obstacles:
#             blocked_local = self._segment_intersects_rect_batch(robot_pos, candidate_pts, rect)
#             if np.any(blocked_local):
#                 visible[candidate_idx[blocked_local]] = False
#                 # keep candidate_pts unchanged; visibility mask controls final state

#         return visible

#     # ------------------------------------------------------------------
#     # Grid-based Voronoi core
#     # ------------------------------------------------------------------
#     @staticmethod
#     def _should_draw_boundary(a, b):
#         # -2: blocked / outside
#         # -1: free but uncovered
#         # >=0: robot id
#         if a == b:
#             return False
#         if a == -2 or b == -2:
#             # Walls / outer boundary already drawn explicitly.
#             return False
#         if a == -1 and b == -1:
#             return False
#         return True

#     def _extract_boundary_segments(self, owner_grid):
#         """
#         Extract merged axis-aligned boundary segments from ownership changes.
#         Segments are returned as list of 2x2 numpy arrays [[x0,y0],[x1,y1]].
#         """
#         segments = []
#         ny, nx = owner_grid.shape
#         xe = self._x_edges
#         ye = self._y_edges

#         # Vertical boundaries between columns c and c+1.
#         for c in range(nx - 1):
#             left = owner_grid[:, c]
#             right = owner_grid[:, c + 1]
#             draw = np.fromiter((self._should_draw_boundary(a, b) for a, b in zip(left, right)), dtype=bool, count=ny)
#             r = 0
#             while r < ny:
#                 if not draw[r]:
#                     r += 1
#                     continue
#                 r0 = r
#                 r += 1
#                 while r < ny and draw[r]:
#                     r += 1
#                 x = xe[c + 1]
#                 y0 = ye[r0]
#                 y1 = ye[r]
#                 segments.append(np.array([[x, y0], [x, y1]], dtype=float))

#         # Horizontal boundaries between rows r and r+1.
#         for r in range(ny - 1):
#             bottom = owner_grid[r, :]
#             top = owner_grid[r + 1, :]
#             draw = np.fromiter((self._should_draw_boundary(a, b) for a, b in zip(bottom, top)), dtype=bool, count=nx)
#             c = 0
#             while c < nx:
#                 if not draw[c]:
#                     c += 1
#                     continue
#                 c0 = c
#                 c += 1
#                 while c < nx and draw[c]:
#                     c += 1
#                 y = ye[r + 1]
#                 x0 = xe[c0]
#                 x1 = xe[c]
#                 segments.append(np.array([[x0, y], [x1, y]], dtype=float))

#         return segments


#     def _point_key(self, p):
#         q = max(self.grid_step * 0.25, 1e-6)
#         return (int(round(float(p[0]) / q)), int(round(float(p[1]) / q)))

#     def _segments_to_polylines(self, segments):
#         if not segments:
#             return []

#         nodes = {}
#         pts = {}
#         edges = []

#         def add_node(p):
#             k = self._point_key(p)
#             if k not in nodes:
#                 nodes[k] = []
#                 pts[k] = np.asarray(p, dtype=float)
#             return k

#         for seg in segments:
#             p0 = np.asarray(seg[0], dtype=float)
#             p1 = np.asarray(seg[1], dtype=float)
#             if np.linalg.norm(p1 - p0) <= self.EPS:
#                 continue
#             k0 = add_node(p0)
#             k1 = add_node(p1)
#             eid = len(edges)
#             edges.append((k0, k1))
#             nodes[k0].append(eid)
#             nodes[k1].append(eid)

#         if not edges:
#             return []

#         used = [False] * len(edges)
#         polylines = []

#         def other_end(eid, k):
#             a, b = edges[eid]
#             return b if a == k else a

#         def walk(start_key, start_eid):
#             poly = [pts[start_key].copy()]
#             curr_key = start_key
#             eid = start_eid
#             prev_eid = None
#             while eid is not None and not used[eid]:
#                 used[eid] = True
#                 nxt = other_end(eid, curr_key)
#                 poly.append(pts[nxt].copy())
#                 curr_key = nxt
#                 next_eid = None
#                 for cand in nodes[curr_key]:
#                     if cand == eid or used[cand]:
#                         continue
#                     next_eid = cand
#                     break
#                 prev_eid = eid
#                 eid = next_eid
#             return np.asarray(poly, dtype=float)

#         # First trace open chains from degree != 2 nodes.
#         for k, adj in nodes.items():
#             if len(adj) != 2:
#                 for eid in adj:
#                     if not used[eid]:
#                         poly = walk(k, eid)
#                         if len(poly) >= 2:
#                             polylines.append(poly)

#         # Then trace remaining closed loops.
#         for eid, (k0, k1) in enumerate(edges):
#             if used[eid]:
#                 continue
#             poly = walk(k0, eid)
#             if len(poly) >= 2:
#                 # close loop explicitly if needed
#                 if np.linalg.norm(poly[0] - poly[-1]) > self.grid_step * 0.6:
#                     poly = np.vstack([poly, poly[0]])
#                 polylines.append(poly)

#         return polylines

#     def _chaikin_smooth(self, polyline, iterations=2):
#         if polyline is None or len(polyline) < 3 or iterations <= 0:
#             return polyline

#         closed = np.linalg.norm(polyline[0] - polyline[-1]) <= self.grid_step * 0.6
#         pts = np.asarray(polyline, dtype=float)

#         if closed:
#             pts = pts[:-1]

#         for _ in range(iterations):
#             if len(pts) < 2:
#                 break
#             new_pts = []
#             n = len(pts)
#             if closed:
#                 for i in range(n):
#                     p = pts[i]
#                     q = pts[(i + 1) % n]
#                     new_pts.append(0.75 * p + 0.25 * q)
#                     new_pts.append(0.25 * p + 0.75 * q)
#             else:
#                 new_pts.append(pts[0])
#                 for i in range(n - 1):
#                     p = pts[i]
#                     q = pts[i + 1]
#                     new_pts.append(0.75 * p + 0.25 * q)
#                     new_pts.append(0.25 * p + 0.75 * q)
#                 new_pts.append(pts[-1])
#             pts = np.asarray(new_pts, dtype=float)

#         if closed:
#             pts = np.vstack([pts, pts[0]])
#         return pts

#     def _trim_grid_overlay_caches(self):
#         """
#         Giới hạn cache overlay/owner_grid để xem video không bị ngốn RAM quá nhiều.
#         Chỉ giữ một số timestep gần nhất.
#         """
#         limit = int(getattr(self, "_grid_overlay_cache_limit", 16))

#         while len(self._covered_overlay_cache) > limit:
#             oldest = next(iter(self._covered_overlay_cache))
#             self._covered_overlay_cache.pop(oldest, None)

#         while len(self._owner_grid_cache) > limit:
#             oldest = next(iter(self._owner_grid_cache))
#             self._owner_grid_cache.pop(oldest, None)

#     def _make_covered_overlay_from_owner_grid(self, owner_grid):
#         """
#         Tạo ảnh RGBA uint8 cho vùng đã bao phủ.
#         Dùng uint8 để nhẹ RAM và vẽ bằng imshow nhanh hơn pcolormesh.
#         """
#         h, w = owner_grid.shape
#         overlay = np.zeros((h, w, 4), dtype=np.uint8)

#         covered = owner_grid >= 0
#         r, g, b = self.covered_overlay_rgb
#         a = int(round(255 * float(self.covered_overlay_alpha)))

#         overlay[..., 0] = r
#         overlay[..., 1] = g
#         overlay[..., 2] = b
#         overlay[..., 3] = np.where(covered, a, 0).astype(np.uint8)

#         return overlay

#     def _get_covered_overlay(self, timestep):
#         """
#         Lấy overlay vùng đã bao phủ theo timestep.
#         Nếu chưa có thì dùng owner_grid đã cache từ _compute_voronoi_segments().
#         """
#         if timestep in self._covered_overlay_cache:
#             return self._covered_overlay_cache[timestep]

#         if timestep not in self._owner_grid_cache:
#             # Force recompute if segments were cached earlier without owner_grid.
#             self._voronoi_cache.pop(timestep, None)
#             self._compute_voronoi_segments(timestep)

#         owner_grid = self._owner_grid_cache.get(timestep)
#         if owner_grid is None:
#             return None

#         overlay = self._make_covered_overlay_from_owner_grid(owner_grid)
#         self._covered_overlay_cache[timestep] = overlay
#         self._trim_grid_overlay_caches()
#         return overlay

#     def _draw_covered_area_fast(self, ax, timestep):
#         """
#         Vẽ lớp phủ xanh dương nhạt cho vùng đã bao phủ.
#         Nhanh nhất cho video: imshow + RGBA uint8 + cache.
#         """
#         if not self.show_covered_area:
#             return

#         overlay = self._get_covered_overlay(timestep)
#         if overlay is None:
#             return

#         ax.imshow(
#             overlay,
#             extent=[
#                 self._x_edges[0],
#                 self._x_edges[-1],
#                 self._y_edges[0],
#                 self._y_edges[-1],
#             ],
#             origin="lower",
#             interpolation="nearest",
#             zorder=1,
#         )


#     def _compute_voronoi_segments(self, timestep):
#         if timestep in self._voronoi_cache:
#             return self._voronoi_cache[timestep]

#         self._prepare_grid()
#         points = np.asarray(self.trajectories_data[:, timestep, :2], dtype=float)
#         num_free = len(self._free_points)

#         if num_free == 0 or len(points) == 0:
#             owner_grid = np.full(self._free_mask.shape, -2, dtype=int)
#             self._owner_grid_cache[timestep] = owner_grid
#             self._covered_overlay_cache.pop(timestep, None)
#             self._trim_grid_overlay_caches()
#             self._voronoi_cache[timestep] = []
#             return []

#         # Best-owner search over free cells.
#         best_owner = np.full(num_free, -1, dtype=int)
#         best_dist2 = np.full(num_free, np.inf, dtype=float)

#         for i, robot_pos in enumerate(points):
#             visible = self._visible_mask_from_robot(robot_pos)
#             if not np.any(visible):
#                 continue
#             pts = self._free_points[visible]
#             dx = pts[:, 0] - robot_pos[0]
#             dy = pts[:, 1] - robot_pos[1]
#             d2 = dx * dx + dy * dy
#             idx = np.flatnonzero(visible)
#             better = d2 < (best_dist2[idx] - self.EPS)
#             if np.any(better):
#                 chosen = idx[better]
#                 best_dist2[chosen] = d2[better]
#                 best_owner[chosen] = i

#         # Full ownership grid.
#         owner_grid = np.full(self._free_mask.shape, -2, dtype=int)  # blocked / outside
#         free_slots = self._full_index >= 0
#         owner_grid[free_slots] = best_owner[self._full_index[free_slots]]  # -1 stays uncovered

#         self._owner_grid_cache[timestep] = owner_grid
#         self._covered_overlay_cache.pop(timestep, None)
#         self._trim_grid_overlay_caches()

#         segments = self._extract_boundary_segments(owner_grid)
#         self._voronoi_cache[timestep] = segments
#         return segments

#     # ------------------------------------------------------------------
#     # Frame rendering
#     # ------------------------------------------------------------------
#     def draw_voronoi(self, ax):
#         t = self.current_timestep
#         segments = self._compute_voronoi_segments(t)

#         # Lớp phủ vùng đã bao phủ: dùng lại owner_grid đã tính, vẽ dưới biên Voronoi.
#         self._draw_covered_area_fast(ax, t)

#         if t not in self._polyline_cache:
#             self._polyline_cache[t] = self._segments_to_polylines(segments)
#         polylines = self._polyline_cache[t]

#         lw = max(float(self.linewidth) * 1.1, 1)
#         for poly in polylines:
#             smooth = self._chaikin_smooth(poly, iterations=self._smooth_iterations)
#             ax.plot(
#                 smooth[:, 0],
#                 smooth[:, 1],
#                 color="black",
#                 linewidth=lw,
#                 antialiased=True,
#                 solid_capstyle='round',
#                 solid_joinstyle='round',
#                 zorder=5,
#             )

#         # Redraw obstacles on top to keep walls visually solid.
#         self._redraw_obstacles(ax)

#     def create_fig_and_ax(self):
#         fig, ax = plt.subplots(
#             figsize=(self.screen_size[0] / 200, self.screen_size[1] / 200),
#             dpi=220,
#         )
#         ax.set_aspect("equal")
#         ax.set_facecolor("white")

#         vertices = np.asarray(self.env.vertices, dtype=float)
#         min_x, max_x = float(np.min(vertices[:, 0])), float(np.max(vertices[:, 0]))
#         min_y, max_y = float(np.min(vertices[:, 1])), float(np.max(vertices[:, 1]))

#         offset = max(self.agent_size, 1.0)
#         ax.set_xlim(min_x - offset, max_x + offset)
#         ax.set_ylim(min_y - offset, max_y + offset)

#         # ax.grid(True, linestyle="--", linewidth=max(self.linewidth * 0.6, 0.4), alpha=0.18)
#         ax.grid(True, linestyle="--", linewidth=self.linewidth, alpha=0.35)
#         ax.set_xticks(np.arange(0, max_x + 1, 1))
#         ax.set_yticks(np.arange(0, max_y + 1, 1))
#         ax.axis("on")
#         return fig, ax

#     def render_frame(
#         self,
#         show_sensing_range=False,
#         show_connections=False,
#         show_trajectories=False,
#     ):
#         fig, ax = self.create_fig_and_ax()

#         self.draw_environment(ax)

#         if self.controller == "voronoi":
#             self.draw_voronoi(ax)

#         for i in range(self.num_agents):
#             pos = self.trajectories_data[i, self.current_timestep, :2]
#             yaw = self.trajectories_data[i, self.current_timestep, 2]
#             goal = self.trajectories_data[i, self.current_timestep, 3:5]
#             penalty = self.trajectories_data[i, self.current_timestep, 8]

#             self.draw_agent(ax, i, pos, goal, penalty)
#             self.draw_heading(ax, pos, yaw)

#             if show_sensing_range:
#                 self.draw_sensing(ax, pos)

#         if show_connections:
#             self.draw_connections(ax)

#         if show_trajectories:
#             self.draw_trajectories(ax)

#         fig.canvas.draw()
#         buf = np.asarray(fig.canvas.renderer.buffer_rgba())
#         frame = buf[:, :, :3]
#         plt.close(fig)
#         return frame

#     # ------------------------------------------------------------------
#     # Snapshot / run
#     # ------------------------------------------------------------------
#     def save_snapshot(self, timestep, tag):
#         self.current_timestep = timestep

#         snapshots = {
#             "pos": (False, False, False),
#             "pos_sensing": (True, False, False),
#             "pos_conn": (False, True, False),
#             "pos_conn_sensing": (True, True, False),
#             "pos_traj": (False, False, True),
#         }

#         save_dir = self._output_dir()
#         os.makedirs(save_dir, exist_ok=True)

#         for name, (sensing, conn, traj) in snapshots.items():
#             frame = self.render_frame(
#                 show_sensing_range=sensing,
#                 show_connections=conn,
#                 show_trajectories=traj,
#             )
#             save_path = os.path.join(save_dir, f"{tag}_{name}.png")
#             plt.imsave(save_path, frame)
#             self._log(f"Saved {save_path}")

#     def save_final_snapshots(self):
#         """
#         Compatibility method for scripts/rerender_only.py.

#         Always saves final images to:
#             - final_pos.png
#             - final_pos_sensing.png
#             - final_pos_conn.png
#             - final_pos_conn_sensing.png
#             - final_pos_traj.png
#         """
#         if self.trajectories_data is None:
#             if not self.load_data():
#                 return

#         self.current_timestep = self.num_timesteps - 1
#         save_dir = self._output_dir()
#         os.makedirs(save_dir, exist_ok=True)

#         snapshots = {
#             "final_pos": (False, False, False),
#             "final_pos_sensing": (True, False, False),
#             "final_pos_conn": (False, True, False),
#             "final_pos_conn_sensing": (True, True, False),
#             "final_pos_traj": (False, False, True),
#         }

#         for name, (sensing, conn, traj) in snapshots.items():
#             frame = self.render_frame(
#                 show_sensing_range=sensing,
#                 show_connections=conn,
#                 show_trajectories=traj,
#             )
#             save_path = os.path.join(save_dir, f"{name}.png")
#             plt.imsave(save_path, frame)
#             self._log(f"Saved {save_path}")

#     def run(self):
#         if not self.load_data():
#             return

#         # Prepare static grid once.
#         self._prepare_grid()

#         # Always save final images, even when result_manager is None.
#         # This fixes rerender_only.py cases where only playback.mp4 was written.
#         self.save_final_snapshots()

#         # If a ResultManager exists, also keep the old start/final snapshot set.
#         if self.result_manager:
#             self.save_snapshot(0, "start")
#             self.save_snapshot(self.num_timesteps - 1, "final")

#         if self.save_video:
#             for t in range(self.num_timesteps):
#                 self.current_timestep = t
#                 frame = self.render_frame()
#                 self.video_writer.append_data(frame)

#             self.video_writer.close()
#             if self.result_manager:
#                 self._log(f"Save playback video to {self.result_manager.video_path}")
#             else:
#                 self._log("Save playback video")