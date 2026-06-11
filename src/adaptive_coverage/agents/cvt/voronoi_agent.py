import heapq
import numpy as np
from shapely import points as shapely_points, covers as shapely_covers
from shapely.geometry import Polygon, Point
from adaptive_coverage.agents.agent import Agent
from adaptive_coverage.agents.cvt.lloyd import lloyd, compute_voronoi_diagrams
from adaptive_coverage.utils.utils import ray_intersects_aabb, compute_coverage_percentage


class VoronoiAgent(Agent):
    def __init__(self, *args, critical_ratio=0.75, **kwargs):
        super().__init__(*args, **kwargs)
        self.critical_range = self.sensing_range * critical_ratio
        self.eps = self.sensing_range - self.critical_range
        self.tolerance = self.tolerance 
        # Keep tolerance from Swarm/config (Agent base).
        # Do not enlarge it; relay must reach the assigned relay_point clearly.
        self.non_redundant_agents = []

        # ========== RELAY ROBOT HANDLING ==========
        # Relay is a temporary task: a redundant robot moves to relay_point,
        # waits there, and creates a 2-hop LOS connection for one failed pair.
        self.is_relay_robot = False
        self.relay_point = None
        self.relay_pair = None
        self.relay_ready = False
        self.relay_life = 0
        self.RELAY_MAX_LIFE = 80
        # Keep the relay visible and active for a short ready phase, but do not
        # hold it too long because that hurts coverage.
        self.RELAY_MIN_READY_LIFE = 10

        # Relay request policy:
        # - confirm the same failed link for a few steps before assigning relay;
        # - allow multiple independent relay tasks at the same time.
        # Same-pair duplication is still blocked, and overlapping endpoint pairs
        # are blocked to avoid overwriting endpoint_wait_pair.
        self.relay_failure_pair = None
        self.relay_failure_count = 0
        self.RELAY_FAILURE_CONFIRM_STEPS = 2
        self.RELAY_SINGLE_ACTIVE_ONLY = False
        self.RELAY_MAX_ACTIVE_RELAYS = 10  # Set to 3 for max 3 relays; None means no global relay count limit.

        # Endpoint waiting lock. When a relay is assigned for pair (i, j), both
        # endpoints store the relay id here and must stop until relay_ready=True.
        self.endpoint_wait_pair = None
        self.endpoint_wait_relay_id = None
        self.endpoint_wait_steps = 0
        self.RELAY_ENDPOINT_WAIT_TIMEOUT = 180

        self.relay_path = []
        self.relay_path_index = 0
        self.relay_prev_pos = np.copy(self.pos)
        self.relay_stuck_counter = 0
        self.RELAY_STUCK_LIMIT = 25
        self.relay_assign_life = 0
        self.RELAY_ASSIGN_TIMEOUT = 160

        self.relay_request_cooldown = 0
        self.RELAY_REQUEST_COOLDOWN = 20
        # ==========================================

        # ========== CONNECTIVITY RECOVERY ==========
        # If an agent is almost exactly at the sensing boundary, the old
        # v = eps/(2dt) rule can freeze it. These parameters allow a safe
        # direction-aware step or a small recovery step before requesting relay.
        self.MIN_PROGRESS_SPEED = max(1e-4, 0.02 * self.v_max)
        self.EPS_FREEZE_MARGIN = 0.05
        self.SAFE_SPEED_SEARCH_ITERS = 12

        # Safe-point scan used when the selected future link becomes unsafe.
        # The search is done inside the one-step reachable disk, capped by
        # sensing_range, so the checked next_pos is the position the robot can
        # actually reach in the current timestep.
        self.SAFE_POINT_SCAN_RADIAL_SAMPLES = 6
        self.SAFE_POINT_SCAN_ANGLE_SAMPLES = 36

        # A link is considered dangerous when it already failed the future check
        # or when its remaining distance margin is very small. Only dangerous
        # links are allowed to trigger a relay request.
        self.DANGEROUS_LINK_MARGIN = max(self.EPS_FREEZE_MARGIN, 0.05 * self.sensing_range)

        # Case 2 low-speed relay trigger. A relay is not requested from one
        # small velocity value. The robot must stay in a gateway/connector-like
        # situation with velocity below LOW_SPEED_RELAY_THRESHOLD for several
        # consecutive steps. With the existing relay-failure confirmation, 5
        # here usually means the relay is assigned after about 5-7 slow steps.
        self.LOW_SPEED_RELAY_THRESHOLD = 5e-3
        self.LOW_SPEED_RELAY_CONFIRM_STEPS = 7
        self.low_speed_relay_counter = 0
        self.low_speed_relay_pair = None

        # Voronoi-based relay redundancy check. This is evaluated lazily only
        # when a relay is requested. Results are stored on the candidate robot
        # object so another endpoint can reuse the same result while the swarm
        # positions remain unchanged.
        self.VORONOI_REDUNDANCY_SAMPLE_STEP = 1.0
        self.VORONOI_REDUNDANCY_COVERAGE_THRESHOLD = 1.0
        self.VORONOI_REDUNDANCY_MIN_SAMPLES = 3
        self.VORONOI_REDUNDANCY_POS_ROUND = 3
        # ===========================================



    # ------------------------------------------------------------------
    # Basic pairwise and critical-agent logic
    # ------------------------------------------------------------------
    def _compute_pairwise_info(self, agents, env):
        n = len(agents)
        dists = np.empty(n, dtype=float)
        los = [False] * n
        obs = env.obstacles
        for a in agents:
            idx = a.index
            dists[idx] = np.linalg.norm(a.pos - self.pos)
            los[idx] = ray_intersects_aabb(self.pos, a.pos, obs)
        return dists, los

    def get_critical_agents(self, agents, env):
        """
        Get critical agents with definition in
        Hierarchical Distributed Control for Global Network Integrity Preservation
        in Multi-Robot Systems.
        """
        critical_agents = []
        dists, los = self._compute_pairwise_info(agents, env)
        for agent in agents:
            if agent.index != self.index:
                if self.is_critical_agent(agent, agents, env, dists, los):
                    critical_agents.append(agent.index)
        return critical_agents

    def is_critical_agent(self, agent, agents, env, dists_self=None, los_self=None):
        """
        A neighbor is critical if it lies in the annulus
        (critical_range, sensing_range) and there is no visible robot in the
        intersection of the two non-critical regions that can make the link redundant.
        """
        if agent.index == self.index:
            return False

        if dists_self is None or los_self is None:
            dists_self, los_self = self._compute_pairwise_info(agents, env)

        rij = dists_self[agent.index]

        if rij >= self.sensing_range:
            return False

        if not (self.critical_range < rij < self.sensing_range):
            return False

        # If current LOS is blocked, this link is not considered directly critical.
        if los_self[agent.index]:
            return False

        for other in agents:
            if other.index == self.index or other.index == agent.index:
                continue

            d_other_i = np.linalg.norm(other.pos - self.pos)
            d_other_j = np.linalg.norm(other.pos - agent.pos)

            if ray_intersects_aabb(self.pos, other.pos, env.obstacles):
                continue
            if ray_intersects_aabb(agent.pos, other.pos, env.obstacles):
                continue

            in_Sn_i = d_other_i < self.critical_range
            in_Sn_j = d_other_j < agent.critical_range

            if in_Sn_i and in_Sn_j:
                return False

        return True

    def get_non_redundant_agents(self):
        return self.non_redundant_agents

    # ------------------------------------------------------------------
    # Relay helpers
    # ------------------------------------------------------------------
    def _relay_pair_key(self, id_a, id_b):
        return tuple(sorted((int(id_a), int(id_b))))

    def find_existing_relay_for_pair(self, pair_key, agents):
        for robot in agents:
            if not getattr(robot, "is_relay_robot", False):
                continue
            if getattr(robot, "relay_pair", None) == pair_key:
                return robot.index
        return None

    def get_existing_relay_robot_for_pair(self, pair_key, agents):
        """
        Return the relay robot object assigned to pair_key, or None.
        """
        relay_id = self.find_existing_relay_for_pair(pair_key, agents)
        if relay_id is None:
            return None
        return agents[relay_id]

    def _clear_endpoint_relay_wait(self):
        self.endpoint_wait_pair = None
        self.endpoint_wait_relay_id = None
        self.endpoint_wait_steps = 0

    def is_endpoint_of_pending_relay(self, agents):
        """
        Hard endpoint lock.

        If this robot is one endpoint of a pair that already has an assigned
        relay, it MUST wait until that relay reaches relay_point.

        This is intentionally stronger than only checking connectivity inside
        mobility_constraint(): the endpoint returns before Lloyd/recovery logic,
        so it cannot move while the relay is still travelling.
        """
        wait_pair = getattr(self, "endpoint_wait_pair", None)
        wait_relay_id = getattr(self, "endpoint_wait_relay_id", None)

        # Fast path: this endpoint was explicitly locked by assign_relay_robot().
        if wait_pair is not None and wait_relay_id is not None:
            if 0 <= wait_relay_id < len(agents):
                relay = agents[wait_relay_id]
                same_relay = (
                    getattr(relay, "is_relay_robot", False)
                    and getattr(relay, "relay_pair", None) == wait_pair
                )
                if same_relay:
                    if getattr(relay, "relay_ready", False):
                        self._clear_endpoint_relay_wait()
                        return False

                    self.endpoint_wait_steps += 1
                    # Usually the relay releases itself if stuck/timeout. This
                    # timeout is only a safety fallback to avoid permanent lock.
                    if self.endpoint_wait_steps >= self.RELAY_ENDPOINT_WAIT_TIMEOUT:
                        self._clear_endpoint_relay_wait()
                        return False
                    return True

            # Relay disappeared or was released before ready.
            self._clear_endpoint_relay_wait()
            return False

        # Fallback scan: useful if this endpoint did not receive the explicit
        # lock because of step ordering, but an active relay already exists.
        for robot in agents:
            if not getattr(robot, "is_relay_robot", False):
                continue
            pair = getattr(robot, "relay_pair", None)
            if pair is None or self.index not in pair:
                continue
            if not getattr(robot, "relay_ready", False):
                self.endpoint_wait_pair = pair
                self.endpoint_wait_relay_id = robot.index
                self.endpoint_wait_steps = 0
                return True

        return False

    def _point_in_obstacle(self, point, env):
        for x, y, w, h in env.obstacles:
            if x <= point[0] <= x + w and y <= point[1] <= y + h:
                return True
        return False

    def _future_worst_positions(self, next_pos, neighbor, d):
        """
        Worst-case points of the neighbor at the end of this timestep.

        Both robots move during the same timestep, so the neighbor should not be
        treated as frozen at neighbor.pos. Using neighbor_future makes the same
        future-position model consistent across relay validation and direct
        connectivity checking.
        """
        neighbor_vel = getattr(neighbor, "vel", np.zeros(2, dtype=float))
        neighbor_future = neighbor.pos + neighbor_vel * self.timestep

        v_ij = next_pos - neighbor_future
        norm_v = np.linalg.norm(v_ij)

        if norm_v < 1e-9:
            return []

        u_ij = v_ij / norm_v
        u_perp = np.array([-u_ij[1], u_ij[0]])

        j1 = neighbor_future + d * u_perp
        j2 = neighbor_future - d * u_perp
        return [j1, j2]

    def _relay_point_is_valid(self, relay_point, next_pos, neighbor, d, env):
        """
        relay_point is valid if it can make a 2-hop link:
            next_pos -- relay_point -- neighbor worst positions.
        """
        if not env.contains(relay_point):
            return False

        if self._point_in_obstacle(relay_point, env):
            return False

        if np.linalg.norm(relay_point - next_pos) >= self.sensing_range:
            return False

        if ray_intersects_aabb(relay_point, next_pos, env.obstacles):
            return False

        worst_positions = self._future_worst_positions(next_pos, neighbor, d)
        if len(worst_positions) == 0:
            return False

        for wpos in worst_positions:
            if np.linalg.norm(relay_point - wpos) >= self.sensing_range:
                return False

            if ray_intersects_aabb(relay_point, wpos, env.obstacles):
                return False

        return True

    def _segment_distance(self, point, a, b):
        """Distance from point to segment a-b."""
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-12:
            return float(np.linalg.norm(point - a))
        t = float(np.clip(np.dot(point - a, ab) / denom, 0.0, 1.0))
        proj = a + t * ab
        return float(np.linalg.norm(point - proj))

    def _relay_point_is_valid_for_current_and_future(self, relay_point, next_pos, neighbor, d, env):
        """
        A good relay point must be valid for the future test AND also visible
        from the current endpoint positions. This avoids visually random relay
        points that only satisfy an abstract future check.
        """
        if not self._relay_point_is_valid(relay_point, next_pos, neighbor, d, env):
            return False

        if np.linalg.norm(relay_point - self.pos) >= self.sensing_range:
            return False
        if ray_intersects_aabb(relay_point, self.pos, env.obstacles):
            return False

        if np.linalg.norm(relay_point - neighbor.pos) >= self.sensing_range:
            return False
        if ray_intersects_aabb(relay_point, neighbor.pos, env.obstacles):
            return False

        return True

    def find_relay_point(self, next_pos, neighbor, d, env, grid_step=0.5):
        """
        Find the relay point as the midpoint between the two endpoint robots
        that require relay support.

        Only this relay-point generation rule is changed. Other relay logic,
        including validity checking, redundant robot selection, path planning,
        endpoint locking, and relay release, remains unchanged.
        """
        a_now = np.array(self.pos, dtype=float)
        b_now = np.array(neighbor.pos, dtype=float)
        a_future = np.array(next_pos, dtype=float)

        # The relay robot must move to the midpoint of the current failed pair.
        relay_point = 0.5 * (a_now + b_now)

        # Keep the original safety/validity rule: the relay point must be inside
        # free space, visible from both endpoints, within sensing range, and valid
        # for the future connectivity check.
        if not self._relay_point_is_valid_for_current_and_future(
            relay_point=relay_point,
            next_pos=a_future,
            neighbor=neighbor,
            d=d,
            env=env,
        ):
            return None

        return relay_point


    # ------------------------------------------------------------------
    # A* path planning for relay movement
    # ------------------------------------------------------------------
    def _grid_key(self, point, grid_step=1.0):
        return (int(round(point[0] / grid_step)), int(round(point[1] / grid_step)))

    def _grid_to_point(self, key, grid_step=1.0):
        return np.array([key[0] * grid_step, key[1] * grid_step], dtype=float)

    def _is_grid_point_free(self, key, env, grid_step=1.0):
        p = self._grid_to_point(key, grid_step)
        if not env.contains(p):
            return False
        if self._point_in_obstacle(p, env):
            return False
        return True

    def _nearest_free_grid_key(self, point, env, grid_step=1.0, max_radius=3):
        start_key = self._grid_key(point, grid_step)
        if self._is_grid_point_free(start_key, env, grid_step):
            return start_key

        best_key = None
        best_dist = float("inf")
        for radius in range(1, max_radius + 1):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    key = (start_key[0] + dx, start_key[1] + dy)
                    if not self._is_grid_point_free(key, env, grid_step):
                        continue
                    p = self._grid_to_point(key, grid_step)
                    dist = np.linalg.norm(p - point)
                    if dist < best_dist:
                        best_dist = dist
                        best_key = key
            if best_key is not None:
                return best_key
        return None

    def _astar_path(self, start, goal, env, grid_step=1.0, max_expansions=20000):
        """
        A* path planning on a grid for relay robots.

        Safety details:
        - uses only free grid points inside the environment;
        - rejects each grid edge whose segment crosses an obstacle;
        - uses a grid-step-scaled Euclidean heuristic so costs stay consistent;
        - has max_expansions as a guard against bad maps or unbounded env.contains();
        - ignores stale heap entries when a better g_score is already known.
        """
        start_key = self._nearest_free_grid_key(start, env, grid_step)
        goal_key = self._nearest_free_grid_key(goal, env, grid_step)

        if start_key is None or goal_key is None:
            return []

        neighbors = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ]

        def heuristic(a, b):
            return float(grid_step * np.hypot(a[0] - b[0], a[1] - b[1]))

        open_heap = []
        heapq.heappush(open_heap, (heuristic(start_key, goal_key), 0.0, start_key))
        came_from = {}
        g_score = {start_key: 0.0}
        closed = set()
        expansions = 0

        while open_heap:
            _, current_g, current = heapq.heappop(open_heap)

            if current in closed:
                continue

            # Stale heap entry: a better path to this node was pushed later.
            if current_g > g_score.get(current, float("inf")) + 1e-12:
                continue

            expansions += 1
            if expansions > max_expansions:
                return []

            if current == goal_key:
                path_keys = [current]
                while current in came_from:
                    current = came_from[current]
                    path_keys.append(current)
                path_keys.reverse()
                return [self._grid_to_point(k, grid_step) for k in path_keys]

            closed.add(current)
            current_point = self._grid_to_point(current, grid_step)

            for dx, dy in neighbors:
                nxt = (current[0] + dx, current[1] + dy)
                if not self._is_grid_point_free(nxt, env, grid_step):
                    continue

                next_point = self._grid_to_point(nxt, grid_step)

                if ray_intersects_aabb(current_point, next_point, env.obstacles):
                    continue

                step_cost = float(np.linalg.norm(next_point - current_point))
                tentative_g = current_g + step_cost

                if tentative_g < g_score.get(nxt, float("inf")):
                    came_from[nxt] = current
                    g_score[nxt] = tentative_g
                    f_score = tentative_g + heuristic(nxt, goal_key)
                    heapq.heappush(open_heap, (f_score, tentative_g, nxt))

        return []

    def _shortcut_path(self, path, env):
        if len(path) <= 2:
            return path

        shortened = [path[0]]
        i = 0

        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if not ray_intersects_aabb(path[i], path[j], env.obstacles):
                    break
                j -= 1
            shortened.append(path[j])
            i = j

        return shortened

    def _plan_relay_path(self, start, relay_point, env, grid_step=1.0):
        """
        Plan a path for a relay robot.

        If direct LOS is clear, use the exact relay_point as the only waypoint.
        Otherwise, use A* to reach a nearby grid point and then require the final
        segment to the exact relay_point to be obstacle-free. If that final
        segment is blocked, the path is rejected instead of returning a partial
        path that could make the relay robot stuck near a wall.
        """
        relay_point = np.array(relay_point, dtype=float)

        if not env.contains(relay_point):
            return []
        if self._point_in_obstacle(relay_point, env):
            return []

        if not ray_intersects_aabb(start, relay_point, env.obstacles):
            return [relay_point]

        path = self._astar_path(start, relay_point, env, grid_step=grid_step)
        if len(path) == 0:
            return []

        path = self._shortcut_path(path, env)
        if len(path) == 0:
            return []

        # The A* goal is a grid cell near relay_point. The relay task is valid
        # only if the robot can also reach the exact relay_point from that cell.
        if np.linalg.norm(path[-1] - relay_point) > 1e-9:
            if ray_intersects_aabb(path[-1], relay_point, env.obstacles):
                return []
            path.append(relay_point)

        return path

    # ------------------------------------------------------------------
    # Redundant robot selection for relay
    # ------------------------------------------------------------------
    def estimate_unique_coverage_score(self, robot, agents, env, sample_step=1.0):
        """
        Smaller score means the robot is more redundant because most of its
        visible sensing area is already covered by other robots.
        """
        xmin = robot.pos[0] - robot.sensing_range
        xmax = robot.pos[0] + robot.sensing_range
        ymin = robot.pos[1] - robot.sensing_range
        ymax = robot.pos[1] + robot.sensing_range

        unique_count = 0
        visible_count = 0

        xs = np.arange(xmin, xmax + sample_step, sample_step)
        ys = np.arange(ymin, ymax + sample_step, sample_step)

        for x in xs:
            for y in ys:
                p = np.array([x, y], dtype=float)

                if not env.contains(p):
                    continue
                if self._point_in_obstacle(p, env):
                    continue
                if np.linalg.norm(p - robot.pos) >= robot.sensing_range:
                    continue
                if ray_intersects_aabb(robot.pos, p, env.obstacles):
                    continue

                visible_count += 1

                covered_by_other = False
                for other in agents:
                    if other.index == robot.index:
                        continue
                    if np.linalg.norm(p - other.pos) >= other.sensing_range:
                        continue
                    if ray_intersects_aabb(other.pos, p, env.obstacles):
                        continue
                    covered_by_other = True
                    break

                if not covered_by_other:
                    unique_count += 1

        if visible_count == 0:
            return 0.0

        return unique_count / visible_count

    # NOTE: These graph-connectivity helpers are kept from version 2 for compatibility.
    # Relay selection below intentionally follows version 1: feasible path first,
    # direct LOS priority, critical_count preference, and unique coverage score.
    def _communication_link_exists(self, robot_a, robot_b, env):
        """
        A communication edge exists only when the two robots are inside mutual
        sensing range and the straight segment between them is not blocked by an
        obstacle. The min range is used for safety if different robots have
        different sensing_range values.
        """
        range_ab = min(robot_a.sensing_range, robot_b.sensing_range)
        if np.linalg.norm(robot_a.pos - robot_b.pos) >= range_ab:
            return False
        if ray_intersects_aabb(robot_a.pos, robot_b.pos, env.obstacles):
            return False
        return True

    def _network_connected_without_robot(self, removed_id, agents, env):
        """
        Redundant relay definition used here:
            a robot is redundant iff removing it from the current communication
            graph still leaves the remaining global network connected.

        This is stricter and more correct than using only local critical_count.
        It prevents selecting an articulation robot as relay.
        """
        active_ids = [robot.index for robot in agents if robot.index != removed_id]
        if len(active_ids) <= 1:
            return True

        active_set = set(active_ids)
        start_id = active_ids[0]
        stack = [start_id]
        visited = set()

        while stack:
            current_id = stack.pop()
            if current_id in visited:
                continue
            visited.add(current_id)

            current_robot = agents[current_id]
            for other_id in active_ids:
                if other_id == current_id or other_id in visited:
                    continue
                other_robot = agents[other_id]
                if self._communication_link_exists(current_robot, other_robot, env):
                    stack.append(other_id)

        return visited == active_set

    def _network_connected_without_link(self, id_a, id_b, agents, env):
        """
        Return True if the global communication graph remains connected after
        removing only the communication edge id_a--id_b.

        This is different from _network_connected_without_robot():
        - removing a robot checks whether that robot is an articulation point;
        - removing a link checks whether the selected link is a bridge/cut-edge.

        Case 2 relay should be triggered by a dangerous required link only when
        removing that exact link would disconnect the full network. This handles
        endpoint cases such as a leaf robot: removing the robot may keep the
        remaining network connected, but losing its only link still disconnects
        the full robot network.
        """
        if id_a is None or id_b is None:
            return False

        id_a = int(id_a)
        id_b = int(id_b)

        active_ids = [int(robot.index) for robot in agents]
        if len(active_ids) <= 1:
            return True

        if id_a not in active_ids or id_b not in active_ids:
            return False

        blocked_pair = self._relay_pair_key(id_a, id_b)
        active_set = set(active_ids)
        start_id = active_ids[0]
        stack = [start_id]
        visited = set()

        while stack:
            current_id = stack.pop()
            if current_id in visited:
                continue
            visited.add(current_id)

            current_robot = agents[current_id]
            for other_id in active_ids:
                if other_id == current_id or other_id in visited:
                    continue

                if self._relay_pair_key(current_id, other_id) == blocked_pair:
                    continue

                other_robot = agents[other_id]
                if self._communication_link_exists(current_robot, other_robot, env):
                    stack.append(other_id)

        return visited == active_set

    def _relay_redundancy_cache_key(self, agents, env, sample_step):
        """
        Cache key for a whole-swarm redundancy check.

        The check depends on robot positions, sensing ranges, obstacle layout,
        and sampling resolution. The key is intentionally rounded so multiple
        relay requests in the same effective timestep can reuse the result, but
        it is invalidated automatically once robots move.
        """
        ndigits = int(getattr(self, "VORONOI_REDUNDANCY_POS_ROUND", 3))

        positions_key = tuple(
            (
                int(robot.index),
                round(float(robot.pos[0]), ndigits),
                round(float(robot.pos[1]), ndigits),
                round(float(robot.sensing_range), ndigits),
                round(float(robot.critical_range), ndigits),
            )
            for robot in agents
        )

        obstacles_key = tuple(
            tuple(round(float(value), ndigits) for value in obs)
            for obs in getattr(env, "obstacles", [])
        )

        return (
            positions_key,
            obstacles_key,
            round(float(sample_step), ndigits),
        )

    def _visible_voronoi_generators_for_robot(self, robot, agents, env):
        """
        Use the same idea as lloyd.py without changing Lloyd itself:
        select the robot and visible neighbors inside sensing_range as local
        Voronoi generators. This is used only for redundancy checking when a
        relay is requested.
        """
        generators = [robot.index]

        for other in agents:
            if other.index == robot.index:
                continue

            if np.linalg.norm(other.pos - robot.pos) >= robot.sensing_range:
                continue

            if ray_intersects_aabb(robot.pos, other.pos, env.obstacles):
                continue

            generators.append(other.index)

        return generators

    def _robot_local_voronoi_polygon(self, robot, agents, env):
        """
        Return the local Voronoi polygon that contains the candidate robot.
        This reuses compute_voronoi_diagrams() from lloyd.py, so Lloyd's normal
        behavior remains unchanged.
        """
        generators = self._visible_voronoi_generators_for_robot(robot, agents, env)
        if len(generators) < 2:
            return None

        generator_positions = np.array([agents[idx].pos for idx in generators], dtype=float)

        try:
            vor = compute_voronoi_diagrams(generator_positions, env)
        except Exception:
            return None

        robot_point = Point(float(robot.pos[0]), float(robot.pos[1]))

        best_polygon = None
        best_area = float("inf")

        for region in getattr(vor, "filtered_regions", []):
            if len(region) < 3:
                continue

            try:
                vertices = vor.vertices[region + [region[0]], :]
                polygon = Polygon(vertices)
            except Exception:
                continue

            if polygon.is_empty or not polygon.is_valid or polygon.area <= 1e-9:
                continue

            # covers keeps boundary cases. contains can fail when the generator
            # lies numerically on a Voronoi boundary.
            if polygon.covers(robot_point):
                if polygon.area < best_area:
                    best_area = polygon.area
                    best_polygon = polygon

        return best_polygon

    def _sample_robot_voronoi_cell_points(self, robot, agents, env, sample_step=1.0):
        """
        Sample valid points inside the candidate robot's local Voronoi cell.

        A point is considered part of the candidate's coverage responsibility if
        it lies inside the Voronoi polygon, inside free space, inside the
        candidate's critical_range, and has LOS from the candidate. This matches
        the centroid filtering idea in lloyd.py, but returns points instead of a
        centroid.
        """
        polygon = self._robot_local_voronoi_polygon(robot, agents, env)
        if polygon is None:
            return []

        minx, miny, maxx, maxy = polygon.bounds
        if maxx - minx <= 1e-9 or maxy - miny <= 1e-9:
            return []

        # Sample cell centers, not only grid boundary points. This avoids
        # missing small cells when the robot position is not aligned to the grid.
        xs = np.arange(minx + 0.5 * sample_step, maxx + 0.5 * sample_step, sample_step)
        ys = np.arange(miny + 0.5 * sample_step, maxy + 0.5 * sample_step, sample_step)

        if len(xs) == 0 or len(ys) == 0:
            return []

        xx, yy = np.meshgrid(xs, ys)
        grid_points = np.stack([xx.ravel(), yy.ravel()], axis=-1)

        try:
            mask_polygon = np.asarray(
                shapely_covers(polygon, shapely_points(grid_points)),
                dtype=bool,
            )
        except Exception:
            mask_polygon = np.array(
                [polygon.covers(Point(float(p[0]), float(p[1]))) for p in grid_points],
                dtype=bool,
            )

        if not np.any(mask_polygon):
            return []

        candidates = grid_points[mask_polygon]

        # Keep only points inside critical_range, same as centroid_region() in
        # the provided Lloyd implementation.
        distances = np.linalg.norm(candidates - robot.pos, axis=1)
        candidates = candidates[distances < robot.critical_range]

        if len(candidates) == 0:
            return []

        if len(getattr(env, "obstacles", [])) > 0:
            obstacle_free = np.ones(len(candidates), dtype=bool)
            for x, y, w, h in env.obstacles:
                in_x = (candidates[:, 0] >= x) & (candidates[:, 0] <= x + w)
                in_y = (candidates[:, 1] >= y) & (candidates[:, 1] <= y + h)
                obstacle_free &= ~(in_x & in_y)
            candidates = candidates[obstacle_free]

        valid_points = []
        for p in candidates:
            if not env.contains(p):
                continue
            if ray_intersects_aabb(robot.pos, p, env.obstacles):
                continue
            valid_points.append(np.array(p, dtype=float))

        return valid_points

    def _point_covered_by_other_robot(self, point, robot, agents, env):
        """Return True if any other robot covers this sampled Voronoi point."""
        for other in agents:
            if other.index == robot.index:
                continue
            if np.linalg.norm(point - other.pos) >= other.sensing_range:
                continue
            if ray_intersects_aabb(other.pos, point, env.obstacles):
                continue
            return True
        return False

    def _voronoi_cell_covered_by_others(self, robot, agents, env, sample_step=1.0):
        """
        Check whether the candidate robot's Voronoi cell is already covered by
        other robots.

        This is a sampling-based check. With coverage_threshold=1.0, every
        sampled point in the candidate's valid Voronoi cell must be covered by at
        least one other robot.
        """
        samples = self._sample_robot_voronoi_cell_points(
            robot=robot,
            agents=agents,
            env=env,
            sample_step=sample_step,
        )

        sample_count = len(samples)
        if sample_count == 0:
            return True, 1.0, 0, 0
        # min_samples = int(getattr(self, "VORONOI_REDUNDANCY_MIN_SAMPLES", 3))
        # if sample_count < min_samples:
        #     return False, 0.0, sample_count, sample_count

        covered_count = 0
        for p in samples:
            if self._point_covered_by_other_robot(p, robot, agents, env):
                covered_count += 1

        covered_ratio = covered_count / max(sample_count, 1)
        uncovered_count = sample_count - covered_count
        threshold = float(getattr(self, "VORONOI_REDUNDANCY_COVERAGE_THRESHOLD", 1.0))

        return covered_ratio >= threshold, covered_ratio, uncovered_count, sample_count

    def _is_redundant_by_connectivity_and_voronoi_coverage_uncached(self, robot, agents, env, sample_step=1.0):
        """
        New relay-redundancy definition:
            1. Removing the robot keeps the global communication graph connected.
            2. The robot's valid Voronoi cell is fully covered by other robots.
        """
        if not self._network_connected_without_robot(robot.index, agents, env):
            return False, {
                "connected_without_robot": False,
                "voronoi_covered": False,
                "coverage_ratio": 0.0,
                "uncovered_count": None,
                "sample_count": None,
            }

        covered, ratio, uncovered_count, sample_count = self._voronoi_cell_covered_by_others(
            robot=robot,
            agents=agents,
            env=env,
            sample_step=sample_step,
        )

        return bool(covered), {
            "connected_without_robot": True,
            "voronoi_covered": bool(covered),
            "coverage_ratio": float(ratio),
            "uncovered_count": int(uncovered_count),
            "sample_count": int(sample_count),
        }

    def _is_redundant_by_connectivity_and_voronoi_coverage(self, robot, agents, env, sample_step=None):
        """
        Cached version of the new redundancy check.

        The cache lives on the candidate robot object, so if another endpoint
        tries to request a relay in the same swarm state, it can reuse the
        previous result without recomputing Voronoi/sampling.
        """
        if sample_step is None:
            sample_step = float(getattr(self, "VORONOI_REDUNDANCY_SAMPLE_STEP", 1.0))

        cache_key = self._relay_redundancy_cache_key(agents, env, sample_step)
        cached_key = getattr(robot, "_relay_voronoi_redundancy_cache_key", None)

        if cached_key == cache_key:
            return bool(getattr(robot, "_relay_voronoi_redundancy_cache_value", False))

        value, details = self._is_redundant_by_connectivity_and_voronoi_coverage_uncached(
            robot=robot,
            agents=agents,
            env=env,
            sample_step=sample_step,
        )

        robot._relay_voronoi_redundancy_cache_key = cache_key
        robot._relay_voronoi_redundancy_cache_value = bool(value)
        robot._relay_voronoi_redundancy_cache_details = details

        return bool(value)

    def is_redundant_robot_candidate(self, robot, agents, env, relay_point, forbidden_ids):
        if robot.index in forbidden_ids:
            return False

        if getattr(robot, "is_relay_robot", False):
            return False

        # Do not pull a robot that is already an endpoint waiting for another relay.
        if getattr(robot, "endpoint_wait_pair", None) is not None:
            return False

        # New hard rule: a relay candidate is checked only when relay is being
        # requested, and it must be redundant both in connectivity and Voronoi
        # coverage. Result is cached on the candidate robot.
        if not self._is_redundant_by_connectivity_and_voronoi_coverage(
            robot=robot,
            agents=agents,
            env=env,
            sample_step=self.VORONOI_REDUNDANCY_SAMPLE_STEP,
        ):
            return False

        path = robot._plan_relay_path(robot.pos, relay_point, env, grid_step=1.0)
        if len(path) == 0:
            return False

        return True

    def select_redundant_robot_for_relay(self, relay_point, agents, env, forbidden_ids):
        """
        Select exactly ONE relay robot.

        New hard redundancy definition used here:
            A robot may become relay only if removing it keeps the global network
            connected AND its valid Voronoi cell is fully covered by other robots.

        This check is intentionally lazy: it is executed only inside relay
        selection. The result is cached on the candidate robot so other robots can
        reuse it while the swarm state is unchanged.
        """
        forbidden_ids = set(forbidden_ids)
        relay_point = np.array(relay_point, dtype=float)

        best_id = None
        best_path = []
        best_rank = None
        best_score = float("inf")

        for robot in agents:
            if robot.index in forbidden_ids:
                continue

            if getattr(robot, "is_relay_robot", False):
                continue

            # A robot that is already locked as an endpoint for another relay
            # must not be selected as a relay candidate.
            if getattr(robot, "endpoint_wait_pair", None) is not None:
                continue

            if not self._is_redundant_by_connectivity_and_voronoi_coverage(
                robot=robot,
                agents=agents,
                env=env,
                sample_step=self.VORONOI_REDUNDANCY_SAMPLE_STEP,
            ):
                continue

            direct_clear = not ray_intersects_aabb(robot.pos, relay_point, env.obstacles)

            if direct_clear:
                relay_path = [relay_point]
            else:
                relay_path = robot._plan_relay_path(
                    robot.pos,
                    relay_point,
                    env,
                    grid_step=1.0,
                )

            if len(relay_path) == 0:
                continue

            try:
                critical_count = len(robot.get_critical_agents(agents, env))
            except Exception:
                critical_count = 99

            # Keep the old coverage score only as a ranking term after the new
            # hard Voronoi-coverage condition has already passed.
            unique_coverage = self.estimate_unique_coverage_score(
                robot=robot,
                agents=agents,
                env=env,
                sample_step=1.0,
            )

            path_length = 0.0
            prev = robot.pos
            for wp in relay_path:
                path_length += np.linalg.norm(wp - prev)
                prev = wp

            path_score = path_length / (robot.sensing_range + 1e-9)

            direct_rank = 0 if direct_clear else 1
            rank = (direct_rank, critical_count)
            score = 0.70 * path_score + 0.30 * unique_coverage

            if best_rank is None or rank < best_rank or (rank == best_rank and score < best_score):
                best_rank = rank
                best_score = score
                best_id = robot.index
                best_path = relay_path

        return best_id, best_path

    def assign_relay_robot(self, relay_id, relay_point, pair_ids, agents, relay_path=None):
        relay_robot = agents[relay_id]
        pair_key = self._relay_pair_key(pair_ids[0], pair_ids[1])

        relay_robot.is_relay_robot = True
        relay_robot.relay_point = np.array(relay_point, dtype=float)
        relay_robot.relay_pair = pair_key
        relay_robot.relay_ready = False
        relay_robot.relay_life = 0

        if relay_path is None:
            relay_path = [np.array(relay_point, dtype=float)]

        relay_robot.relay_path = [np.array(p, dtype=float) for p in relay_path]
        relay_robot.relay_path_index = 0
        relay_robot.goal = np.array(relay_robot.relay_path[0], dtype=float)

        relay_robot.relay_prev_pos = np.copy(relay_robot.pos)
        relay_robot.relay_stuck_counter = 0
        relay_robot.relay_assign_life = 0

        # HARD LOCK BOTH ENDPOINTS until the relay reaches relay_point.
        # This is the key rule requested by the user: the two robots at the
        # failed link are not allowed to continue toward their Lloyd goals until
        # relay_ready=True.
        for endpoint_id in pair_key:
            endpoint = agents[endpoint_id]
            endpoint.endpoint_wait_pair = pair_key
            endpoint.endpoint_wait_relay_id = relay_id
            endpoint.endpoint_wait_steps = 0

    def has_active_relay_connection(self, next_pos, neighbor, d, agents, env):
        pair_key = self._relay_pair_key(self.index, neighbor.index)

        for robot in agents:
            if robot.index == self.index or robot.index == neighbor.index:
                continue

            if not getattr(robot, "is_relay_robot", False):
                continue
            if getattr(robot, "relay_pair", None) != pair_key:
                continue
            if not getattr(robot, "relay_ready", False):
                continue

            if self._relay_point_is_valid(robot.pos, next_pos, neighbor, d, env):
                return True

        return False

    def _find_any_active_relay(self, agents):
        """Return any relay robot that is currently travelling or ready."""
        for robot in agents:
            if getattr(robot, "is_relay_robot", False):
                return robot
        return None

    def _count_active_relays(self, agents):
        """Count all relay robots that are currently assigned."""
        return sum(1 for robot in agents if getattr(robot, "is_relay_robot", False))

    def _endpoint_has_other_pending_relay(self, pair_key, agents):
        """
        Multiple relays are allowed, but one endpoint cannot be locked by two
        different relay pairs at the same time because endpoint_wait_pair stores
        only one pending pair.
        """
        for endpoint_id in pair_key:
            if endpoint_id < 0 or endpoint_id >= len(agents):
                return True

            endpoint = agents[endpoint_id]
            wait_pair = getattr(endpoint, "endpoint_wait_pair", None)
            wait_relay_id = getattr(endpoint, "endpoint_wait_relay_id", None)

            if wait_pair is None or wait_relay_id is None:
                continue

            if wait_pair == pair_key:
                continue

            # If the recorded relay is still alive, this endpoint is busy.
            if 0 <= wait_relay_id < len(agents):
                relay = agents[wait_relay_id]
                if getattr(relay, "is_relay_robot", False):
                    return True

            # Stale lock: clear it and allow the new relay request.
            endpoint._clear_endpoint_relay_wait()

        return False

    def _relay_failure_confirmed(self, pair_key):
        """
        Confirm the same failed pair for several consecutive requests before
        spawning a relay. This filters out short transient failures and prevents
        relay points from being generated too often.
        """
        if self.relay_failure_pair == pair_key:
            self.relay_failure_count += 1
        else:
            self.relay_failure_pair = pair_key
            self.relay_failure_count = 1

        return self.relay_failure_count >= self.RELAY_FAILURE_CONFIRM_STEPS

    def _clear_relay_failure_memory(self):
        self.relay_failure_pair = None
        self.relay_failure_count = 0

    def request_relay_for_failed_link(self, next_pos, failed_neighbor, d, agents, env, force_confirm=False):
        """
        Request exactly one clear relay action for a failed pair.

        force_confirm=True is used only by Case 2 after the low-speed counter has
        already confirmed the same dangerous link for several consecutive steps.
        In that case, we skip the extra relay-failure hysteresis and cooldown so
        the confirmed low-speed case can actually assign a relay immediately
        when a valid relay point and globally redundant candidate exist.
        """
        pair_key = self._relay_pair_key(self.index, failed_neighbor.index)

        existing_relay_id = self.find_existing_relay_for_pair(pair_key, agents)
        if existing_relay_id is not None:
            existing_relay = agents[existing_relay_id]

            if getattr(existing_relay, "relay_ready", False):
                self._clear_relay_failure_memory()
                return True

            if (
                getattr(existing_relay, "relay_stuck_counter", 0) >= existing_relay.RELAY_STUCK_LIMIT
                or getattr(existing_relay, "relay_assign_life", 0) >= existing_relay.RELAY_ASSIGN_TIMEOUT
            ):
                existing_relay.release_relay()
            else:
                return True

        # Multiple independent relay tasks are allowed. Only prevent conflicts:
        # - do not duplicate the same pair, already handled above;
        # - do not let one endpoint be locked by two different relay pairs;
        # - optionally limit active relays if RELAY_MAX_ACTIVE_RELAYS is set.
        if self._endpoint_has_other_pending_relay(pair_key, agents):
            return False

        if self.RELAY_SINGLE_ACTIVE_ONLY:
            active_relay = self._find_any_active_relay(agents)
            if active_relay is not None:
                return False
        else:
            max_active = getattr(self, "RELAY_MAX_ACTIVE_RELAYS", None)
            if max_active is not None and self._count_active_relays(agents) >= int(max_active):
                return False

        if self.relay_request_cooldown > 0 and not force_confirm:
            return False

        if not force_confirm:
            if not self._relay_failure_confirmed(pair_key):
                return False
        else:
            # Case 2 already confirmed persistence through low_speed_relay_counter.
            self.relay_failure_pair = pair_key
            self.relay_failure_count = self.RELAY_FAILURE_CONFIRM_STEPS

        relay_point = self.find_relay_point(
            next_pos=next_pos,
            neighbor=failed_neighbor,
            d=d,
            env=env,
            grid_step=0.5,
        )

        if relay_point is None:
            if not force_confirm:
                self.relay_request_cooldown = self.RELAY_REQUEST_COOLDOWN
            return False

        relay_id, relay_path = self.select_redundant_robot_for_relay(
            relay_point=relay_point,
            agents=agents,
            env=env,
            forbidden_ids=[self.index, failed_neighbor.index],
        )

        if relay_id is None:
            if not force_confirm:
                self.relay_request_cooldown = self.RELAY_REQUEST_COOLDOWN
            return False

        self.assign_relay_robot(
            relay_id=relay_id,
            relay_point=relay_point,
            pair_ids=[self.index, failed_neighbor.index],
            agents=agents,
            relay_path=relay_path,
        )

        self._clear_relay_failure_memory()
        self.relay_request_cooldown = self.RELAY_REQUEST_COOLDOWN
        return True

    def should_release_relay(self, agents, env):
        if self.relay_pair is None:
            return True

        # After the relay reaches relay_point, keep it active for a minimum
        # number of ready steps. This makes the relay role visible in the
        # animation and guarantees the endpoints only resume after a real
        # relay-ready phase has happened.
        if self.relay_life < self.RELAY_MIN_READY_LIFE:
            return False

        i, j = self.relay_pair
        agent_i = agents[i]
        agent_j = agents[j]

        dist_ij = np.linalg.norm(agent_i.pos - agent_j.pos)
        if dist_ij < self.sensing_range:
            if not ray_intersects_aabb(agent_i.pos, agent_j.pos, env.obstacles):
                return True

        if self.relay_life >= self.RELAY_MAX_LIFE:
            return True

        return False

    def release_relay(self):
        self.is_relay_robot = False
        self.relay_point = None
        self.relay_pair = None
        self.relay_ready = False
        self.relay_life = 0
        self.relay_path = []
        self.relay_path_index = 0
        self.relay_prev_pos = np.copy(self.pos)
        self.relay_stuck_counter = 0
        self.relay_assign_life = 0

        # Keep goal valid because swarm.py records goal[0], goal[1] after step().
        self.goal = np.array(self.pos, dtype=float)

    # ------------------------------------------------------------------
    # Connectivity and motion helpers
    # ------------------------------------------------------------------
    def _links_safe(self, next_pos, critical_agents, agents, env, d):
        failed_ids = []
        for critical_id in critical_agents:
            neighbor = agents[critical_id]
            if self.check_future_connectivity(next_pos, neighbor, d, env):
                continue
            if self.has_active_relay_connection(next_pos, neighbor, d, agents, env):
                continue
            failed_ids.append(critical_id)
        return len(failed_ids) == 0, failed_ids

    def _normal_connectivity_speed_from_eps(self, eps_value):
        """
        Normal/original connectivity speed.

        This replaces the previous binary-search "largest safe speed" behavior.
        The speed follows the old critical-link rule based on the remaining
        distance margin to sensing_range, capped by v_max for safety.
        """
        if self.timestep <= 1e-9:
            return 0.0

        eps_value = max(float(eps_value), 0.0)
        # v = self.v_max * (eps_value / (2.0 * self.timestep))
        v = (eps_value / (2.0 * self.timestep))
        return float(np.clip(v, 0.0, self.v_max))

    def _normal_connectivity_speed(self, critical_agents, agents, env):
        """
        Compute the same speed scale as the original mobility constraint:
        use the smallest remaining margin among the active critical links.
        """
        epsi = []
        for critical_id in critical_agents:
            neighbor = agents[critical_id]
            distance = np.linalg.norm(self.pos - neighbor.pos)
            if distance >= self.sensing_range:
                continue
            if ray_intersects_aabb(self.pos, neighbor.pos, env.obstacles):
                continue
            epsi.append(self.sensing_range - distance)

        if len(epsi) == 0:
            return self._normal_connectivity_speed_from_eps(self.eps)
            # return 0.0

        return self._normal_connectivity_speed_from_eps(max(min(epsi), 1e-6))

    def _check_direction_with_normal_speed(
        self,
        direction,
        critical_agents,
        agents,
        env,
        d,
        normal_v=None,
    ):
        """
        Check one normal-speed move along a direction.

        Unlike _max_safe_speed_along_direction(), this function does not search
        for the largest feasible velocity. It uses the normal speed computed by
        the old rule, then only validates whether that one move is safe.
        """
        norm_dir = np.linalg.norm(direction)
        if norm_dir < 1e-9:
            return 0.0, self._unique_ids(critical_agents), np.array(self.pos, dtype=float)

        direction = direction / norm_dir

        if normal_v is None:
            normal_v = self._normal_connectivity_speed(critical_agents, agents, env)
        normal_v = float(np.clip(normal_v, 0.0, self.v_max))

        if normal_v <= 1e-12:
            return 0.0, self._unique_ids(critical_agents), np.array(self.pos, dtype=float)

        next_pos = self.pos + direction * normal_v * self.timestep

        if ray_intersects_aabb(self.pos, next_pos, env.obstacles):
            return 0.0, self._unique_ids(critical_agents), next_pos

        ok, failed_ids = self._links_safe(
            next_pos=next_pos,
            critical_agents=critical_agents,
            agents=agents,
            env=env,
            d=d,
        )

        if not ok:
            return 0.0, failed_ids, next_pos

        return normal_v, [], next_pos

    def _select_most_dangerous_link(self, failed_ids, critical_agents, agents):
        """
        Select the most dangerous link only from the active required links.

        critical_agents is expected to be the post-topology/post-redundancy list.
        failed_ids can contain only links that were checked in the current stage,
        but this filter keeps the function safe if a caller accidentally passes
        a wider failed list.
        """
        critical_agents = self._unique_ids(critical_agents)
        critical_set = set(critical_agents)

        failed_candidates = [
            int(cid) for cid in self._unique_ids(failed_ids or [])
            if int(cid) in critical_set
        ]

        candidates = failed_candidates if len(failed_candidates) > 0 else critical_agents
        best_id = None
        best_eps = float("inf")

        for cid in candidates:
            dist = np.linalg.norm(self.pos - agents[cid].pos)
            eps = self.sensing_range - dist
            if eps < best_eps:
                best_eps = eps
                best_id = cid

        return best_id

    def _try_single_critical_agent(self, critical_id, agents, env):
        neighbor = agents[critical_id]
        distance = np.linalg.norm(self.pos - neighbor.pos)

        if distance >= self.sensing_range:
            return 0.0, False
        if ray_intersects_aabb(self.pos, neighbor.pos, env.obstacles):
            return 0.0, False

        eps = max(self.sensing_range - distance, 1e-6)
        d = eps * self.timestep / 2

        desired_vec = self.goal - self.pos
        norm_desired = np.linalg.norm(desired_vec)
        if norm_desired < 1e-9:
            return 0.0, False

        desired_dir = desired_vec / norm_desired
        normal_v = self._normal_connectivity_speed_from_eps(eps)
        v_try, _, _ = self._check_direction_with_normal_speed(
            direction=desired_dir,
            critical_agents=[critical_id],
            agents=agents,
            env=env,
            d=d,
            normal_v=normal_v,
        )

        return v_try, v_try > 1e-12

    def _unique_ids(self, values):
        out = []
        seen = set()
        for value in values:
            value = int(value)
            if value not in seen:
                seen.add(value)
                out.append(value)
        return out

    def _merge_critical_ids(self, critical_agents, all_critical_agents):
        return self._unique_ids(list(critical_agents) + list(all_critical_agents))

    def _try_alternative_critical_agents(self, critical_agents, all_critical_agents, agents, env):
        """
        Keep the original critical-agent switching logic.

        If the selected critical link is only one representative from a topology
        and it fails, try the other original critical agents before scanning or
        requesting a relay.
        """
        if len(critical_agents) != 1 or len(all_critical_agents) < 2:
            return 0.0, None

        failed_id = critical_agents[0]
        best_alt = None
        best_alt_v = 0.0
        best_angle = np.pi * 2

        for candidate_id in all_critical_agents:
            if candidate_id == failed_id:
                continue

            v_try, ok = self._try_single_critical_agent(candidate_id, agents, env)
            if not ok:
                continue

            angle = self.angle_to_goal(agents[candidate_id].pos)
            if angle < best_angle:
                best_angle = angle
                best_alt = candidate_id
                best_alt_v = v_try

        if best_alt is None:
            return 0.0, None

        self.non_redundant_agents = [best_alt]
        return best_alt_v, best_alt

    def _motion_point_is_free(self, next_pos, env):
        if not env.contains(next_pos):
            return False
        if self._point_in_obstacle(next_pos, env):
            return False
        if ray_intersects_aabb(self.pos, next_pos, env.obstacles):
            return False
        return True

    def _future_link_margin(self, next_pos, neighbor, d, env):
        """
        Positive margin means the future link is still inside sensing range and
        LOS-safe for both worst-case points. Negative margin means unsafe.
        """
        worst_positions = self._future_worst_positions(next_pos, neighbor, d)
        if len(worst_positions) == 0:
            return -float("inf")

        margin = float("inf")
        for wpos in worst_positions:
            if ray_intersects_aabb(next_pos, wpos, env.obstacles):
                return -float("inf")
            margin = min(margin, self.sensing_range - np.linalg.norm(next_pos - wpos))
        return margin

    def _min_future_margin_to_critical_agents(self, next_pos, critical_agents, agents, env, d):
        if len(critical_agents) == 0:
            return float("inf")

        min_margin = float("inf")
        for critical_id in critical_agents:
            margin = self._future_link_margin(next_pos, agents[critical_id], d, env)
            min_margin = min(min_margin, margin)
        return min_margin

    def _find_safe_scanned_motion(
        self,
        desired_dir,
        critical_agents,
        agents,
        env,
        d,
        failed_ids=None,
        normal_v=None,
    ):
        """
        Case 1 recovery:
        When the future-connectivity check is false, scan reachable points and
        choose a next position that keeps the failed pair and all other critical
        links safe.

        Important: the scan no longer uses the largest possible speed. Its
        radius is limited by the normal/original speed for this timestep.
        """
        critical_agents = self._unique_ids(critical_agents)
        if len(critical_agents) == 0:
            return 0.0

        if normal_v is None:
            normal_v = self._normal_connectivity_speed(critical_agents, agents, env)
        normal_v = float(np.clip(normal_v, 0.0, self.v_max))

        max_step = min(self.sensing_range, normal_v * self.timestep)
        if max_step <= 1e-12:
            return 0.0

        candidate_dirs = []
        if np.linalg.norm(desired_dir) > 1e-9:
            candidate_dirs.append(desired_dir / np.linalg.norm(desired_dir))

        for critical_id in critical_agents:
            vec = agents[critical_id].pos - self.pos
            norm_vec = np.linalg.norm(vec)
            if norm_vec > 1e-9:
                candidate_dirs.append(vec / norm_vec)

        for th in np.linspace(0, 2 * np.pi, self.SAFE_POINT_SCAN_ANGLE_SAMPLES, endpoint=False):
            candidate_dirs.append(np.array([np.cos(th), np.sin(th)], dtype=float))

        radii = np.linspace(
            max_step / self.SAFE_POINT_SCAN_RADIAL_SAMPLES,
            max_step,
            self.SAFE_POINT_SCAN_RADIAL_SAMPLES,
        )

        best_point = None
        best_speed = 0.0
        best_score = -float("inf")
        seen = set()

        for direction in candidate_dirs:
            norm_dir = np.linalg.norm(direction)
            if norm_dir < 1e-9:
                continue
            direction = direction / norm_dir

            for radius in radii:
                next_pos = self.pos + direction * radius
                key = (round(float(next_pos[0]), 4), round(float(next_pos[1]), 4))
                if key in seen:
                    continue
                seen.add(key)

                if not self._motion_point_is_free(next_pos, env):
                    continue

                ok, _ = self._links_safe(
                    next_pos=next_pos,
                    critical_agents=critical_agents,
                    agents=agents,
                    env=env,
                    d=d,
                )
                if not ok:
                    continue

                speed = radius / max(self.timestep, 1e-9)
                if speed <= 1e-12:
                    continue

                progress = 0.0
                if np.linalg.norm(desired_dir) > 1e-9:
                    progress = float(np.dot(direction, desired_dir / np.linalg.norm(desired_dir)))

                min_margin = self._min_future_margin_to_critical_agents(
                    next_pos=next_pos,
                    critical_agents=critical_agents,
                    agents=agents,
                    env=env,
                    d=d,
                )
                normalized_margin = min_margin / max(self.sensing_range, 1e-9)

                # Prefer safety first, then staying close to the normal movement
                # scale, then alignment with Lloyd goal. We do not search beyond
                # the normal-speed step.
                score = 3.0 * normalized_margin + 0.8 * (radius / max_step) + 0.5 * progress

                if score > best_score:
                    best_score = score
                    best_point = next_pos
                    best_speed = min(normal_v, speed)

        if best_point is None:
            return 0.0

        self.goal = best_point
        return best_speed

    def _is_dangerous_link(self, critical_id, failed_ids, agents, env):
        """
        Case 2 decision:
        A small velocity should call relay only if the corresponding link is
        truly dangerous. The link is dangerous if it already failed the future
        check, is almost at sensing_range, or has blocked current LOS.
        """
        if critical_id is None:
            return False

        if critical_id in set(failed_ids or []):
            return True

        neighbor = agents[critical_id]
        distance = np.linalg.norm(self.pos - neighbor.pos)
        margin = self.sensing_range - distance

        if margin <= self.DANGEROUS_LINK_MARGIN:
            return True

        if distance >= self.sensing_range:
            return True

        if ray_intersects_aabb(self.pos, neighbor.pos, env.obstacles):
            return True

        return False

    def _reset_low_speed_relay_memory(self):
        self.low_speed_relay_counter = 0
        self.low_speed_relay_pair = None

    def _is_gateway_like_low_speed_case(self, dangerous_id, critical_agents, agents, env):
        """
        Case 2 relay gate based on the required dangerous link.

        A robot does not need to be an articulation point to require relay.
        For example, a leaf/end robot may not be important if removed from the
        remaining graph, but its own only link is still required to keep that
        robot connected to the network.

        Therefore this function checks the edge self--dangerous_id, not only the
        node self:
            - dangerous_id must be one of the post-topology required links;
            - removing self--dangerous_id must disconnect the full graph.
        If removing the edge still leaves the graph connected, the link is
        redundant and Case 2 must not spawn relay for it.
        """
        critical_agents = self._unique_ids(critical_agents)

        if dangerous_id is None:
            return False

        dangerous_id = int(dangerous_id)

        if len(critical_agents) == 0:
            return False

        # Only links that survived topology/remove_redundancy are allowed to
        # trigger relay. Links already removed as redundant are ignored here.
        if dangerous_id not in set(critical_agents):
            return False

        # True means the link is redundant; False means it is a bridge/cut-edge.
        if self._network_connected_without_link(self.index, dangerous_id, agents, env):
            return False

        return True

    def _low_speed_relay_ready(
        self,
        velocity,
        dangerous_id,
        critical_agents,
        failed_ids,
        agents,
        env,
    ):
        """
        Case 2 confirmation rule:
            velocity < 1e-2 for several consecutive steps
            AND the robot is in a gateway/connector-like configuration
            AND the dangerous link is really unsafe or close to unsafe.
        """
        if dangerous_id is None:
            self._reset_low_speed_relay_memory()
            return False

        if velocity >= self.LOW_SPEED_RELAY_THRESHOLD:
            self._reset_low_speed_relay_memory()
            return False

        if not self._is_gateway_like_low_speed_case(
            dangerous_id,
            critical_agents,
            agents,
            env,
        ):
            self._reset_low_speed_relay_memory()
            return False

        if not self._is_dangerous_link(dangerous_id, failed_ids, agents, env):
            self._reset_low_speed_relay_memory()
            return False

        pair_key = self._relay_pair_key(self.index, dangerous_id)
        if self.low_speed_relay_pair == pair_key:
            self.low_speed_relay_counter += 1
        else:
            self.low_speed_relay_pair = pair_key
            self.low_speed_relay_counter = 1

        return self.low_speed_relay_counter >= self.LOW_SPEED_RELAY_CONFIRM_STEPS

    def _request_relay_after_low_speed_confirmation(
        self,
        desired_dir,
        dangerous_id,
        failed_ids,
        critical_agents,
        observed_velocity,
        agents,
        env,
        d,
    ):
        """
        Request relay for Case 2 only after persistent low-speed confirmation.
        Before the confirmation threshold is reached, the robot simply keeps its
        current low-speed/zero-speed behavior and waits for more evidence.
        """
        if not self._low_speed_relay_ready(
            velocity=observed_velocity,
            dangerous_id=dangerous_id,
            critical_agents=critical_agents,
            failed_ids=failed_ids,
            agents=agents,
            env=env,
        ):
            return False

        failed_neighbor = agents[dangerous_id]
        if np.linalg.norm(desired_dir) > 1e-9:
            request_dir = desired_dir / np.linalg.norm(desired_dir)
        else:
            request_dir = failed_neighbor.pos - self.pos
            if np.linalg.norm(request_dir) > 1e-9:
                request_dir = request_dir / np.linalg.norm(request_dir)
            else:
                request_dir = np.array([1.0, 0.0], dtype=float)

        request_step = max(
            self.LOW_SPEED_RELAY_THRESHOLD,
            min(self.v_max, 0.25 * self.sensing_range / max(self.timestep, 1e-9)),
        )
        request_next_pos = self.pos + request_dir * request_step * self.timestep

        requested = self.request_relay_for_failed_link(
            next_pos=request_next_pos,
            failed_neighbor=failed_neighbor,
            d=d,
            agents=agents,
            env=env,
            force_confirm=True,
        )

        if requested:
            self._reset_low_speed_relay_memory()

        return requested

    def _find_recovery_motion(self, desired_dir, critical_agents, agents, env, d, normal_v=None):
        """
        Recovery direction search with normal speed.

        This still tries directions that can pull the robot away from a bad
        gateway/link geometry, but it no longer chooses the largest feasible
        speed by binary search. Every candidate direction is tested using the
        normal/original speed.
        """
        critical_agents = self._unique_ids(critical_agents)
        if len(critical_agents) == 0:
            return 0.0

        if normal_v is None:
            normal_v = self._normal_connectivity_speed(critical_agents, agents, env)
        normal_v = float(np.clip(normal_v, 0.0, self.v_max))
        if normal_v <= 1e-12:
            return 0.0

        candidate_dirs = []

        if np.linalg.norm(desired_dir) > 1e-9:
            candidate_dirs.append(desired_dir / np.linalg.norm(desired_dir))

        pull_dirs = []
        for critical_id in critical_agents:
            neighbor = agents[critical_id]
            vec = neighbor.pos - self.pos
            dist = np.linalg.norm(vec)
            if dist < 1e-9:
                continue

            eps = self.sensing_range - dist
            unit_vec = vec / dist
            candidate_dirs.append(unit_vec)

            if eps < self.EPS_FREEZE_MARGIN:
                pull_dirs.append(unit_vec)

        if len(pull_dirs) > 0:
            mean_dir = np.sum(pull_dirs, axis=0)
            if np.linalg.norm(mean_dir) > 1e-9:
                candidate_dirs.insert(0, mean_dir / np.linalg.norm(mean_dir))

        for th in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            candidate_dirs.append(np.array([np.cos(th), np.sin(th)], dtype=float))

        best_dir = None
        best_score = -float("inf")

        for direction in candidate_dirs:
            norm_dir = np.linalg.norm(direction)
            if norm_dir < 1e-9:
                continue
            direction = direction / norm_dir

            v_try, _, next_pos = self._check_direction_with_normal_speed(
                direction=direction,
                critical_agents=critical_agents,
                agents=agents,
                env=env,
                d=d,
                normal_v=normal_v,
            )

            if v_try <= 1e-12:
                continue

            align = 0.0
            if np.linalg.norm(desired_dir) > 1e-9:
                align = float(np.dot(direction, desired_dir / np.linalg.norm(desired_dir)))

            min_margin = self._min_future_margin_to_critical_agents(
                next_pos=next_pos,
                critical_agents=critical_agents,
                agents=agents,
                env=env,
                d=d,
            )
            normalized_margin = min_margin / max(self.sensing_range, 1e-9)

            # Since speed is fixed to the normal speed, choose the safest and
            # most goal-consistent direction rather than the fastest one.
            score = 3.0 * normalized_margin + 0.5 * align

            if score > best_score:
                best_score = score
                best_dir = direction

        if best_dir is None:
            return 0.0

        step_len = max(normal_v * self.timestep, self.tolerance * 2)
        self.goal = self.pos + best_dir * step_len
        return normal_v

    def mobility_constraint(self, critical_agents, agents, env, all_critical_agents=None):
        """
        Connectivity-aware speed selection with normal/original speed.

        Pipeline:
            1. Try moving toward the Lloyd goal with the normal connectivity
               speed, not the largest safe speed.
            2. Do not switch to another critical agent; keep the post-topology
               required links as the only active connectivity constraints.
            3. Case 1: if future connectivity is false, scan reachable points
               inside the normal-speed step and select a safe point that
               preserves the failed pair and all other critical links.
            4. Try recovery directions, still using the same normal speed.
            5. Case 2: if the normal usable velocity is below 1e-2 for about
               5-7 consecutive steps, and the link is dangerous, request relay.
        """
        if all_critical_agents is None:
            all_critical_agents = critical_agents

        critical_agents = self._unique_ids(critical_agents)
        all_critical_agents = self._unique_ids(all_critical_agents)
        # Only keep links that survived topology/remove_redundancy.
        # all_critical_agents is preserved for compatibility but is not merged
        # back into the active constraints.
        required_critical_agents = list(critical_agents)

        if len(critical_agents) == 0:
            self._reset_low_speed_relay_memory()
            return self._normal_connectivity_speed_from_eps(self.eps)

        self.non_redundant_agents = critical_agents

        epsi = []
        for critical_id in critical_agents:
            neighbor = agents[critical_id]
            distance = np.linalg.norm(self.pos - neighbor.pos)
            if distance >= self.sensing_range:
                continue
            if ray_intersects_aabb(self.pos, neighbor.pos, env.obstacles):
                continue
            epsi.append(self.sensing_range - distance)

        if len(epsi) == 0:
            self._reset_low_speed_relay_memory()
            return self._normal_connectivity_speed_from_eps(self.eps)
            # return 0.0

        min_eps_real = max(min(epsi), 1e-6)
        d = min_eps_real * self.timestep / 2
        normal_v = self._normal_connectivity_speed_from_eps(min_eps_real)

        desired_vec = self.goal - self.pos
        norm_desired = np.linalg.norm(desired_vec)
        if norm_desired < 1e-9:
            return 0.0

        desired_dir = desired_vec / norm_desired
        observed_small_v = 0.0

        # 1) Normal case: test the original/normal velocity only. Do not search
        # for the largest feasible velocity.
        desired_v, failed_ids, _ = self._check_direction_with_normal_speed(
            direction=desired_dir,
            critical_agents=critical_agents,
            agents=agents,
            env=env,
            d=d,
            normal_v=normal_v,
        )

        dangerous_id = self._select_most_dangerous_link(
            failed_ids=failed_ids,
            critical_agents=required_critical_agents,
            agents=agents,
        )

        if desired_v > 0.0:
            if desired_v >= self.LOW_SPEED_RELAY_THRESHOLD:
                self._reset_low_speed_relay_memory()
                return desired_v

            if self._request_relay_after_low_speed_confirmation(
                desired_dir=desired_dir,
                dangerous_id=dangerous_id,
                failed_ids=failed_ids,
                critical_agents=required_critical_agents,
                observed_velocity=desired_v,
                agents=agents,
                env=env,
                d=d,
            ):
                return 0.0
            return desired_v

        
        # 3) Case 1: future connectivity is false. Scan inside the normal-speed
        # reachable step, not inside a max-speed step.
        if len(failed_ids) > 0:
            scanned_v = self._find_safe_scanned_motion(
                desired_dir=desired_dir,
                critical_agents=required_critical_agents,
                agents=agents,
                env=env,
                d=d,
                failed_ids=failed_ids,
                normal_v=normal_v,
            )
            observed_small_v = max(observed_small_v, scanned_v)

            if scanned_v > 1e-12:
                self.non_redundant_agents = required_critical_agents
                if scanned_v >= self.LOW_SPEED_RELAY_THRESHOLD:
                    self._reset_low_speed_relay_memory()
                    return scanned_v

                if self._request_relay_after_low_speed_confirmation(
                    desired_dir=desired_dir,
                    dangerous_id=dangerous_id,
                    failed_ids=failed_ids,
                    critical_agents=required_critical_agents,
                    observed_velocity=scanned_v,
                    agents=agents,
                    env=env,
                    d=d,
                ):
                    return 0.0
                return scanned_v

        # 4) Recovery direction search, but still with normal speed.
        recovery_v = self._find_recovery_motion(
            desired_dir=desired_dir,
            critical_agents=required_critical_agents,
            agents=agents,
            env=env,
            d=d,
            normal_v=normal_v,
        )
        observed_small_v = max(observed_small_v, recovery_v)

        if recovery_v > 1e-12:
            self.non_redundant_agents = required_critical_agents
            if recovery_v >= self.LOW_SPEED_RELAY_THRESHOLD:
                self._reset_low_speed_relay_memory()
                return recovery_v

            if self._request_relay_after_low_speed_confirmation(
                desired_dir=desired_dir,
                dangerous_id=dangerous_id,
                failed_ids=failed_ids,
                critical_agents=required_critical_agents,
                observed_velocity=recovery_v,
                agents=agents,
                env=env,
                d=d,
            ):
                return 0.0
            return recovery_v

        # 5) Case 2: velocity is still too small or no safe normal-speed move
        # exists. Count consecutive low-speed frames before requesting relay.
        dangerous_id = self._select_most_dangerous_link(
            failed_ids=failed_ids,
            critical_agents=required_critical_agents,
            agents=agents,
        )

        self._request_relay_after_low_speed_confirmation(
            desired_dir=desired_dir,
            dangerous_id=dangerous_id,
            failed_ids=failed_ids,
            critical_agents=required_critical_agents,
            observed_velocity=observed_small_v,
            agents=agents,
            env=env,
            d=d,
        )

        return 0.0

    def angle_to_goal(self, neighbor_pos):
        v_des = self.goal - self.pos
        v_rel = neighbor_pos - self.pos
        mv = np.linalg.norm(v_des)
        mr = np.linalg.norm(v_rel)
        if mv < 1e-9 or mr < 1e-9:
            return np.pi
        cosang = np.clip(np.dot(v_des, v_rel) / (mv * mr), -1.0, 1.0)
        return np.arccos(cosang)

    def get_triangle_topologies(self, critical_agents, agents, env):
        n = len(critical_agents)
        if n <= 1:
            return []

        crit = np.asarray(critical_agents, dtype=int)
        crit_positions = np.array([agents[i].pos for i in crit])
        rel = crit_positions - self.pos

        thetas = np.arctan2(rel[:, 1], rel[:, 0])
        sorted_idx = np.argsort(thetas)
        crit_sorted = crit[sorted_idx]
        crit_pos_sorted = crit_positions[sorted_idx]

        diffs = crit_pos_sorted[1:] - crit_pos_sorted[:-1]
        dists = np.linalg.norm(diffs, axis=1)

        topos = []
        for m in range(n):
            j = crit_sorted[m]
            k = crit_sorted[(m + 1) % n]

            if m < n - 1:
                d = dists[m]
            else:
                d = np.linalg.norm(crit_pos_sorted[-1] - crit_pos_sorted[0])

            if d < self.sensing_range:
                if not ray_intersects_aabb(agents[j].pos, agents[k].pos, env.obstacles):
                    topos.append([j, k])

        return topos

    def find_best_connectivity_in_a_topology(self, topo, agents):
        best_neighbor_id = -1
        desired_velocity_vector = self.goal - self.pos
        min_angle = np.pi * 2

        for neighbor_id in topo:
            neighbor = agents[neighbor_id]
            relative_position_vector = neighbor.pos - self.pos
            dot_product = np.dot(desired_velocity_vector, relative_position_vector)
            mag_velocity = np.linalg.norm(desired_velocity_vector)
            mag_relative_pos = np.linalg.norm(relative_position_vector)
            if mag_relative_pos < 1e-6:
                continue

            if mag_velocity > 1e-6 and mag_relative_pos > 1e-6:
                angle = np.arccos(
                    np.clip(dot_product / (mag_velocity * mag_relative_pos), -1, 1)
                )
                if angle < min_angle:
                    min_angle = angle
                    best_neighbor_id = neighbor_id
        return best_neighbor_id

    def remove_redundancy(self, topos, agents):
        new_critical_agents = []

        if len(topos) == 0:
            return []

        for topo in topos:
            best = self.find_best_connectivity_in_a_topology(topo, agents)
            if best != -1:
                new_critical_agents.append(int(best))

        seen = set()
        out = []
        for x in new_critical_agents:
            if x not in seen:
                seen.add(x)
                out.append(x)

        final = self.find_best_connectivity_in_a_topology(out, agents)
        if final != -1:
            return [final]
        return out

    # ========== COVERAGE-AWARE HELPER (COMMENT LẠI) ==========
    # def find_coverage_improving_goal(self, agents, env):
    #     ...
    # ==========================================================

    def step(self, agents, env):
        super().step()

        if self.relay_request_cooldown > 0:
            self.relay_request_cooldown -= 1

        # ========== RELAY MODE ==========
        # Relay robot does NOT run Lloyd/Voronoi while assigned.
        # It follows relay_path waypoint-by-waypoint until reaching relay_point.
        if getattr(self, "is_relay_robot", False):
            if self.relay_point is not None:
                self.relay_assign_life += 1

                moved_dist = np.linalg.norm(self.pos - self.relay_prev_pos)
                self.relay_prev_pos = np.copy(self.pos)
                if moved_dist < 1e-4:
                    self.relay_stuck_counter += 1
                else:
                    self.relay_stuck_counter = 0

                if not self.relay_ready:
                    if (
                        self.relay_stuck_counter >= self.RELAY_STUCK_LIMIT
                        or self.relay_assign_life >= self.RELAY_ASSIGN_TIMEOUT
                    ):
                        self.release_relay()
                        self.stop()
                        return

                if len(getattr(self, "relay_path", [])) > 0:
                    if self.relay_path_index >= len(self.relay_path):
                        self.goal = self.relay_point
                    else:
                        self.goal = self.relay_path[self.relay_path_index]
                        if np.linalg.norm(self.pos - self.goal) <= self.tolerance:
                            self.relay_path_index += 1
                            if self.relay_path_index < len(self.relay_path):
                                self.goal = self.relay_path[self.relay_path_index]
                            else:
                                self.goal = self.relay_point
                else:
                    self.goal = self.relay_point

                if np.linalg.norm(self.pos - self.relay_point) <= self.tolerance:
                    self.relay_ready = True
                    self.relay_life += 1

                    if self.should_release_relay(agents, env):
                        self.release_relay()

                    self.stop()
                    return

                self.move_to_goal(
                    self.goal,
                    agents,
                    env.obstacles,
                    desired_v=self.v_max,
                )
                return
        # ================================

        # ========== WAIT FOR PENDING RELAY ==========
        # If this robot is one endpoint of a failed link and a relay has already
        # been assigned but has not reached relay_point yet, hold position.
        # The endpoints do NOT run Lloyd, recovery motion, or relay request again.
        # They only continue toward Lloyd goal after relay_ready=True.
        if self.is_endpoint_of_pending_relay(agents):
            self.stop()
            return
        # ============================================

        # ========== LOCAL MINIMA DETECTION (COMMENT LẠI) ==========
        # moved_dist = np.linalg.norm(self.pos - self.prev_pos)
        # self.prev_pos = np.copy(self.pos)
        # if moved_dist < 1e-4:
        #     self.stuck_counter += 1
        # else:
        #     self.stuck_counter = 0
        # ==========================================================

        # --- CVT Goal if no current goal ---
        if self.goal is None or self.terminated(self.goal):
            self.goal = lloyd(self, agents, env)

        # ========== LOCAL MINIMA ESCAPE (COMMENT LẠI) ==========
        # if self.stuck_counter > self.STUCK_THRESHOLD:
        #     ...
        # ========================================================

        # --- Standard connectivity-aware movement ---
        critical_agents = self.get_critical_agents(agents, env)
        topos = self.get_triangle_topologies(critical_agents, agents, env)

        if len(topos) == 0:
            new_critical_agents = critical_agents
        else:
            new_critical_agents = self.remove_redundancy(topos, agents)
            if len(new_critical_agents) == 0:
                new_critical_agents = critical_agents

        desired_v = self.mobility_constraint(
            new_critical_agents,
            agents,
            env,
            all_critical_agents=critical_agents,
        )

        # if desired_v < 1e-5:
        #     self.stop()
        # else:
        #     self.move_to_goal(
        #         self.goal,
        #         agents,
        #         env.obstacles,
        #         desired_v=desired_v,
        #     )
        goal_dist = np.linalg.norm(self.goal - self.pos)

        # Chỉ dừng khi đã tới goal thật sự.
        if goal_dist <= max(self.tolerance, 1e-6):
            self.stop()
            return

        # Nếu còn vận tốc dương, dù rất nhỏ, vẫn cho robot di chuyển.
        # Relay sẽ được kiểm tra trong mobility_constraint() bằng LOW_SPEED_RELAY_THRESHOLD.
        if desired_v > 0.0:
            self.move_to_goal(
                self.goal,
                agents,
                env.obstacles,
                desired_v=desired_v,
            )
            return

        # Nếu desired_v = 0 mà chưa tới goal:
        # không coi là "đã dừng do tới goal".
        # mobility_constraint() ở trên đã kiểm tra điểm an toàn và relay rồi.
        # Frame này không có bước đi hợp lệ, nên giữ vận tốc 0 để tránh dùng vận tốc cũ.
        self.vel = np.zeros(2, dtype=float)
        self.speed = 0.0

    
    def check_future_connectivity(self, next_pos, neighbor, d, env):
        """
        Check direct future connectivity only. Relay is handled outside this
        function in mobility_constraint().

        Both agents move during one timestep, so the neighbor is checked at its
        estimated future position instead of assuming it stays fixed.
        """
        neighbor_vel = getattr(neighbor, "vel", np.zeros(2, dtype=float))
        # neighbor_vel = self.v_max * (self.eps / (2 * self.timestep))
        neighbor_future = neighbor.pos + neighbor_vel * self.timestep

        v_ij = next_pos - neighbor_future
        norm_v = np.linalg.norm(v_ij)
        if norm_v < 1e-9:
            return False

        u_ij = v_ij / norm_v
        u_perp = np.array([-u_ij[1], u_ij[0]])

        j1 = neighbor_future + d * u_perp
        j2 = neighbor_future - d * u_perp

        worst_cases = [j1, j2]

        for wpos in worst_cases:
            dist = np.linalg.norm(next_pos - wpos)
            if dist >= self.sensing_range:
                return False
            if ray_intersects_aabb(next_pos, wpos, env.obstacles):
                return False
        return True