"""
Script to regenerate video from existing simulation data.
Voronoi edges that pass through walls are removed; all other edges
are drawn exactly as in the original Voronoi diagram (no clipping).
"""
import os
import yaml
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adaptive_coverage.simulator.renderer import Renderer
from adaptive_coverage.environment.environment import Environment
from adaptive_coverage.utils.utils import get_args, ray_intersects_aabb


def render_with_wall_filtered_voronoi(results_dir: str, output_suffix="_wall_filtered", frame_skip=1):
    """
    Load configs.yaml from the given results directory and render the simulation.
    Voronoi edges that pass through walls are removed; all other edges
    are drawn exactly as in the original Voronoi diagram (no clipping).

    Args:
        results_dir: Path to the directory containing results (must include configs.yaml and swarm_data.npy)
        output_suffix: Suffix for the output video file (default: "_wall_filtered")
        frame_skip: Render every N frames to speed up video generation (default: 1)
    """
    configs_path = os.path.join(results_dir, "configs.yaml")
    if not os.path.exists(results_dir):
        raise FileNotFoundError(
            f"[ERROR] Result directory '{results_dir}' does not exist.")
    if not os.path.exists(configs_path):
        raise FileNotFoundError(
            f"[ERROR] No configs.yaml found in '{results_dir}'.")

    # Load configs
    with open(configs_path, "r") as f:
        configs: dict = yaml.load(f, Loader=yaml.FullLoader)

    # Update res_dir to current folder
    configs['res_dir'] = results_dir
    env_name = next(iter(configs["environment"]))

    # Create environment
    env = Environment(
        configs['environment'][env_name]['area_width'],
        configs['environment'][env_name]['area_height'],
        configs['environment'][env_name]['vertices'],
        configs['environment'][env_name]['obstacles'],
        offset=1
    )

    # Load trajectory data
    trajectories_path = os.path.join(results_dir, "swarm_data.npy")
    if not os.path.exists(trajectories_path):
        raise FileNotFoundError(f"[ERROR] swarm_data.npy not found in '{results_dir}'")
    
    trajectories_data = np.load(trajectories_path)
    num_agents, num_timesteps, _ = trajectories_data.shape
    print(f"[INFO] Data loaded: {num_agents} agents, {num_timesteps} timesteps")

    # Create output path for video with clipped edges
    output_video_name = f"running_video{output_suffix}.mp4"
    video_path = os.path.join(results_dir, output_video_name)

    # Create video writer
    import imageio
    fps = 30
    video_writer = imageio.get_writer(video_path, fps=fps)

    # Create figure for rendering
    screen_size = configs['simulation']['screen_size']
    fig, ax = plt.subplots(figsize=(screen_size[0]/200, screen_size[1]/200), dpi=100)
    ax.set_aspect('equal')
    ax.set_facecolor("white")

    # Compute bounds
    xs = [v[0] for v in env.vertices]
    ys = [v[1] for v in env.vertices]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    offset = max(configs['agents']['agent_size'], 1.0)
    ax.set_xlim(min_x - offset, max_x + offset)
    ax.set_ylim(min_y - offset, max_y + offset)
    ax.grid(True, linestyle="--", linewidth=1, alpha=0.4)
    ax.set_xticks(np.arange(0, max_x, 1))
    ax.set_yticks(np.arange(0, max_y + 1, 1))
    ax.axis('on')

    # Import wall-filtered voronoi function
    from adaptive_coverage.agents.cvt.lloyd import compute_voronoi_diagrams_with_wall_filter

    # Setup rendering parameters
    agent_size = configs['agents']['agent_size']
    sensing_range = configs['agents']['sensing_range']
    linewidth = configs['simulation']['linewidth']

    # Render frames
    print(f"[INFO] Rendering video with frame_skip={frame_skip}...")
    for t in range(0, num_timesteps, frame_skip):
        ax.clear()
        
        # Set axis properties again after clear
        ax.set_aspect('equal')
        ax.set_facecolor("white")
        ax.set_xlim(min_x - offset, max_x + offset)
        ax.set_ylim(min_y - offset, max_y + offset)
        ax.grid(True, linestyle="--", linewidth=1, alpha=0.4)
        ax.set_xticks(np.arange(0, max_x, 1))
        ax.set_yticks(np.arange(0, max_y + 1, 1))
        ax.axis('on')

        # Draw environment
        from matplotlib.patches import Polygon as MplPolygon, Rectangle, Circle, PathPatch
        from matplotlib.path import Path
        
        poly = MplPolygon(env.vertices, closed=True, edgecolor="black", facecolor="white")
        ax.add_patch(poly)

        # Draw obstacles
        for obs in env.obstacles:
            x, y, w, h = obs
            r = Rectangle((x, y), w, h, edgecolor="black", facecolor="black")
            ax.add_patch(r)

        # Draw agents and their sensing ranges
        for i in range(num_agents):
            pos = trajectories_data[i, t, :2]
            yaw = trajectories_data[i, t, 2]
            goal = trajectories_data[i, t, 3:5]
            penalty = trajectories_data[i, t, 8]

            # Draw agent
            color = "green" if penalty == 1 else "red"
            circ = Circle(pos, agent_size, color=color)
            ax.add_patch(circ)
            ax.text(pos[0] + agent_size, pos[1] - agent_size, str(i),
                    color="black", fontsize=6)

            # Draw goal
            goal_circ = Circle(goal, agent_size / 2, color='green')
            ax.add_patch(goal_circ)

            # Draw heading
            b = pos + 2 * agent_size * np.array([np.cos(yaw), np.sin(yaw)])
            ax.plot([pos[0], b[0]], [pos[1], b[1]], color="green", linewidth=linewidth)

            # Draw sensing range
            sensing_circ = Circle(pos, sensing_range, fill=False,
                                  edgecolor="blue", facecolor="blue", 
                                  linewidth=linewidth, alpha=0.3)
            env_path = Path(env.vertices)
            clip_patch = PathPatch(env_path, transform=ax.transData)
            sensing_circ.set_clip_path(clip_patch)
            ax.add_patch(sensing_circ)

        # Draw Voronoi edges (wall-filtered, no clipping)
        gen = trajectories_data[:, t, :2]
        vor = compute_voronoi_diagrams_with_wall_filter(gen, env)
        
        if hasattr(vor, 'wall_filtered_edges'):
            for start, end in vor.wall_filtered_edges:
                ax.plot([start[0], end[0]], [start[1], end[1]],
                        color="black", linewidth=linewidth)
        else:
            for region in vor.filtered_regions:
                pts = vor.vertices[region + [region[0]]]
                for i in range(len(pts) - 1):
                    a = pts[i]
                    b = pts[i + 1]
                    if not ray_intersects_aabb(a, b, env.obstacles):
                        ax.plot([a[0], b[0]], [a[1], b[1]],
                                color="black", linewidth=linewidth)

        # Draw title with timestep
        ax.set_title(f"Timestep: {t}/{num_timesteps-1}", fontsize=10)

        # Save frame
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.renderer.buffer_rgba())
        frame = buf[:, :, :3]
        video_writer.append_data(frame)

        if t % 100 == 0:
            print(f"[PROGRESS] Rendered frame {t}/{num_timesteps-1}")

    video_writer.close()
    plt.close(fig)
    print(f"[INFO] Video saved to: {video_path}")


def render_snapshot_with_wall_filter(results_dir: str):
    """
    Render a single frame with wall-filtered Voronoi edges (no clipping).
    Edges that pass through walls are removed; all other edges are drawn as-is.
    """
    configs_path = os.path.join(results_dir, "configs.yaml")
    if not os.path.exists(results_dir):
        raise FileNotFoundError(
            f"[ERROR] Result directory '{results_dir}' does not exist.")
    if not os.path.exists(configs_path):
        raise FileNotFoundError(
            f"[ERROR] No configs.yaml found in '{results_dir}'.")

    # Load configs
    with open(configs_path, "r") as f:
        configs: dict = yaml.load(f, Loader=yaml.FullLoader)

    configs['res_dir'] = results_dir
    env_name = next(iter(configs["environment"]))

    # Create environment
    env = Environment(
        configs['environment'][env_name]['area_width'],
        configs['environment'][env_name]['area_height'],
        configs['environment'][env_name]['vertices'],
        configs['environment'][env_name]['obstacles'],
        offset=1
    )

    # Load trajectory data to get number of timesteps
    trajectories_path = os.path.join(results_dir, "swarm_data.npy")
    if os.path.exists(trajectories_path):
        data = np.load(trajectories_path)
        num_agents, num_timesteps, _ = data.shape
        print(f"[INFO] Data loaded: {num_agents} agents, {num_timesteps} timesteps")
    else:
        raise FileNotFoundError(f"[ERROR] swarm_data.npy not found in '{results_dir}'")

    # Create Renderer
    class VideoPathManager:
        def __init__(self, res_dir, video_name):
            self.res_dir = res_dir
            self.video_path = os.path.join(res_dir, video_name)

    renderer = Renderer(
        screen_size=configs['simulation']['screen_size'],
        trajectories_filepath=trajectories_path,
        controller=configs['agents']['controller'],
        agent_size=configs['agents']['agent_size'],
        sensing_range=configs['agents']['sensing_range'],
        critical_ratio=configs['agents']['critical_ratio'],
        result_manager=None,
        log_manager=None,
        save_video=False,
        res_dir=results_dir,
        env=env,
        linewidth=configs['simulation']['linewidth'],
        show_connections=False,
        show_sensing_range=True,
        show_trajectories=False,
    )

    # Load trajectory data
    renderer.load_data()

    # Render final frame
    renderer.current_timestep = num_timesteps - 1
    print(f"[INFO] Rendering final frame at timestep {renderer.current_timestep}...")

    fig, ax = renderer.create_fig_and_ax()
    renderer.draw_environment(ax)

    # Draw agents and Voronoi
    for i in range(renderer.num_agents):
        pos = renderer.trajectories_data[i, renderer.current_timestep, :2]
        yaw = renderer.trajectories_data[i, renderer.current_timestep, 2]
        goal = renderer.trajectories_data[i, renderer.current_timestep, 3:5]
        penalty = renderer.trajectories_data[i, renderer.current_timestep, 8]

        renderer.draw_agent(ax, i, pos, goal, penalty)
        renderer.draw_heading(ax, pos, yaw)
        renderer.draw_sensing(ax, pos)

    # Draw Voronoi edges (wall-filtered, no clipping)
    gen = renderer.trajectories_data[:, renderer.current_timestep, :2]
    from adaptive_coverage.agents.cvt.lloyd import compute_voronoi_diagrams_with_wall_filter
    vor = compute_voronoi_diagrams_with_wall_filter(gen, renderer.env)
    renderer.draw_voronoi(ax, vor)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.renderer.buffer_rgba())
    frame = buf[:, :, :3]

    # Save the frame
    output_path = os.path.join(results_dir, "final_pos_clipped.png")
    plt.imsave(output_path, frame)
    print(f"[INFO] Frame saved to: {output_path}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render simulation from existing results. "
                    "Voronoi edges that pass through walls are removed; all other edges "
                    "are drawn exactly as in the original Voronoi diagram (no clipping).")
    parser.add_argument(
        "results_dir",
        type=str,
        help="Path to the directory containing results (must include configs.yaml)"
    )
    parser.add_argument(
        "--output_suffix",
        type=str,
        default="_wall_filtered",
        help="Suffix for the output video file (default: '_wall_filtered')"
    )
    parser.add_argument(
        "--snapshot_only",
        action="store_true",
        help="Only render a single snapshot frame instead of full video"
    )
    parser.add_argument(
        "--frame_skip",
        type=int,
        default=10,
        help="Render every N frames to speed up video (default: 10)"
    )
    args = parser.parse_args()

    if args.snapshot_only:
        render_snapshot_with_wall_filter(args.results_dir)
    else:
        render_with_wall_filtered_voronoi(args.results_dir, args.output_suffix, args.frame_skip)
