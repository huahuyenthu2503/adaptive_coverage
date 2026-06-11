import os
import sys
import numpy as np
import time
sys.path.insert(0, r"C:\Users\minhk\Downloads\adaptive_coverage-20260417T142404Z-3-001-20260423T154955Z-3-001\adaptive_coverage-20260417T142404Z-3-001\adaptive_coverage\src")

from adaptive_coverage.simulator.renderer import Renderer
from adaptive_coverage.environment.environment import Environment
import imageio

def resize_frame_to_even(frame):
    """Resize frame to ensure dimensions are even (required by x264 encoder)."""
    h, w = frame.shape[:2]
    new_h = h if h % 2 == 0 else h - 1
    new_w = w if w % 2 == 0 else w - 1
    if new_h != h or new_w != w:
        return frame[:new_h, :new_w]
    return frame

def render_video():
    results_dir = r"C:\Users\minhk\Downloads\adaptive_coverage-20260417T142404Z-3-001-20260423T154955Z-3-001\adaptive_coverage-20260417T142404Z-3-001\adaptive_coverage\results\voronoi\env6\40_agents\run2"
    trajectories_filepath = os.path.join(results_dir, "swarm_data.npy")
    output_video = os.path.join(results_dir, "running_video_no_wall_lines.mp4")

    # env6 configuration
    env = Environment(
        area_width=40,
        area_height=20,
        vertices=[
            [0, 0], [40, 0], [40, 20], [0, 20]
        ],
        obstacles=[
            [8, 7, 6, 1],
            [8, 0, 1, 7],
            [20, 7, 7, 1],
            [22, 0, 1, 7],
            [33, 7, 10, 1],
            [8, 11, 5, 1],
            [8, 11, 1, 9],
            [18, 11, 12, 1],
            [25, 11, 1, 9],
            [35, 11, 5, 1],
        ],
        offset=1
    )

    # Load trajectories to get number of agents and timesteps
    data = np.load(trajectories_filepath)
    num_agents, num_timesteps, _ = data.shape
    print(f"Loaded data: {num_agents} agents, {num_timesteps} timesteps")

    renderer = Renderer(
        env=env,
        agent_size=0.2,
        critical_ratio=0.75,
        sensing_range=5.0,
        screen_size=(1600, 912),
        trajectories_filepath=trajectories_filepath,
        result_manager=None,
        log_manager=None,
        controller="voronoi",
        linewidth=1,
        show_sensing_range=True,
        show_connections=False,
        show_trajectories=False,
        save_video=False,
        res_dir=results_dir,
    )

    # Load data into renderer
    renderer.load_data()
    
    # Collect all frames first, then write video
    print(f"[INFO] Rendering frames...")
    start_time = time.time()
    
    frames = []
    for t in range(renderer.num_timesteps):
        renderer.current_timestep = t
        frame = renderer.render_frame()
        frame = resize_frame_to_even(frame)
        frames.append(frame)
        
        if t % 100 == 0:
            elapsed = time.time() - start_time
            print(f"Frame {t}/{renderer.num_timesteps} ({t*100/renderer.num_timesteps:.1f}%) - Elapsed: {elapsed:.1f}s")
    
    render_time = time.time() - start_time
    print(f"[INFO] Rendering completed in {render_time:.1f}s")
    print(f"[INFO] Writing video to: {output_video}")
    
    # Write video using imageio
    imageio.mimwrite(output_video, frames, fps=30, macro_block_size=1)
    
    total_time = time.time() - start_time
    print(f"[INFO] Video saved to: {output_video}")
    print(f"[INFO] Total time: {total_time:.1f}s")

if __name__ == "__main__":
    render_video()
