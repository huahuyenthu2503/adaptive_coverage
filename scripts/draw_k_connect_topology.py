import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import os
from shapely.geometry import Point

# Coordinates of robots
pos_i = np.array([0.0, 0.3])
pos_j = np.array([-0.75, -0.6])
pos_k = np.array([0.75, -0.6])

# Parameters
r_free = 0.9       # Free region radius (light gray)
r_important = 1.3  # Important region radius (dark gray)
arrow_len = 0.25

# Figure setup
fig, ax = plt.subplots(figsize=(7, 7))
ax.set_aspect('equal')
ax.axis('off')

# Function to draw robot with zones


def draw_robot(ax, pos, label, sensing_range=True):
    if sensing_range:
        # Important zone (dark gray)
        ax.add_patch(Circle(pos, r_important, facecolor='gray',
                            edgecolor='black', alpha=0.5, zorder=0))
        # Free zone (light gray)
        ax.add_patch(Circle(pos, r_free, facecolor='lightgray',
                            edgecolor='black', alpha=0.5, zorder=1))
    # Robot body
    ax.add_patch(Circle(pos, 0.1, facecolor='red',
                        edgecolor='blue', linewidth=2, zorder=3))
    ax.text(pos[0], pos[1] + 0.2, label, fontsize=11, ha='center', va='bottom')


# Draw robots
draw_robot(ax, pos_i, 'i', False)
draw_robot(ax, pos_j, 'j')
draw_robot(ax, pos_k, 'k')

# === Highlight intersection between important zones of j and k ===
circle_j = Point(pos_j).buffer(r_important)
circle_k = Point(pos_k).buffer(r_important)
intersection = circle_j.intersection(circle_k)

if not intersection.is_empty:
    x, y = intersection.exterior.xy
    ax.fill(x, y, color='green', alpha=0.4, zorder=2, label='Intersection')

# Connections (solid lines from i to j and i to k)
for a, b in [(pos_i, pos_j), (pos_i, pos_k)]:
    ax.plot([a[0], b[0]], [a[1], b[1]], color='blue', linewidth=1.5, zorder=3)

# === 3-segment dashed polyline (bottom connection between j and k) ===
bottom_y = -1.1  # depth of the bottom
offset_x = 0.4   # how far inwards the angled lines bend

p1 = pos_j  # start from j
p2 = np.array([pos_j[0] + offset_x, bottom_y])  # left bottom corner
p3 = np.array([pos_k[0] - offset_x, bottom_y])  # right bottom corner
p4 = pos_k  # end at k

x_coords = [p1[0], p2[0], p3[0], p4[0]]
y_coords = [p1[1], p2[1], p3[1], p4[1]]
ax.plot(x_coords, y_coords, color='blue', linewidth=1.5,
        linestyle='--', zorder=3)

# Label below the bottom segment
mid_bottom = (p2 + p3) / 2
ax.text(mid_bottom[0], mid_bottom[1] - 0.1, r'$I_{jk} \neq \emptyset$',
        fontsize=11, ha='center', va='top')

# Velocity vector of robot i
vi_dir = np.array([1.0, 0.4])
vi_dir = vi_dir / np.linalg.norm(vi_dir)
arrow_end = pos_i + arrow_len * vi_dir
ax.arrow(pos_i[0], pos_i[1], arrow_len * vi_dir[0], arrow_len * vi_dir[1],
         head_width=0.08, head_length=0.12, fc='blue', ec='blue', zorder=4)
ax.text(arrow_end[0] + 0.05, arrow_end[1] + 0.05,
        r'$\vec{v_i}$', color='blue', fontsize=12)

# Destination d_i
d_i = vi_dir / 1.5 + pos_i
ax.add_patch(Circle(d_i, 0.03, color='blue', zorder=5))
ax.text(d_i[0] + 0.1, d_i[1], r'$d_i$', color='blue', fontsize=12)

# View limits
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-2, 1)

# Save and show
save_dir = "results/figures"
os.makedirs(save_dir, exist_ok=True)
plt.savefig(os.path.join(save_dir, "k_connect_topo.png"))
plt.show()
