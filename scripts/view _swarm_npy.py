import numpy as np
import pandas as pd

# Đường dẫn file npy của bạn
file_npy = r"D:\adaptive_coverage(12)\adaptive_coverage\results\voronoi\env9\40_agents\run12\swarm_data.npy"

print("Đang đọc file .npy...")
data = np.load(file_npy)
print(f"Shape: {data.shape}")

n_agents, n_steps, n_features = data.shape

# Tên các cột
columns = ['agent', 'step', 'x', 'y', 'theta', 'goal_x', 'goal_y', 
           'dx', 'dy', 'speed', 'penalty_flag', 'next_x', 'next_y']

print("Đang chuyển đổi dữ liệu...")
rows = []
for agent in range(n_agents):
    for step in range(n_steps):
        rows.append([agent, step] + data[agent, step].tolist())

# Tạo DataFrame
df = pd.DataFrame(rows, columns=columns)

# Lưu thành Excel
excel_file = r"D:\adaptive_coverage(12)\adaptive_coverage\results\voronoi\env9\40_agents\run12\swarm_data.xlsx"
print("Đang lưu file Excel...")
df.to_excel(excel_file, index=False, engine='openpyxl')

print(f"\n Đã lưu thành công: {excel_file}")
print(f" Số dòng: {len(df):,}")