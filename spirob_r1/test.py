import pandas as pd
import numpy as np

# Load your points
df = pd.read_csv("reachable_points.csv")

# 1. Calculate distance from neutral (assuming neutral is approx [0, 0, 0.05])
neutral_pose = np.array([0.0, 0.0, 0.05]) 
df['dist_from_neutral'] = np.linalg.norm(df[['x', 'y', 'z']] - neutral_pose, axis=1)

# 2. Check the current sorting (by Z)
print("--- Current Top 5 (Curriculum Start) ---")
print(df.sort_values(by='z').head())

print("\n--- Current Bottom 5 (Curriculum End) ---")
print(df.sort_values(by='z').tail())