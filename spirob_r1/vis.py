import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

# 1. Load the data
if not os.path.exists("reachable_points.csv"):
    print("Error: reachable_points.csv not found! Run the generator script first.")
else:
    df = pd.read_csv("reachable_points.csv")

    # 2. Setup the 3D Plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 3. Plot the points
    # We use 'c' to color by height (Z) so you can see the depth better
    scatter = ax.scatter(df['x'], df['y'], df['z'], 
                         c=df['z'], cmap='viridis', s=2, alpha=0.6)

    # 4. Labels and formatting
    ax.set_title("Continuum Robot Reachable Workspace\n(Motor Range -5 to -4)", fontsize=14)
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_zlabel("Z (meters)")
    
    # Add a color bar to show height
    fig.colorbar(scatter, ax=ax, label='Z Height')

    print("Opening plot... You can rotate the view with your mouse.")
    plt.show()