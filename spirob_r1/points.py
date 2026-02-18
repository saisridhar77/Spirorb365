import mujoco
import numpy as np
import pandas as pd

# Load your model
model = mujoco.MjModel.from_xml_path("spirob_physics_model.xml")
data = mujoco.MjData(model)
tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip_site")

reachable_points = []
num_samples = 2000 # Increase this for a denser map

print(f"Generating reachable points within ctrl range [-5, -4]...")

for _ in range(num_samples):
    mujoco.mj_resetData(model, data)
    
    # Sample random tension between -5 and -4 for all 3 motors
    random_ctrl = np.random.uniform(-5.0, -4.0, size=3)
    data.ctrl[:] = random_ctrl
    
    # Let physics settle so the tip reaches its natural position
    for _ in range(100):
        mujoco.mj_step(model, data)
    
    # Record the tip position
    tip_pos = data.site_xpos[tip_id].copy()
    reachable_points.append(tip_pos)

# Save to CSV
df = pd.DataFrame(reachable_points, columns=['x', 'y', 'z'])
df.to_csv("reachable_points.csv", index=False)
print(f"Saved {len(df)} points to reachable_points.csv")