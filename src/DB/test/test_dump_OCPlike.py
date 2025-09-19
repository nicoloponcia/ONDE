import sqlite3
import h5py
import numpy as np
import yaml
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv('config.env')

# External HDD path
BASE_PATH = os.getenv("DB_BASE_PATH")
os.makedirs(BASE_PATH, exist_ok=True)

DB_PATH = os.path.join(BASE_PATH, "test.db")

# -----------------------------
# Step 1: Create SQLite database
# -----------------------------
conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS simulations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_name TEXT,
    date TEXT,
    description TEXT,
    hdf5_path TEXT,
    vehicle_params TEXT -- store vehicle params YAML as JSON string
)
""")
conn.commit()

# -----------------------------
# Step 2: Load vehicle parameters from YAML
# -----------------------------
yaml_path = os.path.join(BASE_PATH, "vehicle.yaml")

# Example YAML file (write if missing)
if not os.path.exists(yaml_path):
    sample_vehicle_params = {
        "mass": 1200.0,
        "wheelbase": 2.6,
        "engine": {"power": 250, "torque": 320},
        "tires": {"type": "slick", "diameter": 0.66}
    }
    with open(yaml_path, "w") as f:
        yaml.dump(sample_vehicle_params, f)

with open(yaml_path, "r") as f:
    vehicle_params = yaml.safe_load(f)

# -----------------------------
# Step 3: Generate fake simulation data
# -----------------------------
time = np.linspace(0, 10, 501)
speed = 50 + 10 * np.sin(0.5 * time)         # length 501
steer = np.linspace(-0.1, 0.1, 200)          # length 200
forces = np.random.randn(3, 1000)            # 3 channels, 1000 samples

# -----------------------------
# Step 4: Save to HDF5
# -----------------------------
run_name = "run_002"
hdf5_path = os.path.join(BASE_PATH, f"{run_name}.h5")

with h5py.File(hdf5_path, "w") as f:
    f.create_dataset("time", data=time)
    f.create_dataset("speed", data=speed)
    f.create_dataset("steer", data=steer)
    f.create_dataset("forces", data=forces)

    # add attributes (extra metadata inside HDF5)
    f.attrs["source"] = "CasADi"
    f.attrs["note"] = "Test simulation with different vector lengths"

# -----------------------------
# Step 5: Store metadata in SQLite
# -----------------------------
# if exist update, else insert
if cur.execute("SELECT id FROM simulations WHERE run_name=?", (run_name,)).fetchone():
    cur.execute("""
    UPDATE simulations
    SET date=?, description=?, hdf5_path=?, vehicle_params=?
    WHERE run_name=?
    """, (
        datetime.now().isoformat(),
        "First test run with CasADi model",
        hdf5_path,
        yaml.dump(vehicle_params),  # store as YAML string
        run_name
    ))
else:
    cur.execute("""
    INSERT INTO simulations (run_name, date, description, hdf5_path, vehicle_params)
    VALUES (?, ?, ?, ?, ?)
    """, (
        run_name,
    datetime.now().isoformat(),
    "First test run with CasADi model",
    hdf5_path,
    yaml.dump(vehicle_params)  # store as YAML string
))
conn.commit()

# -----------------------------
# Step 6: Query + Reload Example
# -----------------------------
# cur.execute("SELECT run_name, hdf5_path, vehicle_params FROM simulations")
cur.execute("SELECT * FROM simulations WHERE run_name=?", (run_name,))
rows = cur.fetchall()
for row in rows:
    print("id:", row[0])
    print("Run:", row[1])
    print("Date:", row[2])
    print("Description:", row[3])
    print("File:", row[4])
    print("Vehicle params:", yaml.safe_load(row[5]))

    # Load HDF5
    with h5py.File(row[4], "r") as f:
        speed_data = f["speed"][:]
        print("Speed shape:", speed_data.shape)

conn.close()
