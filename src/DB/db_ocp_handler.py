import sqlite3
import h5py
import numpy as np
import yaml
import os
from datetime import datetime
from dotenv import load_dotenv
import json


load_dotenv('config.env')


class db_ocp:
    
    def __init__(self):
        # External HDD path
        self.db_path = os.path.join(os.getenv("DB_BASE_PATH"), "ocp")
        self.db_file = os.path.join(self.db_path, "ocp.db")
        
    
    def _connect(self):
        return sqlite3.connect(self.db_file)

    def __create_table__(self):
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("""
            CREATE TABLE IF NOT EXISTS sims (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                car TEXT,
                track TEXT,
                model TEXT,
                date TEXT,
                converged INTEGER,
                lap_time REAL,
                hdf5_path TEXT,
                car_data TEXT, -- store vehicle params YAML as JSON string
                config TEXT,
                scales TEXT
            )
            """)
            conn.commit()
            
            
    def send_sim(self,ocp,track):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT MAX(id) FROM sims")
            try:
                new_id = cursor.fetchone()[0] + 1
            except TypeError:
                new_id = 1

            # save output data to hdf5
            hdf5_path = os.path.join(self.db_path, f"ocp{new_id}_{track.name}_{ocp.car_name}_{ocp.config.dae.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.h5")
            with h5py.File(hdf5_path, "w") as f:
                self.save_dict_to_h5(f, ocp.sol)
            
            with open(ocp.car_path, "r") as f:
                car_data = yaml.safe_load(f)
            with open(ocp.config_path, "r") as f:
                config_data = yaml.safe_load(f)
            with open(ocp.scales_path, "r") as f:
                scales_data = yaml.safe_load(f)

            data_to_insert = (
                ocp.car_name,
                track.name,
                ocp.config.dae.model,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                ocp.converged,
                ocp.lap_time,
                hdf5_path,
                json.dumps(car_data),
                json.dumps(config_data),
                json.dumps(scales_data),
            )

            cursor.execute("""
            INSERT INTO sims (car, track, model, date, converged, lap_time, hdf5_path, car_data, config, scales)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, data_to_insert)
            conn.commit()
    
    
    def save_dict_to_h5(self,f, d, path="/"):
        for k, v in d.items():
            if isinstance(v, dict):
                grp = f.create_group(path + k)
                self.save_dict_to_h5(f, v, path + k + "/")
            else:
                f.create_dataset(path + k, data=v)
        return
    
    
    
    def inspect_db(self,b_ignore_jsons=True):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM sims")
            rows = cursor.fetchall()
            for row in rows:
                if b_ignore_jsons:
                    row = [col for col in row if not isinstance(col, str) or not col.startswith('{')]
                print(row)


    # def query_from_car_data(self):
    #     with self._connect() as conn:
    #         cursor = conn.cursor()
    #         cursor.execute("SELECT json_extract(car_data, '$.aero.CLA') FROM sims")
    #         rows = cursor.fetchall()
    #         for row in rows:
    #             print(row)



    def clear_table_and_files(self):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM sims")
            conn.commit()
        # delete all hdf5 files in db_path
        for file in os.listdir(self.db_path):
            if file.endswith(".h5"):
                os.remove(os.path.join(self.db_path, file))
        print("Cleared database and deleted all HDF5 files.")
        
        
    def delete_run_and_file(self,run_id):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT hdf5_path FROM sims WHERE id=?", (run_id,))
            row = cursor.fetchone()
            if row:
                hdf5_path = row[0]
                if os.path.exists(hdf5_path):
                    os.remove(hdf5_path)
                    print(f"Deleted file: {hdf5_path}")
                cursor.execute("DELETE FROM sims WHERE id=?", (run_id,))
                conn.commit()
                print(f"Deleted run with ID: {run_id} from database.")
            else:
                print(f"No run found with ID: {run_id}")



if __name__ == "__main__":
    db = db_ocp()
    # db.__create_table__()
    db.delete_run_and_file(1)
    db.inspect_db()
    
    
    
    
# NOTE ATTENTION NOTE
# UNCOMMENTING AND RUNNING THE FOLLOWING LINE WILL DELETE ALL DATA IN THE DATABASE AND ALL HDF5 FILES
# if __name__ == "__main__":
#     db = db_ocp()
#     db.clear_table_and_files()