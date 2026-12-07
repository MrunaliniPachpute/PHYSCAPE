import sqlite3
import pandas as pd
from pathlib import Path
from database.schema import SCHEMA


class DatabaseManager:
    def __init__(self, path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self):
        return sqlite3.connect(self.path)

    def initialize(self):
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    def insert_readings(self, frame):
        if frame is None or frame.empty:
            return
        columns = [
            "timestamp", "node_id", "zone_id", "wifi_band", "amplitude_mean",
            "amplitude_variance", "phase_variance", "spectral_entropy", "rssi",
            "occupancy_count_if_available", "occupancy_class_if_available", "data_source"
        ]
        available = [c for c in columns if c in frame.columns]
        frame[available].to_sql("readings", self.connect(), if_exists="append", index=False)

    def add_prediction(self, timestamp, node_id, zone_id, predicted_class, confidence, source):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO predictions(timestamp,node_id,zone_id,predicted_class,confidence,data_source) VALUES(?,?,?,?,?,?)",
                (timestamp, node_id, zone_id, predicted_class, confidence, source),
            )

    def add_recommendations(self, rows):
        if not rows:
            return
        with self.connect() as conn:
            conn.executemany(
                "INSERT INTO recommendations(generated_at,title,zone,priority,reason,measurement,action,status) VALUES(?,?,?,?,?,?,?,?)",
                [(r["generated_at"], r["title"], r["zone"], r["priority"], r["reason"], r["measurement"], r["action"], r["status"]) for r in rows],
            )

    def readings(self, limit=500):
        with self.connect() as conn:
            return pd.read_sql_query("SELECT * FROM readings ORDER BY id DESC LIMIT ?", conn, params=(limit,))
