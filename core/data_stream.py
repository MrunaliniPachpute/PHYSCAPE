from datetime import datetime, timezone

import pandas as pd

from core.data_loader import process_csi_file


class DatasetReplay:
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True) if frame is not None else pd.DataFrame()
        self.index = 0
        self.running = False
        self.processed_count = 0

    def start(self):
        self.running = self.index < len(self.frame)

    def pause(self):
        self.running = False

    def stop(self):
        self.running = False
        self.index = 0
        self.processed_count = 0

    def next(self):
        if not self.running or self.frame.empty:
            return None
        if self.index >= len(self.frame):
            self.running = False
            return None
        record = self.frame.iloc[self.index].to_dict()
        prefetched_features = record.pop("_prefetched_features", None)
        if isinstance(prefetched_features, dict):
            record.update(prefetched_features)
        elif record.get("csi_path"):
            record.update(process_csi_file(record["csi_path"]))
        record.pop("csi_path", None)
        timestamp = record.get("timestamp")
        if timestamp is None or pd.isna(timestamp):
            record["timestamp"] = datetime.now(timezone.utc).isoformat()
            record["timestamp_type"] = "Replay receipt time"
        self.index += 1
        self.processed_count += 1
        if self.index >= len(self.frame):
            self.running = False
        return record
