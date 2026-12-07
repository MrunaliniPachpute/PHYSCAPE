from datetime import datetime, timezone

import pandas as pd


class DatasetReplay:
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True) if frame is not None else pd.DataFrame()
        self.index = 0
        self.running = False

    def start(self):
        self.running = True

    def pause(self):
        self.running = False

    def stop(self):
        self.running = False
        self.index = 0

    def next(self):
        if not self.running or self.frame.empty:
            return None
        record = self.frame.iloc[self.index].to_dict()
        self.index = (self.index + 1) % len(self.frame)
        timestamp = record.get("timestamp")
        if timestamp is None or pd.isna(timestamp):
            record["timestamp"] = datetime.now(timezone.utc).isoformat()
            record["timestamp_type"] = "Replay receipt time"
        return record
