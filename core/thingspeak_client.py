import os
import time
import requests
import pandas as pd


def fetch_latest(channel_id=None, api_key=None, results=100):
    channel_id = channel_id or os.getenv("THINGSPEAK_CHANNEL_ID")
    api_key = api_key or os.getenv("THINGSPEAK_READ_API_KEY")
    if not channel_id:
        return None, "ThingSpeak not configured - using selected local data source."
    params = {"results": min(results, 800)}
    if api_key:
        params["api_key"] = api_key
    url = f"https://api.thingspeak.com/channels/{channel_id}/feeds.json"
    last_error = None
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            feeds = response.json().get("feeds", [])
            frame = pd.DataFrame(feeds)
            records = []
            for _, row in frame.iterrows():
                records.append({
                    "timestamp": row.get("created_at"),
                    "node_id": f"ThingSpeak-{channel_id}",
                    "zone_id": None,
                    "wifi_band": None,
                    "amplitude_mean": pd.to_numeric(row.get("field1"), errors="coerce"),
                    "amplitude_variance": pd.to_numeric(row.get("field2"), errors="coerce"),
                    "phase_variance": pd.to_numeric(row.get("field3"), errors="coerce"),
                    "spectral_entropy": pd.to_numeric(row.get("field4"), errors="coerce"),
                    "rssi": pd.to_numeric(row.get("field5"), errors="coerce"),
                    "occupancy_count_if_available": None,
                    "occupancy_class_if_available": None,
                    "data_source": "ThingSpeak Ingestion",
                })
            return pd.DataFrame(records), None
        except Exception as exc:
            last_error = str(exc)
            time.sleep(0.5 * (attempt + 1))
    return None, f"ThingSpeak request failed: {last_error}"
