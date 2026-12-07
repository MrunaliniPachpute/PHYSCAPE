SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    node_id TEXT,
    zone_id TEXT,
    wifi_band TEXT,
    amplitude_mean REAL,
    amplitude_variance REAL,
    phase_variance REAL,
    spectral_entropy REAL,
    rssi REAL,
    occupancy_count_if_available INTEGER,
    occupancy_class_if_available TEXT,
    data_source TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    node_id TEXT,
    zone_id TEXT,
    predicted_class TEXT,
    confidence REAL,
    data_source TEXT
);
CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    generated_at TEXT,
    title TEXT,
    zone TEXT,
    priority TEXT,
    reason TEXT,
    measurement TEXT,
    action TEXT,
    status TEXT
);
CREATE TABLE IF NOT EXISTS system_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    event_type TEXT,
    message TEXT
);
CREATE TABLE IF NOT EXISTS zone_configs (
    zone_id TEXT PRIMARY KEY,
    capacity INTEGER,
    zone_type TEXT
);
"""
