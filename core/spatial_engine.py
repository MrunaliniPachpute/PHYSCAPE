ZONES = [
    {
        "zone_id": "Entrance",
        "x": 0.0,
        "y": 0.0,
        "w": 5.0,
        "h": 3.0,
        "capacity": 12,
        "node_x": 4.0,
        "node_y": 0.9,
    },
    {
        "zone_id": "Lobby",
        "x": 0.0,
        "y": 3.0,
        "w": 10.0,
        "h": 9.0,
        "capacity": 25,
        "node_x": 8.5,
        "node_y": 4.1,
    },
    {
        "zone_id": "Corridor",
        "x": 10.0,
        "y": 3.0,
        "w": 4.0,
        "h": 3.0,
        "capacity": 15,
        "node_x": 13.35,
        "node_y": 4.8,
    },
    {
        "zone_id": "Conference Room",
        "x": 10.0,
        "y": 6.0,
        "w": 8.0,
        "h": 6.0,
        "capacity": 40,
        "node_x": 16.4,
        "node_y": 10.8,
    },
]

DEMO_ZONE_READINGS = [
    {"zone_id": "Entrance", "occupancy_class": "Low", "confidence": 0.78, "capacity": 12},
    {"zone_id": "Lobby", "occupancy_class": "Medium", "confidence": 0.84, "capacity": 25},
    {"zone_id": "Corridor", "occupancy_class": "Empty", "confidence": 0.73, "capacity": 15},
    {"zone_id": "Conference Room", "occupancy_class": "High", "confidence": 0.89, "capacity": 40},
]


def demo_zone_rows():
    return [
        {
            **reading,
            "data_source": "SIMULATED DEMONSTRATION DATA",
            "last_update": "Simulated",
        }
        for reading in DEMO_ZONE_READINGS
    ]
