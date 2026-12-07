from datetime import datetime, timezone


def generate_recommendations(zone_rows, node_health=None):
    now = datetime.now(timezone.utc).isoformat()
    recommendations = []
    for row in zone_rows:
        zone = row["zone_id"]
        occupancy = row["occupancy_class"]
        source = row["data_source"]
        if occupancy == "High":
            recommendations.append({
                "title": "Redirect visitors",
                "zone": zone,
                "priority": "High",
                "reason": "High-density class detected",
                "measurement": f"{occupancy} ({source})",
                "action": "Redirect new arrivals to a lower-density zone.",
                "generated_at": now,
                "status": "Open",
            })
        elif occupancy == "Empty":
            recommendations.append({
                "title": "Improve space utilization",
                "zone": zone,
                "priority": "Low",
                "reason": "Zone is currently empty",
                "measurement": f"{occupancy} ({source})",
                "action": "Consider temporary use or combined scheduling.",
                "generated_at": now,
                "status": "Open",
            })
    return recommendations
