from core.recommendation_engine import generate_recommendations


def test_high_density_recommendation_is_generated():
    rows = [{"zone_id": "Lobby", "occupancy_class": "High", "data_source": "Synthetic Demo"}]
    recommendations = generate_recommendations(rows)
    assert recommendations
    assert recommendations[0]["priority"] == "High"
