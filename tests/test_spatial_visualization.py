from core.spatial_engine import ZONES, demo_zone_rows
from core.spatial_visualization import CLASS_COLORS, build_spatial_figure


def test_3d_floor_plan_renders_all_zones_with_simulated_hover_details():
    figure = build_spatial_figure(demo_zone_rows())

    occupancy_traces = [
        trace for trace in figure.data
        if trace.type == "mesh3d" and trace.name.endswith(" occupancy")
    ]
    assert len(occupancy_traces) == len(ZONES) == 4
    assert {trace.name.removesuffix(" occupancy") for trace in occupancy_traces} == {
        "Entrance",
        "Lobby",
        "Corridor",
        "Conference Room",
    }
    assert {trace.color for trace in occupancy_traces} == {
        CLASS_COLORS["Low"],
        CLASS_COLORS["Medium"],
        CLASS_COLORS["Empty"],
        CLASS_COLORS["High"],
    }
    assert all(trace.hovertemplate for trace in occupancy_traces)
    assert all("Model confidence: Not calculated" in trace.text[0] for trace in occupancy_traces)
    assert figure.layout.scene.camera.projection.type == "orthographic"


def test_zone_color_updates_from_occupancy_state_and_rooms_touch():
    rows = demo_zone_rows()
    rows[0]["occupancy_class"] = "High"
    figure = build_spatial_figure(rows)
    entrance = next(
        trace for trace in figure.data
        if trace.type == "mesh3d" and trace.name == "Entrance occupancy"
    )
    zones = {zone["zone_id"]: zone for zone in ZONES}

    assert entrance.color == CLASS_COLORS["High"]
    assert zones["Entrance"]["y"] + zones["Entrance"]["h"] == zones["Lobby"]["y"]
    assert zones["Lobby"]["x"] + zones["Lobby"]["w"] == zones["Corridor"]["x"]
    assert zones["Corridor"]["y"] + zones["Corridor"]["h"] == zones["Conference Room"]["y"]


def test_2d_fallback_has_zone_hover_and_sensor_nodes():
    figure = build_spatial_figure(demo_zone_rows(), view_mode="2D Top-Down")

    zone_traces = [
        trace for trace in figure.data
        if trace.type == "scatter" and trace.name.endswith(" occupancy")
    ]
    node_trace = next(trace for trace in figure.data if trace.name == "Simulated sensor nodes")
    label_trace = next(trace for trace in figure.data if trace.name == "Zone labels")
    assert len(zone_traces) == len(ZONES)
    assert all(trace.hovertemplate for trace in zone_traces)
    assert len(node_trace.x) == len(ZONES)
    assert len(label_trace.hovertext) == len(ZONES)
    assert all("Model confidence: Not calculated" in text for text in label_trace.hovertext)
    assert figure.layout.xaxis.scaleanchor == "y"
