from math import cos, pi, sin

import plotly.graph_objects as go

from core.spatial_engine import ZONES


CLASS_COLORS = {
    "Empty": "#8492A6",
    "Low": "#38C878",
    "Medium": "#F2B84B",
    "High": "#F0645A",
    "Unknown": "#64748B",
}

CLASS_OPACITY = {
    "Empty": 0.38,
    "Low": 0.48,
    "Medium": 0.58,
    "High": 0.68,
    "Unknown": 0.34,
}

WALL_SEGMENTS = (
    ((0, 0), (1.55, 0), 1.15),
    ((3.45, 0), (5, 0), 1.15),
    ((0, 0), (0, 12), 2.6),
    ((0, 12), (18, 12), 2.6),
    ((18, 6), (18, 12), 2.6),
    ((14, 6), (18, 6), 1.65),
    ((14, 3), (14, 6), 2.25),
    ((10, 3), (14, 3), 2.0),
    ((5, 0), (5, 3), 2.0),
    ((5, 3), (10, 3), 2.0),
    ((0, 3), (1.7, 3), 1.35),
    ((3.3, 3), (5, 3), 1.35),
    ((10, 3), (10, 4.1), 2.0),
    ((10, 5.35), (10, 12), 2.5),
    ((10, 6), (11, 6), 1.55),
    ((13, 6), (14, 6), 1.55),
)

DOOR_THRESHOLDS = (
    ((1.55, 0), (3.45, 0)),
    ((1.7, 3), (3.3, 3)),
    ((10, 4.1), (10, 5.35)),
    ((11, 6), (13, 6)),
)


def _rgba(color, alpha):
    channels = tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))
    return f"rgba({channels[0]},{channels[1]},{channels[2]},{alpha})"


def _status_for(zone, readings):
    reading = readings.get(zone["zone_id"], {})
    occupancy = str(reading.get("occupancy_class") or "Unknown").title()
    if occupancy not in CLASS_COLORS:
        occupancy = "Unknown"
    return reading, occupancy


def _node_position(zone):
    return (
        float(zone.get("node_x", zone["x"] + zone["w"] * 0.75)),
        float(zone.get("node_y", zone["y"] + zone["h"] * 0.25)),
    )


def _zone_hover(zone, reading, occupancy, node_id):
    source = reading.get("data_source", "Unavailable")
    return (
        f"<b>{zone['zone_id']}</b><br>"
        f"Occupancy: {occupancy} (simulated)<br>"
        "Occupancy count: Not available<br>"
        "Model confidence: Not calculated<br>"
        f"Sensor node: {node_id} (simulated)<br>"
        "RSSI: Not available<br>"
        "Connection: Demonstration only; no physical sensor<br>"
        f"Source: {source}"
    )


def _add_3d_floor(fig, zone, reading, occupancy, node_id):
    x0, y0 = zone["x"], zone["y"]
    x1, y1 = x0 + zone["w"], y0 + zone["h"]
    xs = [x0, x1, x1, x0]
    ys = [y0, y0, y1, y1]
    hover = _zone_hover(zone, reading, occupancy, node_id)
    common = {
        "x": xs,
        "y": ys,
        "z": [0.025] * 4,
        "i": [0, 0],
        "j": [1, 2],
        "k": [2, 3],
        "flatshading": True,
        "showscale": False,
        "showlegend": False,
        "lighting": {
            "ambient": 0.78,
            "diffuse": 0.42,
            "specular": 0.08,
            "roughness": 0.92,
        },
    }
    fig.add_trace(go.Mesh3d(
        **common,
        color="#16263B",
        opacity=1,
        name=f"{zone['zone_id']} floor",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Mesh3d(
        **common,
        color=CLASS_COLORS[occupancy],
        opacity=CLASS_OPACITY[occupancy],
        name=f"{zone['zone_id']} occupancy",
        text=[hover] * 4,
        hoverinfo="text",
        hovertemplate="%{text}<extra></extra>",
    ))


def _add_3d_walls(fig):
    edge_x, edge_y, edge_z = [], [], []
    for (x0, y0), (x1, y1), height in WALL_SEGMENTS:
        fig.add_trace(go.Mesh3d(
            x=[x0, x1, x1, x0],
            y=[y0, y1, y1, y0],
            z=[0, 0, height, height],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#344960",
            opacity=0.96,
            flatshading=True,
            lighting={
                "ambient": 0.7,
                "diffuse": 0.52,
                "specular": 0.12,
                "roughness": 0.8,
            },
            name="Architectural wall",
            hoverinfo="skip",
            showscale=False,
            showlegend=False,
        ))
        edge_x.extend([x0, x1, None, x0, x1, None, x0, x0, None, x1, x1, None])
        edge_y.extend([y0, y1, None, y0, y1, None, y0, y0, None, y1, y1, None])
        edge_z.extend([height, height, None, 0, 0, None, 0, height, None, 0, height, None])

    fig.add_trace(go.Scatter3d(
        x=edge_x,
        y=edge_y,
        z=edge_z,
        mode="lines",
        line={"color": "#7890AA", "width": 2},
        hoverinfo="skip",
        showlegend=False,
        name="Wall edges",
    ))

    for (x0, y0), (x1, y1) in DOOR_THRESHOLDS:
        fig.add_trace(go.Scatter3d(
            x=[x0, x1],
            y=[y0, y1],
            z=[0.07, 0.07],
            mode="lines",
            line={"color": "#C6D3E1", "width": 3, "dash": "dot"},
            hoverinfo="skip",
            showlegend=False,
            name="Door opening",
        ))


def _add_3d_sensor_nodes(fig, node_data):
    ring_x, ring_y, ring_z = [], [], []
    for node in node_data:
        x, y = node["position"]
        for radius in (0.48, 0.86):
            for step in range(49):
                angle = 2 * pi * step / 48
                ring_x.append(x + radius * cos(angle))
                ring_y.append(y + radius * sin(angle))
                ring_z.append(0.09)
            ring_x.append(None)
            ring_y.append(None)
            ring_z.append(None)

    fig.add_trace(go.Scatter3d(
        x=ring_x,
        y=ring_y,
        z=ring_z,
        mode="lines",
        line={"color": "rgba(143,174,207,0.42)", "width": 2, "dash": "dot"},
        hoverinfo="skip",
        showlegend=False,
        name="Simulated coverage rings",
    ))
    fig.add_trace(go.Scatter3d(
        x=[node["position"][0] for node in node_data],
        y=[node["position"][1] for node in node_data],
        z=[0.28] * len(node_data),
        mode="markers+text",
        marker={
            "symbol": "diamond",
            "size": 8,
            "color": "#D8E5F3",
            "line": {"color": "#17283C", "width": 1.5},
        },
        text=[node["node_id"] for node in node_data],
        textposition="top center",
        textfont={"color": "#E8F0F8", "size": 10},
        hovertext=[node["hover"] for node in node_data],
        hovertemplate="%{hovertext}<extra></extra>",
        showlegend=False,
        name="Simulated sensor nodes",
    ))


def _add_3d_room_labels(fig, label_data):
    fig.add_trace(go.Scatter3d(
        x=[item["center"][0] for item in label_data],
        y=[item["center"][1] for item in label_data],
        z=[0.3] * len(label_data),
        mode="text",
        text=[
            f"<b>{item['zone_id']}</b><br>{item['occupancy'].upper()}"
            for item in label_data
        ],
        textfont={"color": "#F3F6FA", "size": 12},
        hoverinfo="skip",
        showlegend=False,
        name="Zone labels",
    ))


def _build_3d_figure(zone_rows, reset_token):
    readings = {str(row.get("zone_id", "")): row for row in zone_rows}
    figure = go.Figure()
    node_data = []
    label_data = []

    for index, zone in enumerate(ZONES, start=1):
        reading, occupancy = _status_for(zone, readings)
        node_id = f"SIM-N{index:02d}"
        _add_3d_floor(figure, zone, reading, occupancy, node_id)
        node_data.append({
            "node_id": node_id,
            "zone_id": zone["zone_id"],
            "position": _node_position(zone),
            "hover": (
                f"<b>{node_id}</b> — simulated demonstration node<br>"
                f"Assigned zone: {zone['zone_id']}<br>"
                "RSSI: Not available<br>"
                "Connection: No physical ESP32 is connected"
            ),
        })
        label_data.append({
            "zone_id": zone["zone_id"],
            "occupancy": occupancy,
            "center": (zone["x"] + zone["w"] / 2, zone["y"] + zone["h"] / 2),
        })

    _add_3d_walls(figure)
    _add_3d_sensor_nodes(figure, node_data)
    _add_3d_room_labels(figure, label_data)
    figure.update_layout(
        template="plotly_dark",
        height=660,
        autosize=True,
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        margin={"l": 4, "r": 4, "t": 8, "b": 4},
        showlegend=False,
        uirevision=f"spatial-isometric-{reset_token}",
        scene={
            "xaxis": {"range": [-1, 19], "visible": False, "showbackground": False},
            "yaxis": {"range": [-1, 13], "visible": False, "showbackground": False},
            "zaxis": {"range": [-0.35, 4.1], "visible": False, "showbackground": False},
            "aspectmode": "manual",
            "aspectratio": {"x": 1.55, "y": 1.0, "z": 0.52},
            "camera": {
                "eye": {"x": 1.6, "y": -1.75, "z": 1.9},
                "up": {"x": 0, "y": 0, "z": 1},
                "projection": {"type": "orthographic"},
            },
            "uirevision": f"spatial-isometric-{reset_token}",
            "bgcolor": "#0B1220",
        },
    )
    return figure


def _build_2d_figure(zone_rows):
    readings = {str(row.get("zone_id", "")): row for row in zone_rows}
    figure = go.Figure()
    node_data = []
    label_data = []

    for index, zone in enumerate(ZONES, start=1):
        reading, occupancy = _status_for(zone, readings)
        node_id = f"SIM-N{index:02d}"
        x0, y0 = zone["x"], zone["y"]
        x1, y1 = x0 + zone["w"], y0 + zone["h"]
        hover = _zone_hover(zone, reading, occupancy, node_id)
        figure.add_trace(go.Scatter(
            x=[x0, x1, x1, x0, x0],
            y=[y0, y0, y1, y1, y0],
            mode="lines",
            fill="toself",
            fillcolor=_rgba(CLASS_COLORS[occupancy], CLASS_OPACITY[occupancy]),
            line={"color": CLASS_COLORS[occupancy], "width": 2},
            hoveron="fills",
            text=[hover] * 5,
            hoverinfo="text",
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
            name=f"{zone['zone_id']} occupancy",
        ))
        node_data.append({
            "node_id": node_id,
            "zone_id": zone["zone_id"],
            "position": _node_position(zone),
            "hover": (
                f"<b>{node_id}</b> — simulated demonstration node<br>"
                f"Assigned zone: {zone['zone_id']}<br>"
                "RSSI: Not available<br>"
                "Connection: No physical ESP32 is connected"
            ),
        })
        label_data.append({
            "zone_id": zone["zone_id"],
            "occupancy": occupancy,
            "center": (x0 + zone["w"] / 2, y0 + zone["h"] / 2),
            "hover": hover,
        })

    wall_x, wall_y = [], []
    for (x0, y0), (x1, y1), _ in WALL_SEGMENTS:
        wall_x.extend([x0, x1, None])
        wall_y.extend([y0, y1, None])
    figure.add_trace(go.Scatter(
        x=wall_x,
        y=wall_y,
        mode="lines",
        line={"color": "#70849C", "width": 4},
        hoverinfo="skip",
        showlegend=False,
        name="Walls and partitions",
    ))

    for node in node_data:
        x, y = node["position"]
        for radius in (0.48, 0.86):
            circle_x = [x + radius * cos(2 * pi * step / 48) for step in range(49)]
            circle_y = [y + radius * sin(2 * pi * step / 48) for step in range(49)]
            figure.add_trace(go.Scatter(
                x=circle_x,
                y=circle_y,
                mode="lines",
                line={"color": "rgba(143,174,207,0.42)", "width": 1.5, "dash": "dot"},
                hoverinfo="skip",
                showlegend=False,
                name="Simulated coverage ring",
            ))
    figure.add_trace(go.Scatter(
        x=[node["position"][0] for node in node_data],
        y=[node["position"][1] for node in node_data],
        mode="markers+text",
        marker={
            "symbol": "diamond",
            "size": 12,
            "color": "#D8E5F3",
            "line": {"color": "#17283C", "width": 1.5},
        },
        text=[node["node_id"] for node in node_data],
        textposition="top center",
        textfont={"color": "#E8F0F8", "size": 10},
        hovertext=[node["hover"] for node in node_data],
        hovertemplate="%{hovertext}<extra></extra>",
        showlegend=False,
        name="Simulated sensor nodes",
    ))
    figure.add_trace(go.Scatter(
        x=[item["center"][0] for item in label_data],
        y=[item["center"][1] for item in label_data],
        mode="markers+text",
        marker={
            "size": 42,
            "color": "rgba(255,255,255,0.01)",
            "line": {"color": "rgba(255,255,255,0)", "width": 0},
        },
        text=[
            f"<b>{item['zone_id']}</b><br>{item['occupancy'].upper()}"
            for item in label_data
        ],
        textfont={"color": "#F3F6FA", "size": 13},
        hovertext=[item["hover"] for item in label_data],
        hovertemplate="%{hovertext}<extra></extra>",
        showlegend=False,
        name="Zone labels",
    ))
    figure.update_layout(
        template="plotly_dark",
        height=600,
        autosize=True,
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        showlegend=False,
        xaxis={
            "range": [-0.8, 18.8],
            "visible": False,
            "scaleanchor": "y",
            "scaleratio": 1,
        },
        yaxis={"range": [-0.8, 12.8], "visible": False},
    )
    return figure


def build_spatial_figure(zone_rows, view_mode="3D Isometric", reset_token=0):
    if view_mode == "2D Top-Down":
        return _build_2d_figure(zone_rows)
    return _build_3d_figure(zone_rows, reset_token)
