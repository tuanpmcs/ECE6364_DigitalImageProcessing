from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PolygonShape:
    rings: list[list[tuple[float, float]]]


def _split_top_level_groups(text: str) -> list[str]:
    groups: list[str] = []
    depth = 0
    start = 0
    for idx, char in enumerate(text):
        if char == "(":
            depth += 1
            if depth == 1:
                start = idx + 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                groups.append(text[start:idx])
    return groups


def _parse_ring(text: str) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for pair in text.split(","):
        parts = pair.strip().split()
        if len(parts) < 2:
            continue
        x_val = float(parts[0])
        y_val = float(parts[1])
        points.append((x_val, y_val))
    return points


def parse_wkt_polygons(wkt: str) -> list[PolygonShape]:
    cleaned = wkt.strip()
    upper = cleaned.upper()
    if upper.startswith("POLYGON"):
        body = cleaned[cleaned.find("((") + 1 : cleaned.rfind(")")]
        ring_groups = _split_top_level_groups(body)
        return [PolygonShape(rings=[_parse_ring(group) for group in ring_groups if _parse_ring(group)])]
    if upper.startswith("MULTIPOLYGON"):
        body = cleaned[cleaned.find("(((") + 1 : cleaned.rfind(")")]
        polygons: list[PolygonShape] = []
        for polygon_group in _split_top_level_groups(body):
            ring_groups = _split_top_level_groups(polygon_group)
            rings = [_parse_ring(group) for group in ring_groups if _parse_ring(group)]
            if rings:
                polygons.append(PolygonShape(rings=rings))
        return polygons
    raise ValueError(f"Unsupported geometry type in WKT: {wkt[:32]}...")
