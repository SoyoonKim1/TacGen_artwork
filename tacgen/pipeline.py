"""Annotation-backed prototype pipeline for tactile artwork exploration."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class DataError(ValueError):
    """Invalid artwork or region data."""


@dataclass(frozen=True)
class PrototypeResult:
    artwork_id: str
    width: int
    height: int
    grid: list[list[str]]
    regions: list[dict[str, Any]]
    chunks: list[dict[str, Any]]


def load_artwork(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    validate_artwork(data)
    return data


def validate_artwork(data: dict[str, Any]) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("artwork"), dict):
        raise DataError("Top-level 'artwork' object is required")
    if not data.get("schema_version"):
        raise DataError("'schema_version' is required")
    artwork = data["artwork"]
    if not artwork.get("artwork_id") or not artwork.get("title"):
        raise DataError("artwork.artwork_id and artwork.title are required")
    display = data.get("display", {})
    for key in ("width", "height"):
        if not isinstance(display.get(key), int) or display[key] <= 0:
            raise DataError(f"display.{key} must be a positive integer")
    regions = data.get("regions")
    if not isinstance(regions, list) or not regions:
        raise DataError("At least one region is required")
    ids: set[str] = set()
    for region in regions:
        rid = region.get("region_id")
        if not rid or rid in ids:
            raise DataError(f"Missing or duplicate region_id: {rid!r}")
        ids.add(rid)
        polygon = region.get("polygon")
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise DataError(f"Region {rid} needs a polygon with at least 3 points")
        for point in polygon:
            if not isinstance(point, list) or len(point) != 2 or any(not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in point):
                raise DataError(f"Region {rid} has invalid normalized point: {point!r}")
    for region in regions:
        for rel in region.get("relations", []):
            if rel.get("target_region_id") not in ids:
                raise DataError(f"Region {region['region_id']} relation references unknown region {rel.get('target_region_id')!r}")


def _inside(px: float, py: float, polygon: list[list[float]]) -> bool:
    """Ray casting with points on polygon edges treated as inside."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
        if abs(cross) < 1e-10 and min(x1, x2) - 1e-10 <= px <= max(x1, x2) + 1e-10 and min(y1, y2) - 1e-10 <= py <= max(y1, y2) + 1e-10:
            return True
        if (y1 > py) != (y2 > py):
            x_cross = (x2 - x1) * (py - y1) / (y2 - y1) + x1
            if px < x_cross:
                inside = not inside
    return inside


def rasterize(regions: list[dict[str, Any]], width: int, height: int) -> list[list[str]]:
    """Rasterize normalized polygon annotations to a region-ID display grid."""
    ordered = sorted(regions, key=lambda r: (-int(r.get("tactile_priority", 0)), r["region_id"]))
    grid = [["0" for _ in range(width)] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            nx, ny = (x + 0.5) / width, (y + 0.5) / height
            for region in ordered:
                if _inside(nx, ny, region["polygon"]):
                    grid[y][x] = region["region_id"]
                    break
    return grid


def semantic_chunks(data: dict[str, Any]) -> list[dict[str, Any]]:
    artwork = data["artwork"]
    chunks: list[dict[str, Any]] = []
    for index, source in enumerate(artwork.get("sources", [])):
        body = source.get("text", "").strip()
        if body:
            chunks.append({"chunk_id": f"{artwork['artwork_id']}:context:{index+1}", "kind": "artwork_context", "text": body, "artwork_id": artwork["artwork_id"], "region_ids": [], "source_id": source.get("source_id"), "approval": source.get("approval", "unreviewed")})
    for region in data["regions"]:
        # Relations stay structured. Joining every candidate into one chunk
        # makes unrelated geometry dominate ordinary "what is here?" answers.
        body = region.get("description", "").strip()
        if body:
            chunks.append({"chunk_id": f"{artwork['artwork_id']}:{region['region_id']}:description", "kind": "region_description", "text": body, "artwork_id": artwork["artwork_id"], "region_ids": [region["region_id"]], "source_id": region.get("source_id"), "approval": region.get("approval", "unreviewed")})
        sensory = region.get("sensory_profile")
        if sensory:
            chunks.append({"chunk_id": f"{artwork['artwork_id']}:{region['region_id']}:sensory", "kind": "sensory_profile", "text": json.dumps(sensory, ensure_ascii=False), "artwork_id": artwork["artwork_id"], "region_ids": [region["region_id"]], "source_id": sensory.get("source_id"), "approval": sensory.get("approval", "unreviewed")})
    return chunks


def build(data: dict[str, Any]) -> PrototypeResult:
    validate_artwork(data)
    width, height = data["display"]["width"], data["display"]["height"]
    return PrototypeResult(data["artwork"]["artwork_id"], width, height, rasterize(data["regions"], width, height), data["regions"], semantic_chunks(data))


def resolve_point(result: PrototypeResult, x: float, y: float) -> str | None:
    """Resolve normalized display coordinates to Region ID; background is None."""
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Coordinates must be normalized to [0, 1]")
    col = min(int(x * result.width), result.width - 1)
    row = min(int(y * result.height), result.height - 1)
    rid = result.grid[row][col]
    return None if rid == "0" else rid


def _question_intent(question: str) -> str:
    if any(word in question for word in ("관계", "옆", "주변", "왼쪽", "오른쪽", "위에", "아래", "겹쳐", "포함")):
        return "relation"
    if any(word in question for word in ("어디", "어느 쪽", "어느곳", "어느 곳")):
        return "location"
    return "what"


def _position_label(region: dict[str, Any]) -> str:
    polygon = region["polygon"]
    x = sum(float(point[0]) for point in polygon) / len(polygon)
    y = sum(float(point[1]) for point in polygon) / len(polygon)

    horizontal = "왼쪽" if x < 1 / 3 else "오른쪽" if x >= 2 / 3 else "중앙"
    vertical = "위쪽" if y < 1 / 3 else "아래쪽" if y >= 2 / 3 else "중앙"
    if horizontal == vertical == "중앙":
        return "화면 중앙 부근"
    if horizontal == "중앙":
        return f"화면 중앙의 {vertical}"
    if vertical == "중앙":
        return f"화면 {horizontal} 중앙 높이"
    return f"화면 {vertical} {horizontal}"


def _relation_sentence(region: dict[str, Any], relation: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> str | None:
    target = by_id.get(relation.get("target_region_id"))
    if target is None:
        return None
    source_label = region.get("label", region["region_id"])
    target_label = target.get("label", target["region_id"])
    phrase = {
        "above": f"{target_label}보다 위쪽",
        "below": f"{target_label}보다 아래쪽",
        "left_of": f"{target_label}보다 왼쪽",
        "right_of": f"{target_label}보다 오른쪽",
        "overlaps": f"{target_label}과 겹치는",
        "contains": f"{target_label}을(를) 포함하는",
        "inside": f"{target_label} 안에 있는",
    }.get(relation.get("relation"))
    if phrase is None:
        return None
    if relation.get("relation") in ("overlaps", "contains", "inside"):
        return f"{source_label} 영역은 {phrase} 관계 후보입니다."
    return f"{source_label} 영역은 {phrase} 위치 관계 후보입니다."


def answer(result: PrototypeResult, region_id: str | None, question: str) -> dict[str, Any]:
    """Answer from region annotations while presenting SAM 3 output as candidates."""
    by_id = {r["region_id"]: r for r in result.regions}
    if region_id is not None and region_id not in by_id:
        raise ValueError(f"Unknown region_id: {region_id}")
    tokens = {t.lower() for t in re.findall(r"[\w가-힣]+", question) if len(t) > 1}

    if region_id is not None:
        region = by_id[region_id]
        label = region.get("label") or region.get("source_prompt") or "이름이 지정되지 않은 영역"
        is_candidate = region.get("approval") != "approved"
        source_prompt = region.get("source_prompt")
        if is_candidate:
            prefix = f"SAM 3가 '{label}' 후보 영역으로 분할했습니다."
            if source_prompt and source_prompt.lower() != label.lower():
                prefix += f" 사용한 프롬프트는 '{source_prompt}'입니다."
        else:
            prefix = f"이 영역은 '{label}'입니다."
        if is_candidate:
            prefix += " 자동 분석 결과이므로 실제 대상과 다를 수 있습니다."

        intent = _question_intent(question)
        selected: list[dict[str, Any]] = []
        if intent == "relation":
            relations = [r for r in region.get("relations", []) if r.get("target_region_id") in by_id]
            matching = [r for r in relations
                        if by_id[r["target_region_id"]].get("label", "").lower() in question.lower()]
            if matching:
                relations = matching
            requested_direction = next((direction for cue, direction in (
                ("왼쪽", "left_of"), ("오른쪽", "right_of"), ("위에", "above"),
                ("위쪽", "above"), ("아래", "below"), ("겹쳐", "overlaps"),
                ("포함", "contains"),
            ) if cue in question), None)
            if requested_direction:
                directional = [r for r in relations if r.get("relation") == requested_direction]
                if directional:
                    relations = directional
            relations = sorted(relations, key=lambda r: (float(r.get("confidence", 0.0)), r.get("target_region_id", "")), reverse=True)
            descriptions = [sentence for relation in relations[:3]
                            if (sentence := _relation_sentence(region, relation, by_id))]
            text = prefix
            if descriptions:
                text += " 마스크 위치로 계산한 관계 후보입니다: " + " ".join(descriptions)
            else:
                text += " 비교할 관계 후보가 없습니다."
        elif intent == "location":
            text = prefix + f" 영역 중심은 {_position_label(region)}에 있습니다."
            description = next((c for c in result.chunks
                                 if c["kind"] == "region_description" and region_id in c["region_ids"]), None)
            if description:
                selected = [description]
                text += " " + description["text"]
        else:
            text = prefix
            if region.get("confidence") is not None:
                text += f" SAM 3 분할 점수는 {float(region['confidence']):.2f}입니다."
            description = next((c for c in result.chunks
                                 if c["kind"] == "region_description" and region_id in c["region_ids"]), None)
            if description:
                selected = [description]
                text += " " + description["text"]
        return {
            "region_id": region_id,
            "question": question,
            "answer": text,
            "evidence_chunk_ids": [chunk["chunk_id"] for chunk in selected],
            "highlight_region_id": region_id,
            "highlight_polygon": region["polygon"],
            "grounding": "sam3_candidate" if is_candidate else ("available_chunks" if selected else "region_annotation"),
        }

    candidates = [c for c in result.chunks if not c["region_ids"]]
    def score(chunk: dict[str, Any]) -> tuple[int, int, str]:
        words = {t.lower() for t in re.findall(r"[\w가-힣]+", chunk["text"]) if len(t) > 1}
        return (len(tokens & words), 0, chunk["chunk_id"])
    selected = sorted(candidates, key=score, reverse=True)[:3]
    if not selected:
        text = "작품 전체에 연결된 설명 자료가 없습니다."
    else:
        text = "작품 설명 자료입니다: " + " / ".join(c["text"] for c in selected)
    return {"region_id": None, "question": question, "answer": text, "evidence_chunk_ids": [c["chunk_id"] for c in selected], "highlight_region_id": None, "highlight_polygon": None, "grounding": "available_chunks" if selected else "no_evidence"}


def export(result: PrototypeResult, path: str | Path) -> None:
    payload = {"artwork_id": result.artwork_id, "display": {"width": result.width, "height": result.height}, "regions": result.regions, "region_id_grid": result.grid, "semantic_chunks": result.chunks}
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
