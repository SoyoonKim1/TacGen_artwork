"""Run the local TacGen artwork library web app."""
from __future__ import annotations

import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "web"
sys.path.insert(0, str(ROOT))

from tacgen.pipeline import answer, build, load_artwork, resolve_point


LIBRARY = {
    "sunflower": {
        "json": "data/sunflower_prompt_artwork.json",
        "overlay": "data/sunflower_sam3_overlay.png",
    },
    "bedroom": {
        "json": "data/bedroom.json",
        "overlay": "data/bedroom_sam3_overlay.png",
    },
}
MAX_REQUEST_BYTES = 100_000


def dataset_payload(dataset_id: str) -> tuple[dict, dict]:
    entry = LIBRARY.get(dataset_id)
    if not entry:
        raise KeyError("작품 라이브러리에서 항목을 찾을 수 없습니다.")
    data = load_artwork(ROOT / entry["json"])
    artwork = data["artwork"]
    return data, {
        "id": dataset_id,
        "title": artwork.get("title", dataset_id),
        "artist": artwork.get("artist") or "작가 정보 없음",
        "region_count": len(data["regions"]),
        "model": data.get("segmentation", {}).get("model", "SAM 3"),
        "image_url": f"/api/artwork/{dataset_id}/image",
        "overlay_url": f"/api/artwork/{dataset_id}/overlay",
        "width": artwork.get("image_width"),
        "height": artwork.get("image_height"),
        "candidate_count": sum(r.get("approval") != "approved" for r in data["regions"]),
    }


class TacGenHandler(BaseHTTPRequestHandler):
    server_version = "TacGenLocal/1.0"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: dict | list) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            page = WEB_ROOT / "index.html"
            self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/library":
            try:
                items = [dataset_payload(dataset_id)[1] for dataset_id in LIBRARY]
                self._json(200, items)
            except Exception as exc:
                self._json(500, {"error": str(exc)})
            return
        parts = parsed.path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "artwork"] and parts[3] in ("image", "overlay", "json"):
            dataset_id, kind = parts[2], parts[3]
            if dataset_id not in LIBRARY:
                self._json(404, {"error": "작품을 찾을 수 없습니다."})
                return
            try:
                data, _ = dataset_payload(dataset_id)
                if kind == "json":
                    self._json(200, data)
                    return
                relative = data["artwork"]["image_path"] if kind == "image" else LIBRARY[dataset_id]["overlay"]
                path = (ROOT / relative).resolve()
                if ROOT not in path.parents or not path.is_file():
                    self._json(404, {"error": "이미지 파일을 찾을 수 없습니다."})
                    return
                content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                self._send(200, path.read_bytes(), content_type)
            except Exception as exc:
                self._json(500, {"error": str(exc)})
            return
        self._json(404, {"error": "요청한 주소를 찾을 수 없습니다."})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/answer":
            self._json(404, {"error": "요청한 주소를 찾을 수 없습니다."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                self._json(413, {"error": "질문 요청 크기가 너무 큽니다."})
                return
            request = json.loads(self.rfile.read(length).decode("utf-8"))
            dataset_id = request.get("dataset_id")
            data, _ = dataset_payload(dataset_id)
            x, y = float(request["x"]), float(request["y"])
            question = str(request.get("question", "")).strip()
            if not question:
                self._json(400, {"error": "질문을 입력해 주세요."})
                return
            result = build(data)
            region_id = resolve_point(result, x, y)
            response = answer(result, region_id, question)
            region = next((r for r in data["regions"] if r["region_id"] == region_id), None)
            response["selected_region"] = ({
                "region_id": region_id,
                "label": region.get("label", "영역") if region else None,
                "approval": region.get("approval", "pending") if region else None,
            } if region else None)
            self._json(200, response)
        except KeyError as exc:
            self._json(400, {"error": f"필요한 입력이 없습니다: {exc}"})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc) or "입력값을 확인해 주세요."})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")


def main() -> None:
    host, port = "127.0.0.1", 8765
    server = ThreadingHTTPServer((host, port), TacGenHandler)
    print(f"TacGen 웹 앱: http://{host}:{port}")
    print("중지하려면 Ctrl+C를 누르세요.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n웹 서버를 종료합니다.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
