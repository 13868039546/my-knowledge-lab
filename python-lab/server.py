"""本地诊断系统服务：静态页面 + JSON 推理接口。仅使用 Python 标准库。"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from engine import DiagnosisLab
from tree import tree_size

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}

lab = DiagnosisLab()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, status, payload, content_type="application/json; charset=utf-8"):
        body = payload if isinstance(payload, bytes) else json.dumps(
            payload, ensure_ascii=False
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/api/meta":
                return self._send(200, {
                    "features": lab.features,
                    "diseases": lab.labels,
                    "train_count": len(lab.train),
                    "test_count": len(lab.test),
                    "tree_size": tree_size(lab.tree()),
                })
            if path == "/api/cases":
                return self._send(200, lab.case_list())
            if path.startswith("/api/case/"):
                index = int(path.rsplit("/", 1)[1])
                row = lab.case(index)
                return self._send(200, {
                    "index": index, "id": row["id"], "x": row["x"],
                    "age": row["age"], "sex": row["sex"], "label": row["label"],
                })
            if path.startswith("/api/"):
                return self._send(404, {"error": "未知接口"})
            relative = "index.html" if path in ("/", "") else path.lstrip("/")
            file_path = (WEB_DIR / relative).resolve()
            if not str(file_path).startswith(str(WEB_DIR.resolve())) or not file_path.is_file():
                return self._send(404, b"Not found", "text/plain; charset=utf-8")
            return self._send(200, file_path.read_bytes(), MIME.get(file_path.suffix, "application/octet-stream"))
        except Exception as exc:
            return self._send(500, {"error": str(exc)})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            data = self._body()
            if path == "/api/predict":
                result = lab.predict(
                    data.get("evidence", {}),
                    depth=int(data.get("depth", 4)),
                    min_leaf=int(data.get("min_leaf", 8)),
                    case_index=data.get("case_index"),
                )
                return self._send(200, result)
            if path == "/api/evaluate":
                return self._send(200, lab.evaluate(
                    depth=int(data.get("depth", 4)),
                    min_leaf=int(data.get("min_leaf", 8)),
                ))
            return self._send(404, {"error": "未知接口"})
        except Exception as exc:
            return self._send(500, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description="疾病诊断系统本地服务")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"诊断系统已启动：http://127.0.0.1:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
