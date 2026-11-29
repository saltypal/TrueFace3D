"""Keep the 3D viewer's local web server running (http://localhost:8765) and open its index of scenes.

    .venv-linux/bin/python prepared_for_demo/serve.py
"""
import http.server, functools, json, webbrowser
from pathlib import Path

VIEWER = Path(__file__).resolve().parent / "viewer"
PORT = 8765


def write_index():
    rows = []
    for m in sorted((VIEWER / "data").glob("*/manifest.json")):
        title = json.loads(m.read_text()).get("title", m.parent.name)
        rows.append(f'<li><a href="index.html?m=data/{m.parent.name}/manifest.json">{title}</a></li>')
    (VIEWER / "scenes.html").write_text(
        "<!doctype html><meta charset=utf-8><title>TrueFace3D scenes</title>"
        "<body style='font:15px system-ui;background:#15171c;color:#e8e8ea;padding:24px'>"
        "<style>a{color:#6aa9ff}</style><h2>TrueFace3D 3D scenes</h2><ul>" + "".join(rows) + "</ul></body>")


if __name__ == "__main__":
    write_index()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(VIEWER))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    webbrowser.open(f"http://localhost:{PORT}/scenes.html")
    print(f"viewer at http://localhost:{PORT}/scenes.html  (Ctrl+C to stop)")
    server.serve_forever()
