"""Inline CSS, JS and the data bundle into one self-contained HTML file."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = json.loads((ROOT / "version.json").read_text())["app_version"]


def build() -> Path:
    src = ROOT / "src"
    data = (ROOT / "data" / "bundle.json").read_text()
    json.loads(data)  # fail fast on a corrupt bundle
    app = (src / "app.js").read_text().replace("{{TABS}}", (src / "text.js").read_text() + (src / "tabs.js").read_text())
    html = (src / "index.html").read_text()
    for key, val in {"CSS": (src / "styles.css").read_text(), "CORE": (src / "core.js").read_text(), "APP": app,
                     "DATA": data.replace("</", "<\\/"), "VERSION": VERSION}.items():
        html = html.replace("{{" + key + "}}", val)
    assert "{{" not in html.split('<script type="application/json"')[0], "unfilled placeholder"
    out = ROOT / "dist" / "llm-maze-app.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    return out


if __name__ == "__main__":
    p = build()
    print(p, p.stat().st_size, "bytes", "v" + VERSION, file=sys.stderr)
