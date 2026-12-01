"""把 data/*.json 塞進 site/template.html，產生單一檔案的網頁。

輸出兩份：
- site/index.html    完整的 HTML 文件，直接用瀏覽器開
- site/artifact.html 只有內容片段（給會自動包上 <html> 外殼的發佈工具用）
"""

from __future__ import annotations

import json
from pathlib import Path

from . import DATA, RAW, REPO_ID, REVISION, SITE

PLACEHOLDER = "__DATA_JSON__"

SHELL = """<!doctype html>
<html lang="zh-Hant-TW">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>body{{margin:0;font:14px system-ui,sans-serif}}img{{max-width:100%}}[hidden]{{display:none!important}}</style>
</head>
<body>
{body}
</body>
</html>
"""


def _load(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _slim_real(real: dict) -> dict:
    """網頁只需要彙整後的數字，不需要每一題的原始回答。"""
    passes = {}
    for n, entry in real["passes"].items():
        passes[n] = {
            "speed": {k: entry["speed"][k] for k in ("generate_tok_s", "prompt_tok_s")},
            "modes": {mode: {"summary": m["summary"]} for mode, m in entry["modes"].items()},
        }
    return {"meta": real["meta"], "passes": passes}


def collect() -> dict:
    config = json.loads((RAW / "config.json").read_text(encoding="utf-8"))
    text = config["text_config"]
    data = {
        "repo": REPO_ID,
        "revision": REVISION,
        "benchmarks": _load("benchmarks.json"),
        "params": _load("params.json"),
        "config": {
            "loop": text["loop_config"],
            "hidden_size": text["hidden_size"],
            "n_layers": text["num_hidden_layers"],
            "n_experts": text["n_routed_experts"],
            "experts_per_token": text["num_experts_per_tok"],
            "sliding_window": text["sliding_window_size"],
            "context": text["model_max_length"],
        },
        "pass_ratio": [1, 2, 6, 2, 1],
    }
    real_path = DATA / "real_eval.json"
    data["real"] = _slim_real(_load("real_eval.json")) if real_path.exists() else None
    return data


def render(template: str, data: dict) -> str:
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"template 裡要剛好有一個 {PLACEHOLDER}")
    # 放在 <script type="application/json"> 裡，要避免內容提早結束 script 標籤
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return template.replace(PLACEHOLDER, payload)


def build(site: Path = SITE) -> Path:
    fragment = render((site / "template.html").read_text(encoding="utf-8"), collect())
    (site / "artifact.html").write_text(fragment, encoding="utf-8")
    index = site / "index.html"
    index.write_text(SHELL.format(body=fragment), encoding="utf-8")
    return index
