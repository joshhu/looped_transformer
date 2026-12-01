"""把 data/*.json 塞進 site/template.html，產生單一檔案的網頁。

輸出兩份：
- docs/index.html    完整的 HTML 文件。直接用瀏覽器開，或由 GitHub Pages 發佈
- site/artifact.html 只有內容片段（給會自動包上 <html> 外殼的發佈工具用，不進版本庫）
"""

from __future__ import annotations

import json
from pathlib import Path

from . import DATA, DOCS, PAGES_URL, RAW, REPO_ID, REPO_URL, REVISION, SITE

PLACEHOLDER = "__DATA_JSON__"
DESCRIPTION = ("用互動示意圖、參數量驗算、官方 53 項評測與 DGX Spark 實測，"
               "說明 Thinking Machines 的 variable-loop 模型 TML-d24-varloop-research。")

SHELL = """<!doctype html>
<html lang="zh-Hant-TW">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="{description}">
<meta property="og:type" content="article">
<meta property="og:title" content="TML varloop 圖解">
<meta property="og:description" content="{description}">
<meta property="og:url" content="{url}">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%23257de0'/%3E%3Cpath d='M9 16a7 7 0 1 1 7 7' fill='none' stroke='%23fff' stroke-width='3' stroke-linecap='round'/%3E%3Cpath d='M16 19v8l-5-4z' fill='%23fff'/%3E%3C/svg%3E">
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
        "source_url": REPO_URL,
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


def build(site: Path = SITE, docs: Path = DOCS) -> Path:
    fragment = render((site / "template.html").read_text(encoding="utf-8"), collect())
    (site / "artifact.html").write_text(fragment, encoding="utf-8")
    docs.mkdir(exist_ok=True)
    (docs / ".nojekyll").write_text("", encoding="utf-8")  # 純靜態檔，不需要 Jekyll 處理
    index = docs / "index.html"
    index.write_text(SHELL.format(body=fragment, description=DESCRIPTION, url=PAGES_URL), encoding="utf-8")
    return index
