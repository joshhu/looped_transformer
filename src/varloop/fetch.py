"""從 Hugging Face 下載固定版本的原始資料到 data/raw/。

只抓三樣小東西：模型卡、config.json，以及 safetensors 的檔頭
（用 HTTP Range 只讀前 ~150KB，不下載 20GB 的權重）。
"""

from __future__ import annotations

import json
import struct
import urllib.request
from pathlib import Path

from . import RAW, REPO_ID, REVISION

BASE = f"https://huggingface.co/{REPO_ID}"
WEIGHTS = "model-00001-of-00001.safetensors"
_UA = {"User-Agent": "varloop-explainer"}


def _get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = dict(_UA)
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def fetch_safetensors_header(url: str) -> dict:
    """safetensors 格式：前 8 bytes 是 little-endian 的檔頭長度 N，接著 N bytes 的 JSON。"""
    (n,) = struct.unpack("<Q", _get(url, (0, 7)))
    if not 0 < n < 50_000_000:
        raise ValueError(f"不合理的 safetensors 檔頭長度：{n}")
    return json.loads(_get(url, (8, 8 + n - 1)))


def fetch_all(out_dir: Path = RAW) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in ("README.md", "config.json"):
        path = out_dir / ("model_card.md" if name == "README.md" else name)
        path.write_bytes(_get(f"{BASE}/raw/{REVISION}/{name}"))
        written.append(path)
    header = fetch_safetensors_header(f"{BASE}/resolve/{REVISION}/{WEIGHTS}")
    header.pop("__metadata__", None)
    # 只留下形狀與型別，位移資訊用不到
    slim = {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in sorted(header.items())}
    path = out_dir / "safetensors_header.json"
    path.write_text(json.dumps(slim, separators=(",", ":")), encoding="utf-8")
    written.append(path)
    return written
