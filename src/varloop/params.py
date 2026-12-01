"""從 safetensors 檔頭的張量形狀，自己算一次參數量。

模型卡寫「26.4B 參數、3.4B active、每多一個 pass 約多 1.0B」。
這裡不讀權重本體，只用每個張量的 dtype 與 shape 來驗證這三個數字。
"""

from __future__ import annotations

import math
import re

BYTES = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "U8": 1}

_LAYER = re.compile(r"^model\.llm\.layers\.(\d+)\.(.+)$")
_EXPERT_W = re.compile(r"^mlp\.experts\.w(13|2)_weight$")


def classify(name: str, dtype: str, shape: list[int]) -> dict:
    """回傳這個張量屬於哪一組、算幾個參數、佔幾 bytes、用什麼精度儲存。"""
    n = math.prod(shape) if shape else 1
    size = n * BYTES[dtype]
    m = _LAYER.match(name)
    if m:
        layer, rest = int(m.group(1)), m.group(2)
        if _EXPERT_W.match(rest):
            # NVFP4：一個 U8 裝兩個 4-bit 權重；MXFP8：一個 byte 一個權重
            nvfp4 = dtype == "U8"
            return {
                "group": "experts",
                "layer": layer,
                "params": n * 2 if nvfp4 else n,
                "bytes": size,
                "precision": "NVFP4" if nvfp4 else "MXFP8",
            }
        if rest.startswith("mlp.experts."):
            # 量化用的 scale / amax，不是模型參數，但佔檔案空間
            return {"group": "quant_meta", "layer": layer, "params": 0, "bytes": size,
                    "precision": "量化 scale"}
        group = "controllers" if rest.startswith("controllers.") else "attention"
        return {"group": group, "layer": layer, "params": n, "bytes": size, "precision": dtype}
    if name in ("model.llm.embed.weight", "model.llm.unembed.weight"):
        return {"group": "embeddings", "layer": None, "params": n, "bytes": size, "precision": dtype}
    if name.startswith("model.visual."):
        return {"group": "vision", "layer": None, "params": n, "bytes": size, "precision": dtype}
    return {"group": "other", "layer": None, "params": n, "bytes": size, "precision": dtype}


def account(header: dict, config: dict) -> dict:
    text = config["text_config"]
    n_layers = text["num_hidden_layers"]
    loop = text["loop_config"]
    core = range(loop["core_start"], loop["core_end"])
    k, n_exp = text["num_experts_per_tok"], text["n_routed_experts"]
    local = set(text["local_layer_ids"])

    groups: dict[str, int] = {}
    bytes_by_precision: dict[str, int] = {}
    layers = [
        {"layer": i, "experts": 0, "attention": 0, "controllers": 0, "precision": None,
         "looped": i in core, "attn": "local" if i in local else "global"}
        for i in range(n_layers)
    ]
    for name, meta in header.items():
        c = classify(name, meta["dtype"], meta["shape"])
        groups[c["group"]] = groups.get(c["group"], 0) + c["params"]
        bytes_by_precision[c["precision"]] = bytes_by_precision.get(c["precision"], 0) + c["bytes"]
        if c["layer"] is not None and c["group"] in ("experts", "attention", "controllers"):
            layers[c["layer"]][c["group"]] += c["params"]
            if c["group"] == "experts":
                layers[c["layer"]]["precision"] = c["precision"]

    total = sum(groups.values())
    frac = k / n_exp  # 每個 token 每層只走 8/128 個 expert

    def layer_active(row: dict) -> float:
        return row["experts"] * frac + row["attention"]

    always = groups["embeddings"] + groups["vision"] + groups["other"]
    outer = sum(layer_active(r) for r in layers if not r["looped"])
    core_active = sum(layer_active(r) for r in layers if r["looped"])
    # controller 只在第 2 圈以後才用得到（第 1 圈沒有上一圈的訊息可以混）
    per_pass = core_active + groups["controllers"]
    active_by_pass = {p: always + outer + core_active + per_pass * (p - 1) for p in range(1, 6)}

    return {
        "total_params": total,
        "groups": groups,
        "active_group_1pass": {
            "experts": groups["experts"] * frac,
            "attention": groups["attention"],
            "controllers": 0,
            "embeddings": groups["embeddings"],
            "vision": groups["vision"],
            "other": groups["other"],
        },
        "per_pass_active": per_pass,
        "active_by_pass": active_by_pass,
        "layer_applications_by_pass": {
            p: (n_layers - len(core)) + len(core) * p for p in range(1, 6)
        },
        "bytes_by_precision": bytes_by_precision,
        "total_bytes": sum(bytes_by_precision.values()),
        "layers": layers,
        "card_claims": {"total": 26.4e9, "active_1pass": 3.4e9, "per_pass": 1.0e9},
    }
