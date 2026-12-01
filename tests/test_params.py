import json

import pytest

from varloop import RAW
from varloop.params import account, classify


@pytest.fixture(scope="module")
def acct():
    header = json.loads((RAW / "safetensors_header.json").read_text(encoding="utf-8"))
    config = json.loads((RAW / "config.json").read_text(encoding="utf-8"))
    return account(header, config)


def test_nvfp4_packs_two_weights_per_byte():
    c = classify("model.llm.layers.6.mlp.experts.w13_weight", "U8", [128, 2304, 1152])
    assert c["precision"] == "NVFP4"
    assert c["params"] == 128 * 2304 * 2304
    assert c["bytes"] == 128 * 2304 * 1152


def test_mxfp8_is_one_weight_per_byte():
    c = classify("model.llm.layers.23.mlp.experts.w2_weight", "F8_E4M3", [128, 2304, 1152])
    assert c["precision"] == "MXFP8"
    assert c["params"] == c["bytes"] == 128 * 2304 * 1152


def test_quantization_scales_are_not_parameters():
    c = classify("model.llm.layers.6.mlp.experts.w13_weight_scale", "F8_E4M3", [128, 2304, 144])
    assert c["params"] == 0 and c["bytes"] > 0


def test_totals_agree_with_the_model_card(acct):
    assert acct["total_params"] / 1e9 == pytest.approx(26.4, abs=0.05)
    assert acct["active_by_pass"][1] / 1e9 == pytest.approx(3.4, abs=0.1)
    # 模型卡說「約 1.0B」；從形狀算出來略高一點
    assert 0.9e9 < acct["per_pass_active"] < 1.2e9
    assert acct["total_bytes"] / 1e9 == pytest.approx(19.5, abs=0.2)


def test_loop_structure(acct):
    looped = [r["layer"] for r in acct["layers"] if r["looped"]]
    assert looped == list(range(6, 18))
    # 只有被重複的 12 層有跨 pass 的 controller
    assert all((r["controllers"] > 0) == r["looped"] for r in acct["layers"])
    assert [r["layer"] for r in acct["layers"] if r["attn"] == "global"] == [5, 11, 17, 23]
    assert [r["precision"] for r in acct["layers"]] == ["NVFP4"] * 20 + ["MXFP8"] * 4
    assert acct["layer_applications_by_pass"] == {1: 24, 2: 36, 3: 48, 4: 60, 5: 72}
