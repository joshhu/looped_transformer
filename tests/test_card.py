from varloop import RAW
from varloop.card import flat, parse_benchmarks

CARD = (RAW / "model_card.md").read_text(encoding="utf-8")


def test_categories_and_counts():
    data = parse_benchmarks(CARD)
    names = [c["name"] for c in data["categories"]]
    assert names == [
        "Agentic Coding",
        "Agentic Search, Tool Use, and Knowledge Work",
        "Vision Interpretation and Creation",
        "Reasoning, Knowledge, and Epistemics",
        "Safety and Alignment",
    ]
    assert len(flat(data)) == 53
    assert all(len(b["varloop"]) == 5 for b in flat(data))


def test_known_rows_match_the_card():
    rows = {(b["name"], b["variant"]): b for b in flat(parse_benchmarks(CARD))}

    deepswe = rows[("DeepSWE v1.1", "mini-swe-agent v2.4.6")]
    assert deepswe["inkling2mini"] == 48.2
    assert deepswe["varloop"] == [0.7, 28.3, 47.4, 46.9, 48.2]
    assert deepswe["unit"] == "%"

    pmpp = rows[("PMPP-Hard (AUC, 0–10h)", "pi v0.83.0")]
    assert pmpp["unit"] == "AUC"
    assert pmpp["varloop"][0] == 49.5

    mrcr = rows[("MRCR v2", "8-needle 256K–512K")]
    assert mrcr["varloop"] == [26.2, 65.2, 89.2, 93.4, 92.1]


def test_lower_is_better_flag_only_on_destructive_actions():
    lower = [b["name"] for b in flat(parse_benchmarks(CARD)) if b["lower_is_better"]]
    assert lower == ["Destructive actions (Internal)"]
