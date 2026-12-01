import re

from varloop.realeval import (LEVELS, assemble, build_questions, extract_answer, grade,
                              questions_for, render_direct, summarize)

HOPS, STEPS = LEVELS["direct"]["pointer"], LEVELS["direct"]["arith"]


def _questions(seed, per_level):
    return build_questions(seed, per_level, HOPS, STEPS)


def _walk_pointer(prompt: str) -> str:
    """獨立於產生器，直接從題目文字把答案走出來。"""
    links = dict(re.findall(r"^([A-Z]{2}) -> ([A-Z]{2})$", prompt, flags=re.M))
    start, hops = re.search(r"Start at node ([A-Z]{2}) and follow the links exactly (\d+)", prompt).groups()
    cur = start
    for _ in range(int(hops)):
        cur = links[cur]
    return cur


def _walk_arith(prompt: str) -> str:
    value = int(re.search(r"Start with the number (\d+)", prompt).group(1))
    for op, n in re.findall(r"^\d+\. (add|subtract|multiply by) (\d+)$", prompt, flags=re.M):
        n = int(n)
        value = {"add": value + n, "subtract": value - n, "multiply by": value * n}[op] % 100
    return str(value)


def test_questions_are_deterministic_and_complete():
    a, b = _questions(0, 5), _questions(0, 5)
    assert a == b
    assert len(a) == 5 * (len(HOPS) + len(STEPS))
    assert _questions(1, 5) != a


def test_answers_can_be_rederived_from_the_prompt_text():
    for q in _questions(0, 10):
        walk = _walk_pointer if q["task"] == "pointer" else _walk_arith
        assert walk(q["prompt"]) == q["answer"], q["prompt"]


def test_pointer_ring_has_no_shortcut():
    q = next(q for q in _questions(0, 2) if q["task"] == "pointer")
    links = dict(re.findall(r"^([A-Z]{2}) -> ([A-Z]{2})$", q["prompt"], flags=re.M))
    seen, cur = set(), next(iter(links))
    while cur not in seen:
        seen.add(cur)
        cur = links[cur]
    assert len(seen) == len(links) == 24  # 單一大環


def test_grading_takes_the_last_answer_like_token():
    assert extract_answer("pointer", "You arrive at **QX**.") == "QX"
    assert extract_answer("pointer", "From AB go to CD, then EF") == "EF"
    assert extract_answer("pointer", "no idea") is None
    assert extract_answer("arith", "The final value is 07") == "7"
    assert grade({"task": "arith", "answer": "42"}, "41 then 42")
    assert not grade({"task": "arith", "answer": "42"}, "")


def test_summarize_groups_by_task_and_depth():
    rows = [
        {"task": "pointer", "depth": 2, "correct": True, "completion_tokens": 4},
        {"task": "pointer", "depth": 2, "correct": False, "completion_tokens": 6},
        {"task": "arith", "depth": 4, "correct": True, "completion_tokens": 3},
    ]
    s = summarize(rows)
    assert s["pointer"]["2"] == {"n": 2, "correct": 1, "acc": 0.5, "mean_tokens": 5.0}
    assert s["arith"]["4"]["acc"] == 1.0


def test_direct_mode_grammar_only_allows_valid_answers():
    for q in _questions(0, 2):
        if q["task"] == "pointer":
            names = set(re.findall(r'"([A-Z]{2})"', q["grammar"]))
            assert len(names) == 24 and q["answer"] in names
            assert names == set(re.findall(r"^([A-Z]{2}) ->", q["prompt"], flags=re.M))
        else:
            assert q["grammar"] == "root ::= [0-9] | [1-9] [0-9]"
            assert 0 <= int(q["answer"]) <= 99


def test_each_mode_has_its_own_question_set():
    direct = questions_for("direct", 0, direct_per_level=40)
    assert len(direct) == 40 * (len(HOPS) + len(STEPS))
    think = questions_for("think", 0, think_per_level=8)
    lv = LEVELS["think"]
    assert len(think) == 8 * (len(lv["pointer"]) + len(lv["arith"]))
    assert {q["depth"] for q in think if q["task"] == "pointer"} == set(lv["pointer"])
    # think 取的是 20 題題庫裡每個難度的前 8 題
    pool = build_questions(0, 20, lv["pointer"], lv["arith"])
    assert think == [q for q in pool if q["id"] % 20 < 8]


def test_direct_prompt_prefills_a_closed_thinking_block():
    text = render_direct("Q?")
    assert text.endswith("<|end_message|><|message_model|><|content_text|>")
    assert "<|message_user|><|content_text|>Q?<|end_message|>" in text
    assert text.count("<|content_thinking|>") == 1


def test_assemble_takes_each_piece_from_its_own_run():
    run = lambda speed, acc: {"meta": {}, "passes": {"1": {
        "speed": {"generate_tok_s": speed},
        "modes": {"direct": {"summary": acc}, "think": {"summary": acc}}}}}
    out = assemble({"speed": run(60, "s"), "direct": run(1, "d"), "think": run(2, "t")}, {"m": 1})
    assert out["meta"] == {"m": 1}
    assert out["passes"]["1"]["speed"] == {"generate_tok_s": 60}
    assert out["passes"]["1"]["modes"] == {"direct": {"summary": "d"}, "think": {"summary": "t"}}
