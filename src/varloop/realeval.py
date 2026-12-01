"""在真模型上實測不同迴圈數：速度，以及兩種「要連續算很多步」的小題組。

只用 Python 標準函式庫，可以整個檔案複製到推論機器上直接執行：

    python3 realeval.py --server-bin ~/llama.cpp/build/bin/llama-server \
        --model TML-d24-varloop-research-Q8_0.gguf --out real_eval.json

llama.cpp 的 GGUF 版在載入模型時用
`--override-kv inkling2_loop.loop.count=int:N` 決定迴圈數，所以每個 N 要重啟一次 server。

這不是官方 benchmark，是自編的小題組：題目由亂數種子產生、答案可以程式判定，
而且難度（要連續做幾步）可以精確控制。每一題可以用兩種模式作答：

- direct：不給模型寫推理的機會。助理回合預先填好一個已經結束的思考區塊
          （內容只有一句「我會直接回答」），接著的回答再用 GBNF 文法限制成一個合法答案
          （節點名稱或 0～99 的數字）。模型只能靠層內的計算，這正是迴圈增加的東西。
- think ：正常對話、預設的 reasoning effort（high），模型可以先寫一段思考再回答。

兩種模式用不同的難度階梯：direct 很快就答不出來，所以用比較短的步數。

（試過但沒採用的 direct 作法：不預填思考區塊、直接接回答並用文法限制。
這樣模型其實還是想先寫字，文法只是逼它從那個分布裡挑一個合法 token，
結果它幾乎都把題目裡的起點原樣吐回來，量不到任何東西。）
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

N_NODES = 24
PASSES = [1, 2, 3, 4, 5, 6]
LEVELS = {
    "direct": {"pointer": [1, 2, 3, 4, 6, 8], "arith": [1, 2, 3, 4, 6, 8]},
    "think": {"pointer": [1, 2, 3, 4, 6, 8, 10, 12], "arith": [2, 4, 6, 8, 12, 16]},
}
DIRECT_THOUGHT = "I will answer directly with only the final answer."


# ───────────────────────── 題目 ─────────────────────────

def gen_pointer(rng: random.Random, hops: int) -> dict:
    """24 個節點排成一個大環（順序打亂後列出），從起點沿箭頭走 hops 步。

    用單一大環是為了讓走 hops 步一定會經過 hops 個不同節點，沒有捷徑；亂猜只有 1/24。
    """
    names = rng.sample([a + b for a in string.ascii_uppercase for b in string.ascii_uppercase],
                       N_NODES)
    nxt = {names[i]: names[(i + 1) % N_NODES] for i in range(N_NODES)}
    lines = [f"{a} -> {b}" for a, b in nxt.items()]
    rng.shuffle(lines)
    start = rng.choice(names)
    cur = start
    for _ in range(hops):
        cur = nxt[cur]
    times = "1 time" if hops == 1 else f"{hops} times"
    prompt = (
        "Here is a list of one-way links between nodes:\n"
        + "\n".join(lines)
        + f"\n\nStart at node {start} and follow the links exactly {times}. "
        "Which node do you arrive at? Answer with only the node name."
    )
    grammar = "root ::= " + " | ".join(f'"{n}"' for n in sorted(names))
    return {"task": "pointer", "depth": hops, "prompt": prompt, "answer": cur, "grammar": grammar}


def gen_arith(rng: random.Random, steps: int) -> dict:
    """從一個數開始連做 steps 個運算，每一步只留末兩位（mod 100）。"""
    value = rng.randint(10, 99)
    start = value
    ops = []
    for _ in range(steps):
        kind = rng.choice(["add", "subtract", "multiply"])
        if kind == "add":
            n = rng.randint(3, 49)
            value = (value + n) % 100
            ops.append(f"add {n}")
        elif kind == "subtract":
            n = rng.randint(3, 49)
            value = (value - n) % 100
            ops.append(f"subtract {n}")
        else:
            n = rng.choice([3, 7, 9])
            value = (value * n) % 100
            ops.append(f"multiply by {n}")
    prompt = (
        f"Start with the number {start}. Apply these operations in order, and after every "
        "operation keep only the last two digits of the result (that is, reduce it modulo 100, "
        "so the value always stays between 0 and 99):\n"
        + "\n".join(f"{i + 1}. {op}" for i, op in enumerate(ops))
        + "\n\nWhat is the final value? Answer with only the number."
    )
    return {"task": "arith", "depth": steps, "prompt": prompt, "answer": str(value),
            "grammar": "root ::= [0-9] | [1-9] [0-9]"}


def build_questions(seed: int, per_level: int, pointer_hops: list[int],
                    arith_steps: list[int]) -> list[dict]:
    rng = random.Random(seed)
    questions = []
    for hops in pointer_hops:
        questions += [gen_pointer(rng, hops) for _ in range(per_level)]
    for steps in arith_steps:
        questions += [gen_arith(rng, steps) for _ in range(per_level)]
    for i, q in enumerate(questions):
        q["id"] = i
    return questions


def questions_for(mode: str, seed: int = 0, direct_per_level: int = 40,
                  think_pool: int = 20, think_per_level: int = 8) -> list[dict]:
    """每種模式自己的題庫。think 很花 token，所以只取每個難度 20 題裡的前幾題。"""
    lv = LEVELS[mode]
    if mode == "direct":
        return build_questions(seed, direct_per_level, lv["pointer"], lv["arith"])
    pool = build_questions(seed, think_pool, lv["pointer"], lv["arith"])
    return [q for q in pool if q["id"] % think_pool < think_per_level]


def extract_answer(task: str, text: str) -> str | None:
    """取回答裡最後一個長得像答案的東西（模型有時會多寫一句話）。"""
    if task == "pointer":
        found = re.findall(r"(?<![A-Za-z])[A-Z]{2}(?![A-Za-z])", text)
        return found[-1] if found else None
    found = re.findall(r"-?\d+", text.replace(",", ""))
    return str(int(found[-1])) if found else None


def grade(question: dict, text: str) -> bool:
    return extract_answer(question["task"], text or "") == question["answer"]


# ───────────────────────── llama-server ─────────────────────────

class Server:
    def __init__(self, server_bin: str, model: str, passes: int, port: int, parallel: int,
                 extra: list[str], log_path: Path) -> None:
        self.port, self.log_path = port, log_path
        self.cmd = [
            server_bin, "-m", model, "--host", "127.0.0.1", "--port", str(port),
            "--override-kv", f"inkling2_loop.loop.count=int:{passes}",
            "-ngl", "999", "-c", str(4096 * parallel), "-np", str(parallel), "--no-webui",
            *extra,
        ]
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "Server":
        t0 = time.time()
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT)
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server 提早結束，請看 {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - t0 > 900:
                raise TimeoutError("llama-server 15 分鐘內沒有就緒")
            time.sleep(1)
        self.load_seconds = round(time.time() - t0, 1)
        return self

    def __exit__(self, *exc) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def _post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read())


def chat(port: int, prompt: str, effort: str, max_tokens: int) -> dict:
    out = _post(port, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "chat_template_kwargs": {"reasoning_effort": effort},
    })
    msg = out["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish": out["choices"][0].get("finish_reason"),
        "completion_tokens": out.get("usage", {}).get("completion_tokens"),
        "timings": out.get("timings", {}),
    }


def render_direct(prompt: str) -> str:
    """照模型的對話模板手動組出提示，並預填一個已結束、沒有任何計算內容的思考區塊。"""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>" + prompt + "<|end_message|>"
        "<|message_model|><|content_thinking|>" + DIRECT_THOUGHT + "<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def direct(port: int, prompt: str, max_tokens: int, grammar: str) -> dict:
    out = _post(port, "/completion", {
        "prompt": render_direct(prompt), "n_predict": max_tokens, "temperature": 0,
        "cache_prompt": False, "grammar": grammar,
    })
    return {
        "content": out.get("content") or "", "reasoning": "",
        "finish": out.get("stop_type"),
        "completion_tokens": out.get("tokens_predicted"),
        "timings": out.get("timings", {}),
    }


SPEED_PROMPT = ("Write a detailed, well-structured essay about the history of the printing "
                "press and how it changed the spread of knowledge in Europe.")


def speed_test(port: int, repeats: int = 3) -> dict:
    """單一請求、沒有其他負載時的速度。取多次的中位數。"""
    long_prompt = ("Summarize the following text in one sentence.\n\n"
                   + " ".join(SPEED_PROMPT for _ in range(120)))
    gen, prompt = [], []
    for _ in range(repeats):
        gen.append(chat(port, SPEED_PROMPT, "none", 256)["timings"].get("predicted_per_second"))
        prompt.append(chat(port, long_prompt, "none", 8)["timings"].get("prompt_per_second"))

    def med(xs):
        xs = sorted(x for x in xs if x)
        return xs[len(xs) // 2]

    return {"generate_tok_s": round(med(gen), 2), "prompt_tok_s": round(med(prompt), 1),
            "generate_samples": gen, "prompt_samples": prompt}


def run_questions(port: int, questions: list[dict], mode: str, max_tokens: int,
                  parallel: int) -> list[dict]:
    def one(q: dict) -> dict:
        if mode == "direct":
            r = direct(port, q["prompt"], max_tokens, q["grammar"])
        else:
            r = chat(port, q["prompt"], "high", max_tokens)
        return {
            "id": q["id"], "task": q["task"], "depth": q["depth"], "answer": q["answer"],
            "correct": grade(q, r["content"]),
            "content": r["content"][:200],
            "reasoning_chars": len(r["reasoning"]),
            "completion_tokens": r["completion_tokens"],
            "finish": r["finish"],
        }

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(one, questions))


def summarize(rows: list[dict]) -> dict:
    """依 (task, depth) 彙整正確率與平均輸出 token 數。"""
    out: dict[str, dict] = {}
    for r in rows:
        cell = out.setdefault(r["task"], {}).setdefault(str(r["depth"]), {"n": 0, "correct": 0, "tokens": 0})
        cell["n"] += 1
        cell["correct"] += int(r["correct"])
        cell["tokens"] += r["completion_tokens"] or 0
    for task in out.values():
        for cell in task.values():
            cell["acc"] = round(cell["correct"] / cell["n"], 4)
            cell["mean_tokens"] = round(cell.pop("tokens") / cell["n"], 1)
    return out


def assemble(parts: dict[str, dict], meta: dict) -> dict:
    """把分開執行的結果合成一份：parts = {"speed": 檔A, "direct": 檔B, "think": 檔C}。

    速度要在機器上沒有其他負載時量；題目的正確率不受負載影響，所以可以分開跑再合併。
    """
    passes: dict[str, dict] = {}
    for what, part in parts.items():
        for n, entry in part["passes"].items():
            target = passes.setdefault(n, {"modes": {}})
            if what == "speed":
                target["speed"] = entry["speed"]
            else:
                target["modes"][what] = entry["modes"][what]
    passes = {n: passes[n] for n in sorted(passes, key=int)}
    return {"meta": meta, "passes": passes}


def build_meta(args, note: str) -> dict:
    return {
        "model": Path(args.model).name if args.model else "", "seed": args.seed, "temperature": 0,
        "n_nodes": N_NODES, "parallel": args.parallel, "note": note,
        "modes": {
            "direct": {"levels": LEVELS["direct"], "per_level": args.direct_per_level,
                       "max_tokens": args.max_tokens, "prefilled_thought": DIRECT_THOUGHT},
            "think": {"levels": LEVELS["think"], "per_level": args.think_per_level,
                      "max_tokens": args.think_max_tokens, "reasoning_effort": "high"},
        },
        "examples": {
            task: {k: next(q for q in questions_for("direct", args.seed, args.direct_per_level)
                           if q["task"] == task and q["depth"] == 2)[k]
                   for k in ("prompt", "answer", "depth")}
            for task in ("pointer", "arith")
        },
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-bin")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default="real_eval.json")
    ap.add_argument("--passes", default=",".join(map(str, PASSES)))
    ap.add_argument("--modes", default="direct,think", help="逗號分隔；空字串表示只量速度")
    ap.add_argument("--no-speed", action="store_true", help="不量速度（機器上有其他負載時用）")
    ap.add_argument("--direct-per-level", type=int, default=40)
    ap.add_argument("--think-per-level", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--think-max-tokens", type=int, default=1536)
    ap.add_argument("--server-arg", action="append", default=[], help="額外傳給 llama-server 的參數")
    ap.add_argument("--note", default="")
    ap.add_argument("--assemble", nargs="+", metavar="WHAT=FILE",
                    help="不執行任何東西，只把分開跑的結果合併，例如 speed=a.json direct=b.json think=c.json")
    args = ap.parse_args()
    out_path = Path(args.out)

    if args.assemble:
        parts = {}
        for spec in args.assemble:
            what, _, path = spec.partition("=")
            parts[what] = json.loads(Path(path).read_text(encoding="utf-8"))
        first = next(iter(parts.values()))["meta"]
        args.model = args.model or first.get("model", "")
        result = assemble(parts, build_meta(args, args.note or first.get("note", "")))
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"寫入 {out_path}")
        return

    if not args.server_bin or not args.model:
        ap.error("需要 --server-bin 與 --model")
    modes = [m for m in args.modes.split(",") if m]
    questions = {m: questions_for(m, args.seed, args.direct_per_level, think_per_level=args.think_per_level)
                 for m in modes}
    result = {"meta": build_meta(args, args.note), "passes": {}}
    for passes in [int(p) for p in args.passes.split(",")]:
        log = out_path.with_name(f"{out_path.stem}_server_pass{passes}.log")
        print(f"=== {passes} 圈：啟動 llama-server", flush=True)
        with Server(args.server_bin, args.model, passes, args.port, args.parallel,
                    args.server_arg, log) as server:
            entry: dict = {"load_seconds": server.load_seconds, "modes": {}}
            if not args.no_speed:
                entry["speed"] = speed_test(args.port)
                print(f"    速度 {entry['speed']['generate_tok_s']} tok/s（生成）、"
                      f"{entry['speed']['prompt_tok_s']} tok/s（提示）", flush=True)
            for mode in modes:
                t0 = time.time()
                rows = run_questions(
                    args.port, questions[mode], mode,
                    args.max_tokens if mode == "direct" else args.think_max_tokens, args.parallel)
                entry["modes"][mode] = {
                    "seconds": round(time.time() - t0, 1), "summary": summarize(rows), "rows": rows,
                }
                acc = sum(r["correct"] for r in rows) / len(rows)
                print(f"    {mode}: {len(rows)} 題，正確率 {acc:.3f}，{time.time() - t0:.0f}s", flush=True)
        result["passes"][str(passes)] = entry
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {out_path}")


if __name__ == "__main__":
    main()
