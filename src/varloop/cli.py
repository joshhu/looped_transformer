"""命令列入口：varloop fetch | extract | build"""

from __future__ import annotations

import argparse
import json

from . import DATA, DOCS, RAW


def _write_json(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"寫入 {path}")


def cmd_fetch(_args) -> None:
    from .fetch import fetch_all

    for path in fetch_all():
        print(f"下載 {path}")


def cmd_extract(_args) -> None:
    from .card import flat, parse_benchmarks
    from .params import account

    card = (RAW / "model_card.md").read_text(encoding="utf-8")
    benchmarks = parse_benchmarks(card)
    _write_json(DATA / "benchmarks.json", benchmarks)
    print(f"  {len(flat(benchmarks))} 個 benchmark、{len(benchmarks['categories'])} 個分類")

    header = json.loads((RAW / "safetensors_header.json").read_text(encoding="utf-8"))
    config = json.loads((RAW / "config.json").read_text(encoding="utf-8"))
    params = account(header, config)
    _write_json(DATA / "params.json", params)
    print(f"  總參數 {params['total_params'] / 1e9:.2f}B，"
          f"1 pass active {params['active_by_pass'][1] / 1e9:.2f}B，"
          f"每多一個 pass +{params['per_pass_active'] / 1e9:.2f}B")


def cmd_build(_args) -> None:
    from .build import build

    print(f"寫入 {build()}")


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows 主控台預設不是 UTF-8
    parser = argparse.ArgumentParser(prog="varloop", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="下載模型卡、config 與 safetensors 檔頭").set_defaults(fn=cmd_fetch)
    sub.add_parser("extract", help="解析評測表、驗算參數量").set_defaults(fn=cmd_extract)
    sub.add_parser("build", help=f"產生 {DOCS.name}/index.html").set_defaults(fn=cmd_build)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
