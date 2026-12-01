"""把模型卡第 5 節的 HTML 評測表解析成結構化資料。"""

from __future__ import annotations

from html.parser import HTMLParser

from . import REPO_ID, REVISION

PASSES = [1, 2, 3, 4, 5]


class _TableParser(HTMLParser):
    """收集 <tbody> 裡每個 <tr> 的儲存格；<span> 內的小字另外存成 note。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict[str, str]]] = []
        self._in_tbody = False
        self._row: list[dict[str, str]] | None = None
        self._cell: dict[str, str] | None = None
        self._in_span = False

    def handle_starttag(self, tag, attrs):
        if tag == "tbody":
            self._in_tbody = True
        elif tag == "tr" and self._in_tbody:
            self._row = []
        elif tag == "td" and self._row is not None:
            self._cell = {"text": "", "note": ""}
        elif tag == "span" and self._cell is not None:
            self._in_span = True

    def handle_endtag(self, tag):
        if tag == "tbody":
            self._in_tbody = False
        elif tag == "span":
            self._in_span = False
        elif tag == "td" and self._cell is not None and self._row is not None:
            self._row.append({k: v.strip() for k, v in self._cell.items()})
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell["note" if self._in_span else "text"] += data


def _number(text: str) -> tuple[float, str]:
    """'48.2%' -> (48.2, '%')；'455.8' -> (455.8, '')。"""
    text = text.strip()
    unit = "%" if text.endswith("%") else ""
    return float(text.rstrip("%")), unit


def parse_benchmarks(markdown: str) -> dict:
    parser = _TableParser()
    parser.feed(markdown)
    if not parser.rows:
        raise ValueError("模型卡裡找不到評測表")

    categories: list[dict] = []
    for row in parser.rows:
        if len(row) != 2 + len(PASSES):
            raise ValueError(f"欄數不符：{row}")
        name_cell, values = row[0], row[1:]
        if all(not c["text"] for c in values):  # 分類標題列
            categories.append({"name": name_cell["text"], "benchmarks": []})
            continue
        if not categories:
            raise ValueError("資料列出現在第一個分類標題之前")
        name = name_cell["text"]
        lower_is_better = "↓" in name
        name = name.replace("↓", "").strip()
        nums = [_number(c["text"]) for c in values]
        unit = nums[0][1]
        if name.startswith("PMPP-Hard"):
            unit = "AUC"
        categories[-1]["benchmarks"].append(
            {
                "name": name,
                "variant": name_cell["note"],
                "unit": unit,
                "lower_is_better": lower_is_better,
                "inkling2mini": nums[0][0],
                "varloop": [n for n, _ in nums[1:]],
            }
        )

    return {
        "source": f"https://huggingface.co/{REPO_ID}/blob/{REVISION}/README.md",
        "passes": PASSES,
        "categories": categories,
    }


def flat(benchmarks: dict) -> list[dict]:
    """攤平成一列一個 benchmark，並附上分類名稱。"""
    return [
        {**b, "category": cat["name"]}
        for cat in benchmarks["categories"]
        for b in cat["benchmarks"]
    ]
