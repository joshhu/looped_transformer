import json
import re

import pytest

from varloop import SITE
from varloop.build import PLACEHOLDER, collect, render


def test_render_embeds_data_once_and_escapes_script_end():
    out = render(f"<script type='application/json'>{PLACEHOLDER}</script>", {"x": "</script><b>"})
    assert PLACEHOLDER not in out
    assert out.count("</script>") == 1
    payload = re.search(r">(.*)</script>", out).group(1)
    assert json.loads(payload) == {"x": "</script><b>"}


def test_render_rejects_template_without_placeholder():
    with pytest.raises(ValueError):
        render("<p>no placeholder</p>", {})


def test_collect_has_everything_the_page_reads():
    data = collect()
    assert data["config"]["loop"] == {
        "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": True,
    }
    assert len(data["benchmarks"]["categories"]) == 5
    assert set(data["params"]["active_by_pass"]) == {"1", "2", "3", "4", "5"}
    assert data["pass_ratio"] == [1, 2, 6, 2, 1]
    if data["real"] is not None:  # 實測資料是選用的
        first = next(iter(data["real"]["passes"].values()))
        assert "rows" not in json.dumps(first)  # 逐題回答不放進網頁
        assert {"generate_tok_s", "prompt_tok_s"} == set(first["speed"])


def test_template_is_a_fragment_for_the_publisher():
    html = (SITE / "template.html").read_text(encoding="utf-8")
    assert html.count(PLACEHOLDER) == 1
    assert html.lstrip().startswith("<title>")
    assert not re.search(r"<!doctype|<(html|head|body)[\s>]", html, flags=re.I)


def test_build_writes_a_standalone_page_for_github_pages(tmp_path):
    from varloop.build import build

    site = tmp_path / "site"
    site.mkdir()
    (site / "template.html").write_text(f"<title>t</title><script>{PLACEHOLDER}</script>", encoding="utf-8")
    index = build(site, tmp_path / "docs")
    html = index.read_text(encoding="utf-8")
    assert index == tmp_path / "docs" / "index.html"
    assert html.startswith("<!doctype html>") and 'lang="zh-Hant-TW"' in html
    assert PLACEHOLDER not in html and '"benchmarks"' in html
    assert (tmp_path / "docs" / ".nojekyll").exists()
    # 給發佈工具的片段不含外殼
    assert not (site / "artifact.html").read_text(encoding="utf-8").startswith("<!doctype")
