"""用程式與圖表說明 TML-d24-varloop-research（variable-loop transformer）。"""

from pathlib import Path

REPO_ID = "thinkingmachines/TML-d24-varloop-research"
# 固定在撰寫當下的 commit，資料才可重現
REVISION = "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
SITE = ROOT / "site"   # 手寫的模板
DOCS = ROOT / "docs"   # 產生出來的網頁，GitHub Pages 從這裡發佈
PAGES_URL = "https://joshhu.github.io/looped_transformer/"
REPO_URL = "https://github.com/joshhu/looped_transformer"
