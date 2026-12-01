"""用程式與圖表說明 TML-d24-varloop-research（variable-loop transformer）。"""

from pathlib import Path

REPO_ID = "thinkingmachines/TML-d24-varloop-research"
# 固定在撰寫當下的 commit，資料才可重現
REVISION = "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
SITE = ROOT / "site"
