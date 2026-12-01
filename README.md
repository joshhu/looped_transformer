# looped_transformer

用程式與圖表說明 Thinking Machines Lab 的研究模型
[TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)：
一個 24 層的多模態 MoE transformer，中間 12 層可以用同一組權重重複執行，重複幾圈在推論時才決定。

成品是一個單一檔案的說明網頁 `site/index.html`，內容包含：

- **迴圈怎麼運作**：可切換 1～6 圈的互動示意圖，以及從 llama.cpp 原始碼整理出來的跨圈機制
  （每一圈都從前段輸出重新出發，上一圈的結果經 gain／forget 閘門當成訊息混入）。
- **參數量驗算**：只讀 safetensors 檔頭（約 148KB），從張量形狀算出總參數、active 參數與每圈增量，和模型卡對照。
- **官方評測**：模型卡 53 項評測在 1～5 圈的成績，換算成相對 3 圈的百分比來比較。
- **DGX Spark 實測**：在真模型上用 1～6 圈各跑一輪，量速度與兩組自編合成題的正確率。

## 安裝

需要 [uv](https://docs.astral.sh/uv/) 與 Python 3.13。產生網頁本身沒有任何第三方相依套件。

```bash
uv sync
```

## 使用

```bash
uv run varloop fetch     # 下載模型卡、config.json 與 safetensors 檔頭到 data/raw/（固定在特定 commit）
uv run varloop extract   # 解析評測表 → data/benchmarks.json；驗算參數量 → data/params.json
uv run varloop build     # 產生 site/index.html（以及給發佈工具用的片段 site/artifact.html）
```

`data/` 底下的檔案都已經放進版本庫，所以只想看網頁的話，直接用瀏覽器開 `site/index.html` 即可
（字型由 Google Fonts 載入，離線時會退回系統字型）。

## 在真模型上實測

`src/varloop/realeval.py` 只用標準函式庫，可以單獨複製到推論機器上執行。
需要已編譯的 llama.cpp（要有 `inkling2-loop` 架構，1.1.0 之後的版本）與官方 GGUF：

```bash
hf download ggml-org/TML-d24-varloop-research-GGUF TML-d24-varloop-research-Q8_0.gguf --local-dir models

python3 realeval.py \
  --server-bin ~/llama.cpp/build/bin/llama-server \
  --model models/TML-d24-varloop-research-Q8_0.gguf \
  --out real_eval.json
```

它會對每個圈數重啟一次 `llama-server`（圈數由 `--override-kv inkling2_loop.loop.count=int:N` 在載入時決定），
然後量測速度並跑兩組題目：

| 題組 | 內容 |
|---|---|
| 沿著箭頭走 | 24 個節點排成一個環，連結順序打亂後列出，問從某節點走 k 步到哪裡 |
| 連續運算 | 從一個兩位數開始連做 k 個加減乘，每步只留末兩位 |

每題用兩種方式作答，難度階梯不同：

- `direct`（k = 1, 2, 3, 4, 6, 8，每個難度 40 題）：不給模型寫推理的機會。
  先預填一個已結束的思考區塊（內容只有一句「我會直接回答」），回答再用 GBNF 文法限制成一個合法答案，
  模型只能靠層內的計算。
- `think`（走 1～12 步、運算 2～16 步，每個難度 8 題）：正常對話，模型可以先寫推理再回答。

速度要在機器沒有其他負載時量，正確率則不受負載影響，所以可以分開跑再合併：

```bash
python3 realeval.py ... --modes think  --no-speed --out think.json
python3 realeval.py ... --modes direct --no-speed --out direct.json --port 8092
python3 realeval.py ... --modes ""               --out speed.json      # 只量速度
python3 realeval.py --assemble speed=speed.json direct=direct.json think=think.json --out real_eval.json
```

把產生的 `real_eval.json` 放到 `data/` 之後重跑 `uv run varloop build`，網頁就會多出實測的章節。
本庫附的結果是在一台 NVIDIA DGX Spark（GB10、128GB unified memory）上以 Q8_0 量化版跑的。

這不是官方 benchmark 的重跑：題目是合成的、每格題數少，只能說明趨勢。

## 測試

```bash
uv run pytest
```

測試涵蓋評測表解析（和模型卡的數字逐項核對）、參數量計算（NVFP4 一個 byte 兩個權重等規則，
以及總數是否與模型卡相符）、題目產生與評分、網頁資料的嵌入。

## 專案結構

```
src/varloop/
  fetch.py      下載固定版本的原始資料
  card.py       解析模型卡的 HTML 評測表
  params.py     從張量形狀計算參數量與檔案大小
  realeval.py   真模型實測（可獨立執行）
  build.py      把資料嵌進模板，產生網頁
  cli.py        命令列入口
data/raw/       模型卡、config.json、safetensors 檔頭的快照
data/           解析與實測的結果（JSON）
site/           template.html（手寫）與產生出來的 index.html、artifact.html
tests/
```

## 資料來源

- 模型卡與設定檔：<https://huggingface.co/thinkingmachines/TML-d24-varloop-research>
  （本庫固定在 commit `422ff4f`；模型以 Apache 2.0 授權釋出）
- 官方 GGUF 與設定圈數的方式：<https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF>
- 迴圈機制的實作：[llama.cpp](https://github.com/ggml-org/llama.cpp) 的
  `src/models/inkling2-loop.cpp` 與 `src/models/inkling2.cpp`（commit `beb9d49`）
- 對照模型：<https://huggingface.co/thinkingmachines/Inkling-2-Mini>
