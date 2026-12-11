# 自建模型 1.0 上線說明（12/11）

> 給 `hq` 雲端對話：照順序做。第 2 步只改 `public/models.json`，所有用戶立刻生效（擴充功能 0.6.0 以上都能用）；
> 第 3 步要改程式、升擴充功能版本，用戶要重裝才拿得到。數字都是本機量的（50 首保留測試歌，照網站的處理方式）。

## 現況

| models.json 鍵 | 我們的檔（`C:/Users/AFA/urktv-work/models/...`） | 和網站現用的比 | 換法 |
|---|---|---|---|
| `backing.fast` | `sep/urktv-sep-fast-v2/model.onnx`，24,030,061 B | 人聲 SDR 12.92 vs 9703 12.40（39/50 首較好）；伴奏 12.71 vs 12.46；每次運算 93.2 vs 224.9 GFLOP | 只改 models.json |
| `backing.best` | `sep/urktv-sep-best-v1/model.fp16.onnx` | TBD | 只改 models.json |
| `align.fast` | `align/urktv-cmn-v2-small/model.site.int8.onnx`，62,667,212 B | TBD | 只改 models.json |
| `align.best` | `align/urktv-cmn-v2-large/model.site.int8.onnx`，366,916,763 B | TBD | 只改 models.json |
| `pitch` | `pitch/urktv-pitch-fast-v1/model.onnx`，47,798,721 B | 9703 拆出的人聲、網站現在的解碼：OA 0.939 vs FCPE 0.922 | 只改 models.json |
| `pitch.best`（新鍵） | `pitch/urktv-pitch-v1/model.fp16.onnx`，183,282,249 B | 同上 0.944；用它自己的設定（不做漏音檢查、門檻 0.25）0.975 | 要改程式（第 3 步） |

- 每個檔都用 `pipeline/release/hf_release.py` 對過網站的輸入輸出格式（名稱、型別、形狀、單一檔）。
- 歌詞對應的 `.site` 檔在輸入端內建 `max(x - 20.794415, -15.942385)`：網站的 fbank 把樣本乘 32768，這兩個節點把特徵換回模型訓練時的（樣本在 -1～1）。數學上是精確的；實測特徵差 ≤ 1.9e-6，同輸入時輸出位元相同（`pipeline/alignmodel/site_scale.py`）。
  **只要 `src/core/fbank.ts` 還乘 32768，就用 `.site` 檔；哪天拿掉乘 32768，同一次部署要把 align 換回不含 `.site` 的檔。**
- 音高快速版和網站的 FCPE 同格式、同解碼，直接換。最強版（RMVPE）的頻率格、時間點、門檻都不同，舊擴充功能拿到會整條偏掉（80 Hz 高 36 cents、1050 Hz 低 14 cents），所以放在新鍵 `pitch.best`，舊程式不會讀到。

## 第 1 步：把模型放上 Hugging Face（老闆電腦）

公開發佈要老闆點頭；帳號由老闆自己開、自己在這台電腦登入（`hf auth login`，權杖只貼在終端機，不貼在對話）。
用 Hugging Face 不用 GitHub release：HF 每一跳都有 `Access-Control-Allow-Origin`（bench.html 的下載要），而且 `huggingface.co`、`*.hf.co` 已在擴充功能的 `host_permissions`；GitHub release 的檔沒有這個標頭。

```
venv-eval/Scripts/python.exe pipeline/release/hf_release.py stage                       # 檢查、整理檔案到 urktv-work/release/
venv-eval/Scripts/python.exe pipeline/release/hf_release.py upload --namespace urktv     # 建公開 repo、上傳、驗證每個網址
```

- 三個 repo：`urktv-separation`、`urktv-pitch`、`urktv-align-cmn`，說明頁和授權在 `pipeline/release/cards/`（說明頁還有 TBD 時 stage 會拒絕）。
- 檔名帶版本，**已發佈的檔永遠不覆蓋**；網址用 commit 固定（`resolve/<commit>/<檔名>`）。原因：擴充功能用網址當快取鍵、永不重新下載（`extension/src/offscreen.ts:562-586`）。
- 上傳後會產生 `C:/Users/AFA/urktv-work/release/models.entries.json`（每個鍵的 name、version、url、size、sha256、license、source、work、needs、tokens、decode），第 2 步照抄。

## 第 2 步：換 `public/models.json`，加三個網頁端小修正（hq；網頁程式一部署就對所有人生效，不用重裝擴充功能）

0. 部署前可以先在真的瀏覽器試新檔：網址加 `?midurl=<我們的檔的網址>`，會把伴唱模型換掉（快速、最強都換；`Stage.tsx:356, 1610-1611, 1615`）。
1. 用 `models.entries.json` 取代 `backing.fast`、`backing.best`、`align.fast`、`align.best`、`pitch` 五個鍵。`pitch.best` 先不要放（放了也沒人讀，但留到第 3 步一起上比較清楚）。多出的 `sha256` 欄位程式不讀，無害。
2. 網頁端三個修正（讀程式找到的，沒實際跑過；不修的話換了模型還會用到舊的）：
   - **歌詞對應的舊模型**：每首歌重新掛載 Stage、`reg` 從 `{}` 開始（`App.tsx:69-70`、`Stage.tsx:274-275`），`align-ids` 的 effect（`Stage.tsx:879-910`）沒把 `reg` 放進依賴，第一次送出的是後備網址 `MODEL_BASE + 'zh-align-ctc.int8.onnx'`（網站自己那份舊小模型，在乘 32768 下幾乎對不上），擴充功能之後又忽略正確網址的 preload（`offscreen.ts:1369`），要等第一次 8 秒重送才換。改成用 ref 讀最新的 `reg`（或把 `reg` 加進依賴），models.json 還沒載入時先不送。
   - **最強伴唱每首歌被蓋成快速**：每次掛載的 preload 都送 `mid`（`Stage.tsx:353-357`），擴充功能看到設定不同就載 9703 蓋掉 RoFormer（`offscreen.ts:1254-1256, 791-793`），開頭搶先的 `start('roformer')`（`Stage.tsx:544`）可能拿到這個 9703 載入、整首用 9703 唱。preload 改送 `liveModel()`。
   - **換最強模型後第一首會被降成快速**：新網址要重新下載（我們的檔約數百 MB），開始後 8 秒還沒好就 `useBasic` 把 `urktv.backing` 寫成 `fast`（`Stage.tsx:88, 1597-1599, 1704`）。下載中不要因此降級（顯示下載進度、等它好）。
3. `backing.best.work.gflop` 會變（我們的圖重算），網站的「最強能不能跑」判斷（`src/ui/Stage.tsx:317-322, 2241`）跟著變，這是對的。
4. 部署前確認 `public/models/zh-align-tokens.txt` 在：`deploy/deploy.py:57-69` 會刪掉上傳裡沒有的線上檔，少了它歌詞對應會靜靜關掉（`Stage.tsx:54-58`）。我們的 tokens.txt 和官方小、大模型的逐位元相同（md5 14350e9f…）。
5. `npm test`、`scripts/e2e/`（`align.cjs` 用 `fa-test.json`／`fa-wrong.json`），再 `python3 -I deploy/deploy.py`。
6. 部署後抽查：bench.html 的快速／最強能下載（HF 跨網域）、唱一首新歌伴唱正常、歌詞有對上。
7. 已知副作用（第 3 步修）：
   - 擴充功能用「設定」判斷模型是否已載入、不比網址（`offscreen.ts:1253-1254`），音高網址也只設一次（1289-1292、1373-1376）：伴唱、音高的新檔要等 Chrome 重開（背景頁重啟）才換上。歌詞對應有比網址，會換。
   - 用戶唱過的歌，舊模型做的伴奏（IndexedDB `urktv-stems`，只用影片 id 當鍵）和音高條快取會繼續用；新歌才用新模型。

## 第 3 步：擴充功能 0.10.0（hq，要改程式）

依重要性：

1. **音高解碼改讀 models.json，加 `pitch.fast`／`pitch.best` 兩級**（老闆 12/5：三款都分快速／最強）。
   - models.json：`pitch.fast`、`pitch.best`，可帶 `decode`：`bins`(360)、`cents0`、`centsStep`、`frame0`(秒)、`hop`(0.01)、`voiced`(門檻)、`leakGate`(true/false)。沒寫就用 FCPE 現值（`cents0` 2051.1488、`centsStep` 19.77755、`frame0` 0.005、`voiced` 0.33、`leakGate` true）。`pitch` 鍵保留一版給舊擴充功能（指向 FCPE 格式的檔）。
   - 我們兩個模型的設定（9703 拆出的人聲上量的最佳值；我們自己的伴唱模型拆出的人聲：TBD）：快速版 `voiced` 0.6、`leakGate` false（OA 0.969）；最強版 `cents0` 1997.3794084376191、`centsStep` 20、`frame0` 0、`voiced` 0.25、`leakGate` false（OA 0.975）。網站的 FCPE 本身加漏音檢查比較好（0.922 vs 0.916），我們的不加比較好。
   - `src/core/models.ts:3-15`：ModelKey 加兩鍵、ModelInfo 加 `decode`，一個 `pitchSpec(info)` 補預設值。
   - `src/ui/Stage.tsx`：`urktv.pitch` 記用戶選擇；preload／start 訊息照舊送 `pitchUrl`（FCPE 格式），另加 `pitch: pitchSpec(...)`（356、1615 行）；`ext.version >= 0.10.0` 才給選最強（照 `alignOn` 的寫法，878 行）；`chooseTier` 支援 pitch、`MODEL_USE` 加兩個標籤、同意畫面的清單和總 MB 用 `pitch.fast ?? pitch`（76、334-351、1954、1966、2229-2269 行）。
   - `extension/src/offscreen.ts`：PZ 存 spec；start／preload／新的 `pitch-model` 訊息讀 `msg.pitch`，網址變了就 terminate 舊 worker、重設 ready／busy／failed／done 再載入（現在第一個網址用到底，1289-1292、1373-1376 行）；`pitchTick` 的取幀改 `round((g*H - from - spec.frame0)/spec.hop)`、漏音檢查看 `spec.leakGate`（298、301 行）。
   - `extension/src/alignworker.ts:8-46`：init 帶 decode；cents 表 = `cents0 + centsStep*k`；門檻、±4、360 改讀 spec；`dims[2] != bins` 就丟錯。
   - 最強要測速（CLAUDE.md 規定）：worker 初始化時用 41,600 個 0 跑一次計時（照 `aiworker.ts:31-51` 的暖機＋計時、回在 `ready` 裡），回報 ms；每 2 秒一段要遠小於 2000 ms 才給用（建議 ≤ 600 ms，實際值要量）。本機原生單執行緒：FCPE 0.058 s、RMVPE fp16 權重 0.171 s；瀏覽器 wasm 沒量過。
   - 共享歌譜：最強版的音高條用 `q: 3`（`deploy/worker.js:242-249` 收 1～3，取高的），才會蓋掉 FCPE 時代的 `q: 2`。
   - 測試：把解碼抽成 `src/core/pitchDecode.ts`（像 fbank 一樣打包進 alignworker）加單元測試（FCPE 表和現值一致、RMVPE 表、取幀）；`scripts/e2e/align.cjs` 要斷言 pitch ready、有音高條。
2. **快取跟著模型走**：`urktv-stems` 的紀錄加模型網址，不同就不用（`extension/src/stems.ts:106-133`、`offscreen.ts:840-851, 913`）；音高條快取版本 `src/core/songCache.ts:6` 換模型時升（`v3:` → `v4:`）；CPU/GPU 選擇改用網址當鍵（`offscreen.ts:740, 757` 的 `'ep.' + key`）。
3. **擴充功能端的換模型**（讀程式推的，沒實測）：`mainModel` 比對 key＋網址（不是設定物件），遇到別的模型正在載入要等它或放棄、換模型時 terminate 舊 worker（`offscreen.ts:1253-1259, 785-793`；現在每首歌會多留一個沒關的 worker）。歌詞對應、音高的換檔也有同樣的競賽：舊檔還在載入時換網址，新網址永遠不載（`offscreen.ts:196-214, 248, 1357-1366`）；載完要比對網址、不同就重載，失敗要能重試。
4. **音高條把沒聽到的秒數記成「安靜」**：「2.5 秒沒餵人聲就當歌結束」（`offscreen.ts:222, 226`）在伴唱模型一次出整窗（快速 5.78 秒、最強 7.95 秒）、暫停、緩衝時也會成立，`blockFull` 就把後面的區塊當滿的，`pitchTick` 用 0 跑、貼出最多 2 秒的「安靜」、標成做完、不再重算（`offscreen.ts:221-240, 270-305`）。往後跳也一樣。修法：有區塊沒滿就不標做完；歌的結尾用片長判斷。`alignTick` 同規則（316 行）。另外模型中途才好（第一次下載 183 MB）時從第 0 段依序重做，畫面前方會好一陣子沒音高條：先做畫面附近的段。
5. 有空再做：`compensate`（快速版 ×1.03）搬進 models.json（`src/separate/mdx.ts:19, 24`）；`fetchModel` 檢查 sha256、刪舊版快取。

升 `extension/manifest.json` 版本（0.9.0 → 0.10.0）、`npm test`＋`scripts/e2e/` 過了再部署。

## 第 4 步：看廣告解鎖最強（還沒開始）

程式裡完全沒有這個功能，只有文件提到。要老闆選廣告商、開帳號（例如 Google 的網頁獎勵廣告）。1.0 的三款模型可以先免費開放最強，廣告之後再加。

## 量測紀錄（檔案都在 `C:/Users/AFA/urktv-work/`）

- 伴唱快速版：`exp/sep/eval_site_fast_urktv_v2_ep32.json`（我們）、`exp/sep/eval_site_fast_mdx9703.json`（9703），`pipeline/sepmodel/eval_site_fast.py`。
- 伴唱最強版：TBD。
- 音高：`exp/pitch/eval_site_*_{mdx9703,mix1,sepfastv2}.json`，`pipeline/pitchmodel/eval_site_pitch.py`（`--bins rmvpe` 給 RMVPE；`--input sep --stems <資料夾>` 用任一伴唱模型存下的人聲）。
- 歌詞對應：`reports/alignv1/table.json`（`pipeline/alignmodel/score_table.py` 產生）；`cmnv1test__*-site*.json` 是網站實際刻度（乘 32768）下的成績，`eval_align_site.sh`、`eval_align_online_site.sh`。
- 運算量：`pipeline/sepmodel/onnx_flops.py`（只算 Conv／ConvTranspose／MatMul／Gemm）。
