# 內容更新（給排程的 AI 工作階段；每週一 13:13（台北）跑一次）

目的：讓首頁的排行榜、歌本、情境一直是新的。**只動內容，不動程式。**

## 可以改的檔案

- `public/charts.json`（排行榜，腳本產生）
- `pipeline/songbook.txt`（歌本：`歌名|歌手|年代|標籤`）
- `pipeline/scenes.py` 裡 `SCENES` 清單的**文字**（情境名稱、說明、大字），以及「正在紅」那幾個情境要不要換（key 可以新增，新增時在 `src/styles.css` 加一行 `.sc-<key> { --a: …; --b: …; }`，並把 key 加進 `src/ui/Home.tsx` 的 `HOT`）
- `public/scenes.json`（腳本產生）
- `docs/content-log.md`（每次更新寫三五行：日期、換了什麼、依據的網址、沒配到的歌）

其他程式一律不改。發現程式問題：寫進 `docs/content-log.md`，不要修。

## 步驟

0. 先同步：`git fetch origin main && git checkout main && git reset --hard origin/main`。
1. `pip install -q yt-dlp opencc-python-reimplemented`（yt-dlp 只用來**搜尋**，不下載）。
2. 排行榜：`python3 -I pipeline/charts.py`（六個語言的週榜＋今日華語、華語新歌、台語新歌），再 `python3 -I pipeline/charts.py --recheck`。看輸出，配錯的 MV（歌名對不上、演唱會、翻唱、舞蹈版）把該首的 `video` 清成空字串。
3. 上網查**這一週**台灣在紅什麼：KTV 點播榜（好樂迪、錢櫃）、KKBOX 榜、正在播的歌唱節目、短影音洗腦歌、新上映的電影／劇的主題曲、節慶（過年、畢業季、聖誕、跨年、尾牙）。只採用查得到來源的。
4. 更新 `pipeline/songbook.txt`：
   - 新紅的歌加進去，標對年代和標籤；「現在最常點」用 `now` 標籤（拿掉已經不在榜上的 `now`）。
   - 「正在紅」的情境跟著換：節目播完超過兩個月就換掉，換成現在在播、在紅的；節慶情境在節日前三週上、節日過後一週下。
   - 每個情境維持 8 首以上；每個年代都要有歌。不確定發行年代就查，不要猜。
5. `cd pipeline && python3 -I scenes.py`（沿用已配好的 MV，只配新歌）。看輸出：`NO VIDEO` 的歌留在歌本沒關係；歌手對不上的（輸出裡 MV 標題沒有歌手名）逐首判斷，錯的從歌本拿掉再跑一次。**新歌不是國語就在歌本第五欄寫語言**（`yue` 粵語、`nan` 台語、`ja`、`ko`、`en`；台語情境自動當台語）——影片和歌詞都會被要求是這個語言。每次跑完再跑 `python3 -I charts.py --lang --out ../public/charts.json` 檢查排行榜歌詞語言。另外每次都跑 `python3 -I charts.py --heard --out ../public/charts.json`：唱過的人的電腦 AI 判斷「歌詞檔不是這首」（分數低於 -5）的歌，自動換另一份歌詞檔（`scenes.py` 每次跑也會自動避開這些）。數據在 https://urktv.afa0425.workers.dev/api/diag/summary（只有數字）：`suspect` 是歌詞可疑的歌，`gpus` 是各顯示卡實測速度；在紀錄裡寫一行這週可疑幾首、修了幾首。**官方 MV 不換成別人轉載的影片**（就算長度比較合歌詞）；`--pair` 已內建這條，手動改時也一樣。
6. 測試：`npm ci && npm run models && npm test && npm run build`；然後
   ```bash
   npx vite preview --port 4173 --strictPort &
   node scripts/e2e/home.cjs /tmp/home.png
   ```
   `errors: none` 而且情境數量合理才往下。**測試沒過就不要部署**，把原因寫進 `docs/content-log.md`、commit、push，結束。
7. **先** `git add -A && git commit && git push origin main`；push 成功**才**部署（照 `docs/HANDOFF-2026-11-27.md` 第 4 節）。push 不上去就不要部署：正式站不能比 `main` 新。
8. 最後回報：換了哪些情境和歌、依據、沒配到的、有沒有發現程式問題。

## 每週一次怎麼做（老闆 11/30 指定改成每週）

- **只累積，不刪歌**：歌離開排行榜，只拿掉它的 `now` 標籤，歌留在歌本和它原本的情境裡。只有配錯、查無此歌才刪。
- **最前面「正在紅」那一排大卡要跟著換**：每一輪都看一次——現在在播的節目、這幾天爆紅的短影音歌、快到的節日。名稱、說明那行字、裡面的歌都可以換；要有梗、要是現在的事。
- 排行榜的「今日華語」每天變，週榜和新歌榜每週四前後才變。資料日期沒變的榜不用重配 MV（`charts.py --extra` 只做今日和新歌）。
- **跟上一輪比沒有任何變化**（榜沒變、查不到新的當紅話題）：在 `docs/content-log.md` 記一行「YYYY-MM-DD HH 時：沒有變化」，不 commit、不部署，直接結束。不要為了有事做而硬改。
- 每一輪至少想一次：有沒有哪個情境歌太少（少於 15 首）、哪個年代在某個情境是空的？有就補 5～10 首查得到的真歌。

## 規矩

- 用繁體中文（台灣用語）寫紀錄和回報，短、白話。
- 不用假資料：查不到來源的「當紅」不要寫。
- 網站只播 YouTube 官方 MV，不下載、不存音樂。
- 不要請老闆貼金鑰。
