# 每週內容更新（給排程的 AI 工作階段）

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
5. `cd pipeline && python3 -I scenes.py`（沿用已配好的 MV，只配新歌）。看輸出：`NO VIDEO` 的歌留在歌本沒關係；歌手對不上的（輸出裡 MV 標題沒有歌手名）逐首判斷，錯的從歌本拿掉再跑一次。
6. 測試：`npm ci && npm run models && npm test && npm run build`；然後
   ```bash
   npx vite preview --port 4173 --strictPort &
   node scripts/e2e/home.cjs /tmp/home.png
   ```
   `errors: none` 而且情境數量合理才往下。**測試沒過就不要部署**，把原因寫進 `docs/content-log.md`、commit、push，結束。
7. **先** `git add -A && git commit && git push origin main`；push 成功**才**部署（照 `docs/HANDOFF-2026-11-27.md` 第 4 節）。push 不上去就不要部署：正式站不能比 `main` 新。
8. 最後回報：換了哪些情境和歌、依據、沒配到的、有沒有發現程式問題。

## 規矩

- 用繁體中文（台灣用語）寫紀錄和回報，短、白話。
- 不用假資料：查不到來源的「當紅」不要寫。
- 網站只播 YouTube 官方 MV，不下載、不存音樂。
- 不要請老闆貼金鑰。
