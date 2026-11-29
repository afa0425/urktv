"""
Builds the home page's scenes (public/scenes.json): hand-picked songs for a mood or an occasion, each
matched to its music video on YouTube the same strict way as the charts (search only, nothing is
downloaded). A song whose video cannot be matched is left out.

usage: python pipeline/scenes.py [--out public/scenes.json] [--yt-dlp yt-dlp]
"""
import argparse
import json
import time

from charts import find_video, track_length

SCENES = [
    ('party', '嗨翻全場', '一開口全場跟著跳', [
        ('離開地球表面', '五月天'), ('派對動物', '五月天'), ('舞孃', '蔡依林'), ('癡情玫瑰花', '玖壹壹'), ('姊妹', '張惠妹'),
        ('我還年輕 我還年輕', '老王樂隊'), ('浪子回頭', '茄子蛋'), ('將軍令', '五月天'), ('三天三夜', '張惠妹'), ('戀愛ing', '五月天'),
    ]),
    ('funny', '搞笑亂唱', '走音也沒關係，好笑最重要', [
        ('嘻哈庄腳情', '玖壹壹'), ('保庇', '王彩樺'), ('小蘋果', '筷子兄弟'), ('學貓叫', '小潘潘'), ('倒退嚕', '黃克林'),
        ('我的滑板鞋', '龐麥郎'), ('泰國情哥', '黃明志'), ('打噴嚏', '玖壹壹'), ('江南Style', 'PSY'), ('愛情恰恰', '陳小雲'),
    ]),
    ('heartbreak', '失戀療傷', '唱完哭一哭，明天會更好', [
        ('說好的幸福呢', '周杰倫'), ('可惜沒如果', '林俊傑'), ('他不愛我', '莫文蔚'), ('演員', '薛之謙'), ('體面', '于文文'),
        ('後來', '劉若英'), ('分手快樂', '梁靜茹'), ('突然好想你', '五月天'), ('好心分手', '盧巧音'), ('愛情轉移', '陳奕迅'),
    ]),
    ('love', '告白求婚', '唱給那個人聽', [
        ('告白氣球', '周杰倫'), ('小幸運', '田馥甄'), ('今天你要嫁給我', '陶喆'), ('簡單愛', '周杰倫'), ('愛你', '陳芳語'),
        ('有點甜', '汪蘇瀧'), ('我們不一樣', '大壯'), ('最重要的小事', '五月天'), ('私奔到月球', '五月天'), ('幸福的忘記', '韋禮安'),
    ]),
    ('duet', '男女對唱', '拉一個人一起唱', [
        ('屋頂', '周杰倫'), ('廣島之戀', '莫文蔚'), ('只對你有感覺', '飛輪海'), ('珊瑚海', '周杰倫'), ('你是我心內的一首歌', '王力宏'),
        ('小酒窩', '林俊傑'), ('今天你要嫁給我', '陶喆'), ('因為愛情', '陳奕迅'), ('被風吹過的夏天', '林俊傑'), ('梁山伯與茱麗葉', '曹格'),
    ]),
    ('high', '飆高音挑戰', '敢不敢？唱上去就是英雄', [
        ('死了都要愛', '信樂團'), ('離歌', '信樂團'), ('泡沫', '鄧紫棋'), ('光年之外', '鄧紫棋'), ('追光者', '岑寧兒'),
        ('煎熬', '李佳薇'), ('聽海', '張惠妹'), ('我是不是你最疼愛的人', '潘越雲'), ('新不了情', '萬芳'), ('天黑黑', '孫燕姿'),
    ]),
    ('easy', '新手好唱', '音不高、好跟，第一首就選這裡', [
        ('童話', '光良'), ('寧夏', '梁靜茹'), ('情非得已', '庾澄慶'), ('那些年', '胡夏'), ('旅行的意義', '陳綺貞'),
        ('晴天', '周杰倫'), ('小情歌', '蘇打綠'), ('勇氣', '梁靜茹'), ('朋友', '周華健'), ('月亮代表我的心', '鄧麗君'),
    ]),
    ('classic', '爸媽也會唱', '長輩一聽就接下去', [
        ('愛拚才會贏', '葉啟田'), ('吻別', '張學友'), ('忘情水', '劉德華'), ('心太軟', '任賢齊'), ('對面的女孩看過來', '任賢齊'),
        ('愛如潮水', '張信哲'), ('酒後的心聲', '江蕙'), ('家後', '江蕙'), ('海闊天空', 'Beyond'), ('甜蜜蜜', '鄧麗君'),
    ]),
    ('team', '尾牙團康', '同事一起吼，氣氛馬上有', [
        ('乾杯', '五月天'), ('倔強', '五月天'), ('我相信', '楊培安'), ('朋友', '周華健'), ('憨人', '五月天'),
        ('紅豆', '王菲'), ('一路向北', '周杰倫'), ('稻香', '周杰倫'), ('怒放的生命', '汪峰'), ('明天會更好', '群星'),
    ]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='public/scenes.json')
    ap.add_argument('--yt-dlp', default='yt-dlp')
    a = ap.parse_args()
    scenes = []
    for key, label, tag, songs in SCENES:
        items = []
        for title, artist in songs:
            who = '' if artist == '群星' else artist
            v = find_video(a.yt_dlp, title, who, track_length(title, who))
            print(key, title, '-', artist, '->', v and (v['id'], (v.get('title') or '')[:50], v.get('duration')), flush=True)
            if v:
                items.append({'title': title, 'artist': artist, 'video': v['id'], 'videoTitle': v.get('title', ''), 'duration': v.get('duration')})
            time.sleep(0.3)
        scenes.append({'key': key, 'label': label, 'tag': tag, 'items': items})
    json.dump({'scenes': scenes}, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('wrote', a.out, [(s['key'], len(s['items'])) for s in scenes])


if __name__ == '__main__':
    main()
