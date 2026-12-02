import { describe, expect, it } from 'vitest';
import { langClash, lyricLang, markedLang, scriptLang, wantLang } from './lang';

const zhText = '[00:01.00]感謝你特別邀請 來見證你的愛情\n[00:05.00]我時刻銘記 在心裡\n'.repeat(4);
const yueFormal = '[00:01.00]為何凌晨收到致電 願是愚笨被騙\n[00:05.00]竟邀我去婚典 猶豫皮鞋西裝哪件\n'.repeat(4);
const yueColloq = '[00:01.00]我哋喺度等緊你 佢話唔會嚟\n[00:05.00]啲嘢冇咗就係冇咗\n'.repeat(4);
const jaText = '[00:01.00]君の名前を呼んでいる 夜空の向こうに\n'.repeat(6);
const koText = '[00:01.00]너를 사랑해 오늘 밤에도\n'.repeat(6);

describe('song language', () => {
  it('reads a version named in a title', () => {
    expect(markedLang('張遠【嘉賓(粵語版)】HD 高清官方歌詞版 MV')).toBe('yue');
    expect(markedLang('嘉宾 (粤语版|2026深圳卫视春节联欢晚会现场) - 张远')).toBe('yue');
    expect(markedLang('江蕙 Jody Chiang - 秋雨彼一暝')).toBe(null);
  });
  it('reads the writing', () => {
    expect(scriptLang(jaText)).toBe('ja');
    expect(scriptLang(koText)).toBe('ko');
    expect(scriptLang(yueColloq)).toBe('yue');
    expect(scriptLang(zhText)).toBe(null);
    expect(scriptLang(yueFormal)).toBe(null);
  });
  it('a Mandarin MV never gets the Cantonese version', () => {
    const want = wantLang('張遠 Bird Zhang《嘉賓》Official Music Video');
    expect(want).toBe(null);
    expect(langClash(want, '张远 – 嘉宾', '嘉宾 (粤语版) - 张远\n' + yueFormal)).toBe(true);
    expect(langClash(want, '张远 – 嘉宾', '嘉宾 - 张远\n' + zhText)).toBe(false);
  });
  it('a Cantonese MV never gets the Mandarin words', () => {
    const want = wantLang('張遠【嘉賓(粵語版)】HD 高清官方歌詞版 MV');
    expect(want).toBe('yue');
    expect(langClash(want, '张远 – 嘉宾', '嘉宾 (粤语版) - 张远\n' + yueFormal)).toBe(false);
    expect(langClash(want, '张远 – 嘉宾', '嘉宾 (国语版) - 张远\n' + zhText)).toBe(true);
    expect(langClash(want, '张远 – 嘉宾', yueColloq)).toBe(false);
  });
  it('Cantonese songs written in plain Chinese are fine', () => {
    expect(langClash('yue', 'Beyond – 海闊天空', yueFormal)).toBe(false);
  });
  it('a Japanese song never gets a Chinese cover', () => {
    expect(wantLang('【カラオケ】勇気100% / 光GENJI', 'ja')).toBe('ja');
    expect(wantLang('あいみょん - マリーゴールド【OFFICIAL MUSIC VIDEO】')).toBe('ja');
    expect(langClash('ja', '光GENJI – 勇氣100%', zhText)).toBe(true);
    expect(langClash('ja', '光GENJI – 勇氣100%', jaText)).toBe(false);
  });
  it('a Japanese song with an all-kanji title keeps its Japanese words', () => {
    expect(wantLang('米津玄師 - 感電   Kenshi Yonezu - KANDEN')).toBe(null);
    expect(langClash(null, '米津玄師 - 感電', jaText)).toBe(false);
    expect(langClash(null, 'Lemon', koText)).toBe(false);
  });
  it('a Chinese title with a Korean translation is still Chinese', () => {
    expect(wantLang('八三夭 831【想見你想見你想見你 Miss You 3000】電視劇「想見你상견니」片尾曲')).toBe(null);
  });
  it("a singer's name in katakana does not make a Chinese song Japanese", () => {
    expect(wantLang('周杰倫Jay Chou(ジェイ・チョウ)【等你下課Waiting For You (with 楊瑞代 Gary)】(君を待っている) Official MV')).toBe(null);
    expect(wantLang('陳盈潔 海海人生 (粵語：沉默是金 / 國語：明月夜)')).toBe(null);
    expect(wantLang('鄧麗君 Teresa Teng テレサ・テン - 甜蜜蜜 (Official Music Video)')).toBe(null);
  });
  it('a Mandarin song with a Japanese verse is still Mandarin', () => {
    expect(scriptLang(zhText + zhText + '[00:30.00]君の名前を呼んでいる\n')).toBe(null);
  });
  it('the song list knows best', () => {
    expect(wantLang('海闊天空 MV', 'yue')).toBe('yue');
    expect(lyricLang('x', jaText).lang).toBe('ja');
  });
});
