import { useEffect, useMemo, useState } from 'react';
import { listCatalog, type CatalogEntry } from '../core/catalog';
import { DEMO_ID, enqueue, history, library, useStore, type Song } from '../core/store';
import { parseVideoId, thumbUrl } from '../core/transport';
import { useT } from '../i18n';
import { EXT_LATEST, extOutdated, useExtension } from '../core/extension';

interface ChartItem {
  rank: number;
  last: number | null;
  title: string;
  artist: string;
  videoTitle?: string;
  cover: string;
  video: string;
  duration: number | null;
  /** the KTV lyric file chosen for this video when the list was built */
  lrc?: { ref: string; dur: number } | null;
}
interface Charts {
  updated: string;
  source: string;
  lists: { key: string; label: string; items: ChartItem[] }[];
}

interface SceneItem {
  title: string;
  artist: string;
  /** decade of release: '20', '10', '00', '90', '80', '70' (= earlier) */
  era?: string;
  video: string;
  videoTitle?: string;
  duration: number | null;
  /** the lyric file matched in advance, and whether its recording is as long as the video (timing needs no guessing) */
  lrc?: { ref: string; dur: number } | null;
  sync?: boolean;
  lang?: string;
}
interface Scene {
  key: string;
  label: string;
  tag: string;
  /** one big character, set huge behind the card */
  mark?: string;
  /** not narrowed by the decade the singer chose (what is hot now, children's songs...) */
  universal?: boolean;
  items: SceneItem[];
}

const maxres = (id: string) => `https://i.ytimg.com/vi/${id}/hqdefault.jpg`;
const norm = (s: string) => s.toLowerCase().replace(/[\s\p{P}]/gu, '');

function Move({ rank, last }: { rank: number; last: number | null }) {
  if (!last) return <span className="mv new">NEW</span>;
  if (last > rank) return <span className="mv up">▲{last - rank}</span>;
  if (last < rank) return <span className="mv down">▼{rank - last}</span>;
  return <span className="mv same">—</span>;
}

export function Home({ onSing, onRoom }: { onSing(song: Song): void; onRoom(): void }) {
  const t = useT();
  const plays = useStore(history);
  const [catalog, setCatalog] = useState<CatalogEntry[]>([]);
  const [charts, setCharts] = useState<Charts | null>(null);
  const [scenes, setScenes] = useState<Scene[]>([]);
  const [sceneKey, setSceneKey] = useState<string | null>(null);
  const [eras, setEras] = useState<{ key: string; label: string }[]>([]);
  // the singer's decade: scenes then show the songs of those years (remembered on this computer)
  const [era, setEraState] = useState(() => localStorage.getItem('urktv.era') || '');
  const setEra = (k: string) => {
    setEraState(k);
    if (k) localStorage.setItem('urktv.era', k);
    else localStorage.removeItem('urktv.era');
  };
  const [tab, setTab] = useState('zh');
  const [more, setMore] = useState(false);
  const [link, setLink] = useState('');
  const [q, setQ] = useState('');
  const [msg, setMsg] = useState<{ text: string; bad?: boolean } | null>(null);
  const ext = useExtension();

  useEffect(() => {
    void listCatalog().then(setCatalog);
    fetch(new URL('charts.json', document.baseURI).href, { cache: 'no-cache' })
      .then((r) => (r.ok ? r.json() : null))
      .then((c) => c && setCharts(c))
      .catch(() => {});
    fetch(new URL('scenes.json', document.baseURI).href, { cache: 'no-cache' })
      .then((r) => (r.ok ? r.json() : null))
      .then((c) => {
        if (!c?.scenes) return;
        setScenes(c.scenes as Scene[]);
        setEras(c.eras ?? []);
      })
      .catch(() => {});
  }, []);

  // chart songs that are already prepared by the AI play the full version
  const prepared = useMemo(() => {
    const m = new Map<string, CatalogEntry>();
    for (const c of catalog) m.set(norm(c.title), c);
    return m;
  }, [catalog]);

  const list = charts?.lists.find((l) => l.key === tab) ?? charts?.lists[0];
  const items = (list?.items ?? []).filter(
    (i) => !q.trim() || norm(i.title + i.artist).includes(norm(q)),
  );
  const shown = more || q ? items : items.slice(0, 9);
  const recent = library(plays).slice(0, 6);

  const singChart = (i: ChartItem) => {
    const c = prepared.get(norm(i.title));
    if (c) onSing({ id: 'cat:' + c.slug, title: `${c.title} · ${c.artist}` });
    else if (i.video) onSing({ id: i.video, title: `${i.title} · ${i.artist}`, artist: i.artist, name: i.title, mv: i.videoTitle || undefined, lang: (i as { lang?: string }).lang, lrcRef: i.lrc?.ref, lrcDur: i.lrc?.dur });
  };


  // each scene narrowed to the chosen decade (the universal ones stay whole); a scene needs three songs to show
  const shownScenes = useMemo(
    () =>
      scenes
        .filter((sc) => !(era && sc.key === 'classic'))
        .map((sc) => (era && !sc.universal ? { ...sc, items: sc.items.filter((i) => i.era === era) } : sc))
        .filter((sc) => sc.items.length >= 3),
    [scenes, era],
  );
  const scene = shownScenes.find((x) => x.key === sceneKey) ?? null;
  const sceneSong = (i: SceneItem): Song => ({ id: i.video, title: `${i.title} · ${i.artist}`, artist: i.artist, name: i.title, mv: i.videoTitle || undefined, lang: (i as { lang?: string }).lang, lrcRef: i.lrc?.ref, lrcDur: i.lrc?.dur });
  /** Any song of the scene: for people who cannot decide. */
  const lucky = (sc: Scene) => onSing(sceneSong(sc.items[Math.floor(Math.random() * sc.items.length)]));
  const openScene = (key: string) => {
    setSceneKey((k) => (k === key ? null : key));
    window.setTimeout(() => document.getElementById('scene-panel')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 60);
  };

  // what is hot right now gets its own wide row; the moods and occasions sit in one row to slide through
  const HOT = ['now', 'show', 'viral'];
  const hot = shownScenes.filter((sc) => HOT.includes(sc.key));
  const moods = shownScenes.filter((sc) => !HOT.includes(sc.key));
  const sceneCard = (sc: Scene, wide: boolean) => (
    <button key={sc.key} className={'scene-card sc-' + sc.key + (wide ? ' wide' : '') + (sc.key === sceneKey ? ' on' : '')} onClick={() => openScene(sc.key)} aria-pressed={sc.key === sceneKey}>
      <span className="scene-mark" aria-hidden="true">
        {sc.mark ?? '歌'}
      </span>
      <strong>{sc.label}</strong>
      <span className="scene-tag">{sc.tag}</span>
      <span className="scene-n">{sc.items.length} 首</span>
    </button>
  );
  const panel = (scene: Scene) => (
            <div className={'scene-panel sc-' + scene.key} id="scene-panel">
              <div className="row between wrap">
                <div>
                  <h3>{scene.label}</h3>
                  <p className="muted small">{scene.tag}</p>
                </div>
                <div className="row wrap">
                  <button className="btn primary" onClick={() => lucky(scene)}>
                    不會選？隨機來一首
                  </button>
                  <button
                    className="btn"
                    onClick={() => {
                      scene.items.forEach((i) => enqueue(sceneSong(i)));
                      setMsg({ text: `「${scene.label}」${scene.items.length} 首都加進點歌佇列了` });
                    }}
                  >
                    整組加進歌單
                  </button>
                </div>
              </div>
              <ol className="scene-songs">
                {scene.items.map((i) => (
                  <li key={i.video + i.title} className="scene-song">
                    <button className="scene-song-art" onClick={() => onSing(sceneSong(i))} aria-label={`${t('home.sing')} ${i.title}`}>
                      <img src={maxres(i.video)} alt="" loading="lazy" />
                      <span className="scene-song-play">開唱</span>
                    </button>
                    <div className="poster-info">
                      <div className="poster-title">{i.title}</div>
                      <div className="poster-artist">
                        {i.artist}
                        {i.sync && (
                          <span className="lrc-ok" title="這支 MV 和歌詞的版本一樣長，歌詞時間不用猜">
                            歌詞準
                          </span>
                        )}
                      </div>
                    </div>
                    <button
                      className="btn small poster-add"
                      aria-label={t('home.add')}
                      title={t('home.add')}
                      onClick={() => {
                        enqueue(sceneSong(i));
                        setMsg({ text: `${t('home.added')}：${i.title}` });
                      }}
                    >
                      ＋
                    </button>
                  </li>
                ))}
              </ol>
            </div>
  );

  // one box: a YouTube link sings it, anything else searches the charts
  const go = () => {
    const id = parseVideoId(link);
    if (id) return onSing({ id, title: `YouTube · ${id}` });
    setQ(link);
    document.getElementById('charts')?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <div className="page home v2 v3">
      <section className="h-hero">
        <div className="h-neon" aria-hidden="true">
          UR<span>KTV</span>
        </div>
        <p className="h-tag">貼上任何 YouTube MV 就能唱 · 你的電腦即時去人聲 · 原唱灰條和 KTV 歌詞</p>
        <form
          className="h-search"
          onSubmit={(e) => {
            e.preventDefault();
            go();
          }}
        >
          <input value={link} onChange={(e) => setLink(e.target.value)} placeholder="貼上 YouTube 連結，或輸入歌名找排行" aria-label={t('home.paste')} />
          <button className="btn primary big" type="submit">
            🎤 開唱
          </button>
        </form>
        <button className="btn room-cta" onClick={onRoom}>
          🎉 開房同樂 · 邀朋友一起唱、開直播給大家看
        </button>
        <div className="h-status">
          {!ext.present ? (
            <>
              <span className="dot off" /> 目前只能唱原唱 MV · <a href="extension.html">裝免費擴充功能，唱伴奏版</a>（電腦 Chrome）
            </>
          ) : extOutdated(ext.version) ? (
            <>
              <span className="dot warn" /> 擴充功能 v{ext.version} 不是最新（v{EXT_LATEST}）· <a href="extension.html">去更新</a>
            </>
          ) : (
            <>
              <span className="dot on" /> 伴奏版可用 ·{' '}
              {localStorage.getItem('urktv.hq') === '1' ? (
                <>
                  高音質伴奏已開（你的顯示卡在算）· <a href="bench.html">調整</a>
                </>
              ) : (
                <>
                  標準音質 · 有獨立顯示卡？<a href="bench.html">測一下，開高音質伴奏</a>
                </>
              )}
            </>
          )}
        </div>
      </section>
      {msg && <p className={'notice ' + (msg.bad ? 'warn' : 'ok')}>{msg.text}</p>}

      {shownScenes.length > 0 && (
        <>
          {hot.length > 0 && (
            <section className="scenes hot-scenes">
              <div className="row between wrap">
                <h2 className="sec-title">
                  <span className="live-dot" /> 正在紅
                </h2>
                <span className="muted small">跟著最近的節目、短影音和點播榜換</span>
              </div>
              <div className="hot-row">{hot.map((sc) => sceneCard(sc, true))}</div>
              {scene && hot.includes(scene) && panel(scene)}
            </section>
          )}
          <section className="scenes">
            <div className="row between wrap">
              <h2 className="sec-title">今晚想怎麼唱？</h2>
              {eras.length > 0 && (
                <div className="era-row" role="radiogroup" aria-label="你的年代">
                  <span className="era-label">我的年代</span>
                  <button role="radio" aria-checked={!era} className={'era-chip' + (!era ? ' on' : '')} onClick={() => setEra('')}>
                    都唱
                  </button>
                  {eras.map((e) => (
                    <button key={e.key} role="radio" aria-checked={era === e.key} className={'era-chip' + (era === e.key ? ' on' : '')} onClick={() => setEra(e.key)}>
                      {e.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <div className="mood-row">{moods.map((sc) => sceneCard(sc, false))}</div>
            {scene && moods.includes(scene) && panel(scene)}
          </section>
        </>
      )}

      {charts && list && (
        <section className="charts" id="charts">
          <div className="row between wrap">
            <h2 className="sec-title">{t('home.charts')}</h2>
            <span className="muted small">{t('home.charts.source', { source: charts.source, date: charts.updated })}</span>
          </div>
          <div className="row between wrap">
            <div className="seg" role="tablist">
              {charts.lists.map((l) => (
                <button
                  key={l.key}
                  role="tab"
                  aria-selected={l.key === list.key}
                  className={'seg-btn' + (l.key === list.key ? ' on' : '')}
                  onClick={() => {
                    setTab(l.key);
                    setMore(false);
                  }}
                >
                  {l.label}
                </button>
              ))}
            </div>
            <input className="chart-filter" value={q} onChange={(e) => setQ(e.target.value)} placeholder={t('home.charts.filter')} aria-label={t('home.charts.filter')} />
          </div>
          <ol className="poster-grid">
            {shown.map((i) => {
              const ready = prepared.has(norm(i.title));
              const img = i.video ? maxres(i.video) : i.cover;
              return (
                <li key={i.rank + i.title} className={'poster' + (i.rank <= 3 && !q ? ` big top${i.rank}` : '')}>
                  <button className="poster-art" disabled={!ready && !i.video} onClick={() => singChart(i)} aria-label={`${t('home.sing')} ${i.title}`}>
                    {img ? (
                      <img
                        src={img}
                        alt=""
                        loading="lazy"
                        onError={(e) => {
                          // no YouTube thumbnail: the album cover instead
                          const el = e.currentTarget;
                          if (i.cover && el.src !== i.cover) el.src = i.cover;
                          else el.style.visibility = 'hidden';
                        }}
                        onLoad={(e) => {
                          // YouTube answers a missing thumbnail with a tiny grey placeholder
                          const el = e.currentTarget;
                          if (el.naturalWidth > 120) return;
                          if (i.cover && el.src !== i.cover) el.src = i.cover;
                          else el.style.visibility = 'hidden';
                        }}
                      />
                    ) : (
                      <div className="thumb-demo">♪</div>
                    )}
                    <span className="poster-rank">{i.rank}</span>
                    <span className="poster-play">🎤</span>
                    {ready && <span className="chip-ai small poster-ai">✨ AI</span>}
                  </button>
                  <div className="poster-info">
                    <div className="poster-title">{i.title}</div>
                    <div className="poster-artist">
                      <Move rank={i.rank} last={i.last} /> {i.artist}
                    </div>
                  </div>
                  {i.video && (
                    <button
                      className="btn small poster-add"
                      aria-label={t('home.add')}
                      title={t('home.add')}
                      onClick={() => {
                        enqueue({ id: i.video, title: `${i.title} · ${i.artist}`, artist: i.artist, name: i.title, mv: i.videoTitle || undefined, lang: (i as { lang?: string }).lang, lrcRef: i.lrc?.ref, lrcDur: i.lrc?.dur });
                        setMsg({ text: `${t('home.added')}：${i.title}` });
                      }}
                    >
                      ＋
                    </button>
                  )}
                </li>
              );
            })}
          </ol>
          {!q && items.length > 9 && (
            <button className="btn link" onClick={() => setMore((m) => !m)}>
              {more ? t('home.charts.less') : t('home.charts.more', { n: items.length })}
            </button>
          )}
        </section>
      )}

      {recent.length > 0 && (
        <section>
          <h2>{t('home.recent')}</h2>
          <ul className="tiles">
            {recent.map(({ song, best }) => (
              <li key={song.id} className="tile">
                {song.id === DEMO_ID || song.id.includes(':') ? <div className="thumb thumb-demo">♪</div> : <img className="thumb" src={thumbUrl(song.id)} alt="" loading="lazy" />}
                <div className="tile-title">{song.title}</div>
                <div className="row between">
                  <span className="muted small">{t('home.best', { n: Math.round(best) })}</span>
                  <button className="btn primary small" onClick={() => onSing(song)}>
                    {t('home.sing')}
                  </button>
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="quick small-quick">
        <button className="quick-card" onClick={() => onSing({ id: DEMO_ID, title: t('stage.demoTitle') })}>
          <span className="quick-icon">🎵</span>
          <strong>{t('home.demo.title')}</strong>
          <span className="muted small">{t('home.demo.desc')}</span>
        </button>
      </section>
    </div>
  );
}
