"""
Song factory: makes N qualified Mandarin training songs, each a folder with the lyrics, a clean
vocal stem, a clean accompaniment stem and a few random remixes (mix + the two answers).

It only drives the existing tools, one GPU job at a time, in rounds of songs:

  lyrics   make_lyrics.py   (ACE-Step's own LM)        tops up the lyric folder when it runs low
  inst     make_songs.py --route inst                  accompaniment.wav
  lego     make_songs.py --route lego                  vocals.wav sung over accompaniment.wav
           (stem settings: make_songs.py --recipe, v2 by default, v1 = the old ones; see pilot/STEM_SETTINGS.md)
  check    check_stems.py (Mel-RoFormer judge)         is_clean(): vocal leak <= -25 dB, acc leak <= -30 dB
  retry    unclean songs get another take (up to --max-takes in total): only the vocal again when
           only the vocal stem failed, both stems when the accompaniment failed
  reject   still unclean after the last take: a short record stays in state.json, audio is deleted
  mix      qualified songs: --mixes random remixes (remix.py, CPU) as FLAC, lyrics.json, song.json

Safe to kill at any moment.  Everything is worked out again from the disk on start:
a stem counts only when its .meta.json exists (make_songs writes it last), its seed is the one of
the song's current take, and the audio reads to the end; anything else is made again.  A song is
finished only when song.json exists (written last).  state.json is written atomically.  The
factory puts itself in a Windows job object, so when it dies its child processes die with it.

Run with the eval venv (it starts the ACE-Step python itself):
  venv-eval/Scripts/python.exe pipeline/aisongs/factory.py --target 500
or double-click 繼續生成.bat in the repo root.

Output: OUT/<id>/{lyrics.json, vocals.wav, accompaniment.wav, mix1.flac, mix1.vocals.flac,
mix1.accompaniment.flac, mix1.json, ..., song.json}, OUT/state.json, OUT/stems.json and the
progress table (Traditional Chinese, for the owner) at the repo root.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from make_songs import seed_of  # noqa: E402  (stdlib-only at import time)

W = Path('C:/Users/AFA/urktv-work')
JUDGE = 'vocals_mel_band_roformer.ckpt'
MAX_LEAK_VOCALS, MAX_LEAK_ACC = -25.0, -30.0  # the is_clean() limits, repeated for the retry rule
STEM = {'inst': ('accompaniment', 'inst'), 'lego': ('vocals', 'lego')}
STAGE_ZH = {'lyrics': 'AI 寫歌詞', 'inst': '生成伴奏', 'lego': '生成人聲', 'check': '檢查人聲和伴奏乾不乾淨',
            'mix': '混成成品', 'start': '準備開始'}
KEEP_LINE = re.compile(r'^\[\d\d:\d\d:\d\d\] |Traceback|Error')
MIN_FREE_GB = 15

LOG_FILE = None


def log(msg: str) -> None:
    line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def child_line(line: str) -> None:
    print('    ' + line, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write('    ' + line + '\n')


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # someone has the file open (Windows); try again shortly
            time.sleep(0.5)
    os.replace(tmp, path)


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return default
    except (json.JSONDecodeError, UnicodeDecodeError):
        log(f'{path.name} is unreadable (killed while writing?), starting it again')
        path.unlink(missing_ok=True)
        return default


# ---------- Windows process helpers ----------

def _k32():
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.restype = ctypes.c_void_p
    k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    k.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
    k.CreateJobObjectW.restype = ctypes.c_void_p
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k.GetCurrentProcess.restype = ctypes.c_void_p
    return k


def python_alive(pid: int | None) -> bool:
    """True if pid is a running python.exe (a reused pid of another program does not count)."""
    if not pid:
        return False
    k = _k32()
    h = k.OpenProcess(0x1000, 0, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = ctypes.c_uint32()
        if not k.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != 259:  # STILL_ACTIVE
            return False
        buf = ctypes.create_unicode_buffer(1024)
        size = ctypes.c_uint32(1024)
        if not k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return False
        return buf.value.lower().endswith('python.exe')
    finally:
        k.CloseHandle(h)


def kill_tree(pid: int) -> None:
    subprocess.run(['taskkill', '/T', '/F', '/PID', str(pid)], capture_output=True)


_JOB = None


def join_kill_job() -> None:
    """Put this process in a job that kills every member when the last handle closes, i.e. when this
    process dies however it dies.  Children started later are members too."""
    global _JOB
    try:
        class Basic(ctypes.Structure):
            _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                        ('LimitFlags', ctypes.c_uint32), ('MinimumWorkingSetSize', ctypes.c_size_t),
                        ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', ctypes.c_uint32),
                        ('Affinity', ctypes.c_size_t), ('PriorityClass', ctypes.c_uint32), ('SchedulingClass', ctypes.c_uint32)]

        class Io(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ('r', 'w', 'o', 'rt', 'wt', 'ot')]

        class Ext(ctypes.Structure):
            _fields_ = [('Basic', Basic), ('Io', Io), ('ProcessMemoryLimit', ctypes.c_size_t),
                        ('JobMemoryLimit', ctypes.c_size_t), ('PeakProcessMemoryUsed', ctypes.c_size_t),
                        ('PeakJobMemoryUsed', ctypes.c_size_t)]
        k = _k32()
        job = k.CreateJobObjectW(None, None)
        info = Ext()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if job and k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) \
                and k.AssignProcessToJobObject(job, k.GetCurrentProcess()):
            _JOB = job
            return
        log(f'warning: could not set up the kill-with-parent job (error {ctypes.get_last_error()})')
    except Exception as e:  # not fatal: the lock file still records the child pid
        log(f'warning: kill-with-parent job: {e}')


def keep_awake() -> None:
    """Ask Windows not to go to sleep while the factory runs (cleared automatically when it exits)."""
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


class Lock:
    def __init__(self, path: Path):
        self.path = path
        self.data = {'pid': os.getpid(), 'child': None, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}

    def acquire(self) -> None:
        old = read_json(self.path, None) if self.path.exists() else None
        if old is not None:
            if old.get('pid') != os.getpid() and python_alive(old.get('pid')):
                sys.exit(f'another factory is already running (pid {old["pid"]}); not starting a second one')
            if python_alive(old.get('child')):
                log(f'a child of the stopped factory is still running (pid {old["child"]}), stopping it')
                kill_tree(old['child'])
                time.sleep(3)
            log(f'stale lock from pid {old.get("pid")} removed')
            self.path.unlink(missing_ok=True)
        fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(self.data, f)

    def set_child(self, pid: int | None) -> None:
        self.data['child'] = pid
        write_atomic(self.path, json.dumps(self.data))

    def release(self) -> None:
        self.path.unlink(missing_ok=True)


# ---------- the factory ----------

class Factory:
    def __init__(self, args):
        self.a = args
        self.out: Path = args.out
        self.state_path = self.out / 'state.json'
        self.work_report = self.out / 'stems_work.json'
        self.report_path = self.out / 'stems.json'
        self.lock = Lock(self.out / 'factory.lock')
        self.env = dict(os.environ, PYTHONIOENCODING='utf-8',
                        PATH=str(args.ffmpeg_dir) + os.pathsep + os.environ.get('PATH', ''))
        self.systemic = 0
        self.t_mark = time.time()
        self.stage = 'start'
        self.stage_n = 0

    # ----- state -----
    def load_state(self) -> None:
        self.s = read_json(self.state_path, None) or {
            'version': 1, 'round': 0, 'active_seconds': 0.0, 'songs': {}, 'timing': {}, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
        self.s['target'] = self.a.target

    def save(self) -> None:
        now = time.time()
        self.s['active_seconds'] = round(self.s['active_seconds'] + now - self.t_mark, 1)
        self.t_mark = now
        self.s['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        write_atomic(self.state_path, json.dumps(self.s, ensure_ascii=False, indent=1))

    def songs(self, status: str) -> list[str]:
        return sorted(i for i, x in self.s['songs'].items() if x['status'] == status)

    def n_done(self) -> int:
        return sum(1 for x in self.s['songs'].values() if x['status'] == 'qualified' and x.get('done'))

    def add_timing(self, stage: str, seconds: float, n: int) -> None:
        t = self.s['timing'].setdefault(stage, {'seconds': 0.0, 'songs': 0, 'runs': 0})
        t['seconds'] = round(t['seconds'] + seconds, 1)
        t['songs'] += n
        t['runs'] += 1

    # ----- progress table -----
    def set_stage(self, stage: str, n: int = 0) -> None:
        self.stage, self.stage_n = stage, n
        self.save()
        self.write_table()

    def write_table(self, status: str = 'running', note: str = '') -> None:
        target = self.a.target
        q = self.n_done()
        q_all = len(self.songs('qualified'))
        rej = len(self.songs('rejected'))
        finished = q_all + rej
        rate = f'{100 * q_all / finished:.0f}%（判定完的 {finished} 首裡有 {q_all} 首合格）' if finished else '還沒有歌判定完'
        if q:
            per = self.s['active_seconds'] / q
            left = max(target - q, 0) * per / 3600
            avg = f'約 {per / 60:.1f} 分鐘（含不合格重試、丟掉的時間）'
            eta = f'約 {left:.1f} 小時（電腦一直開著、沒有關機的話）' if left > 0 else '0'
        else:
            avg = eta = '還在估算（要等第一首合格的歌做完）'
        if status == 'running':
            label = f'準備第 {self.s["round"] + 1} 輪' if self.stage == 'lyrics' else f'第 {self.s["round"]} 輪'
            now = f'{label}：{STAGE_ZH.get(self.stage, self.stage)}' + (f'（{self.stage_n} 首）' if self.stage_n else '')
        elif status == 'done':
            now = f'全部做完了：{q} 首合格的歌都準備好了'
        elif status == 'paused':
            now = '暫停中（視窗被關掉或按了 Ctrl+C）'
        else:
            now = f'停住了：{note}（請找 Claude 看 logs/factory.log）'
        free = shutil.disk_usage(self.out).free / 2**30
        text = f"""# 生成訓練用的歌：進度表

主流程：**生成** → 混音 → 訓練 → 比對。這張表是第一步「生成」（每首做完會順便混好 {self.a.mixes} 種成品）。

- 更新時間：**{time.strftime('%Y-%m-%d %H:%M')}**
- 合格：**{q} / {target} 首**
- 不合格丟掉：{rej} 首（每首最多試 {self.a.max_takes} 次，人聲或伴奏還是不乾淨才丟）
- 合格率：{rate}
- 平均每首合格的歌花：{avg}
- 預估還要：{eta}
- 現在在做：{now}
- 硬碟還剩：{free:.0f} GB

關機沒關係，重開後雙擊 繼續生成.bat 就會接著跑。

（如果「更新時間」很久沒變，代表現在沒在跑。）
"""
        try:
            write_atomic(self.a.progress, text)
        except OSError as e:
            log(f'could not write the progress table: {e}')

    # ----- running the tools -----
    def run(self, cmd: list[str], what: str) -> int:
        log(f'run {what}: ' + ' '.join(Path(c).name if i == 1 else c for i, c in enumerate(cmd))[:300])
        tail: deque[str] = deque(maxlen=40)
        p = subprocess.Popen(cmd, cwd=str(HERE), env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', bufsize=1)
        self.lock.set_child(p.pid)
        try:
            for raw in p.stdout:
                for line in raw.replace('\r', '\n').splitlines():
                    line = line.rstrip()
                    if not line:
                        continue
                    tail.append(line)
                    if KEEP_LINE.search(line):
                        child_line(line)
            rc = p.wait()
        finally:
            if p.poll() is None:
                kill_tree(p.pid)
            self.lock.set_child(None)
        if rc != 0:
            log(f'{what} exited with code {rc}; last lines:')
            for line in tail:
                child_line(line)
        return rc

    def systemic_failure(self, what: str) -> None:
        self.systemic += 1
        log(f'{what} made nothing ({self.systemic} time(s) in a row)')
        if self.systemic >= 3:
            self.write_table('error', f'{STAGE_ZH.get(what, what)}連續 3 次失敗')
            raise SystemExit(2)
        self.write_table('running')
        time.sleep(60)

    # ----- disk checks -----
    def stem_ok(self, sid: str, route: str) -> bool:
        import soundfile as sf

        name, r = STEM[route]
        x = self.s['songs'][sid]
        take = x['acc_take'] if route == 'inst' else x['voc_take']
        d = self.out / sid
        wav, meta_p = d / f'{name}.wav', d / f'{name}.meta.json'
        if not wav.exists() or not meta_p.exists():
            return False
        try:
            meta = json.loads(meta_p.read_text(encoding='utf-8'))
            if meta.get('seed') != seed_of(sid, r, take):
                return False
            info = sf.info(str(wav))
            if info.frames < 10 * info.samplerate or abs(info.frames / info.samplerate - float(meta['seconds'])) > 0.5:
                return False
            with sf.SoundFile(str(wav)) as f:  # the very end must read back
                f.seek(info.frames - 2048)
                if len(f.read(2048)) < 2048:
                    return False
        except Exception:
            return False
        if route == 'lego':  # a vocal is only valid if it was sung over the current accompaniment
            acc_meta = d / 'accompaniment.meta.json'
            if not acc_meta.exists() or meta_p.stat().st_mtime < acc_meta.stat().st_mtime:
                return False
        return True

    def clear_stem(self, sid: str, name: str) -> None:
        d = self.out / sid
        for p in d.glob(f'{name}.*'):
            p.unlink(missing_ok=True)

    # ----- stages -----
    def ensure_lyrics(self, need: int) -> list[str]:
        """Lyric ids not used yet, at least `need` of them if the LM can write them."""
        def unused() -> list[str]:
            ids = sorted(p.stem for p in self.a.lyrics.glob(f'{self.a.prefix}-*.json'))
            return [i for i in ids if i not in self.s['songs']]

        free = unused()
        tries = 0
        while len(free) < need:
            nums = [int(m.group(1)) for p in self.a.lyrics.glob(f'{self.a.prefix}-*.json')
                    if (m := re.search(r'-(\d+)$', p.stem))]
            n = max(nums, default=0) + max(self.a.lyrics_batch, math.ceil((need - len(free)) * 2.5))
            self.set_stage('lyrics', n - max(nums, default=0))
            t0 = time.time()
            rc = self.run([str(self.a.ace_python), str(HERE / 'make_lyrics.py'), '--ace', str(self.a.ace),
                           '--lang', 'cmn', '--n', str(n), '--prefix', self.a.prefix, '--out', str(self.a.lyrics)], 'lyrics')
            before = len(free)
            free = unused()
            self.add_timing('lyrics', time.time() - t0, len(free) - before)
            self.save()
            if len(free) == before:
                tries += 1
                if rc != 0 or tries >= 2:
                    self.systemic_failure('lyrics')
            else:
                self.systemic = 0
        return free[:need]

    def gen(self, route: str, ids: list[str]) -> None:
        if not ids:
            return
        name = STEM[route][0]
        take_key = 'acc_take' if route == 'inst' else 'voc_take'
        for sid in ids:  # stale or half-written files go first; a new accompaniment makes the vocal stale too
            self.clear_stem(sid, name)
            if route == 'inst':
                self.clear_stem(sid, 'vocals')
        groups: dict[int, list[str]] = {}
        for sid in ids:
            groups.setdefault(self.s['songs'][sid][take_key], []).append(sid)
        self.set_stage(route, len(ids))
        for take, group in sorted(groups.items()):
            t0 = time.time()
            rc = self.run([str(self.a.ace_python), str(HERE / 'make_songs.py'), '--ace', str(self.a.ace),
                           '--route', route, '--lyrics', str(self.a.lyrics), '--out', str(self.out),
                           '--only', ','.join(group), '--take', str(take), '--force', '--recipe', self.a.recipe],
                          f'{route} take {take}')
            made = [sid for sid in group if self.stem_ok(sid, route)]
            self.add_timing(route, time.time() - t0, len(made))
            if not made and rc != 0:
                self.save()
                self.systemic_failure(route)
                continue
            self.systemic = 0
            for sid in group:
                if sid in made:
                    continue
                x = self.s['songs'][sid]
                x['gen_fail'] = x.get('gen_fail', 0) + 1
                log(f'{sid}: {name} not made ({x["gen_fail"]} time(s))')
                if x['gen_fail'] >= 2:
                    self.reject(sid, f'{name} generation failed twice')
            self.save()

    def check(self, ids: list[str]) -> None:
        if not ids:
            return
        seeds = {sid: [seed_of(sid, 'inst', self.s['songs'][sid]['acc_take']),
                       seed_of(sid, 'lego', self.s['songs'][sid]['voc_take'])] for sid in ids}
        work = read_json(self.work_report, {})
        for sid in ids:  # a row judged for an older take is stale: drop it
            if work.get(sid, {}).get('seeds') != seeds[sid]:
                work[sid] = {'seeds': seeds[sid]}
        write_atomic(self.work_report, json.dumps(work, ensure_ascii=False, indent=1))
        self.set_stage('check', len(ids))
        t0 = time.time()
        rc = self.run([str(self.a.eval_python), str(HERE / 'check_stems.py'), '--songs', str(self.out),
                       '--model-dir', str(self.a.model_dir), '--judges', JUDGE, '--out', str(self.work_report),
                       '--only', ','.join(ids)], 'check')
        work = read_json(self.work_report, {})
        report = read_json(self.report_path, {})
        judged = []
        for sid in ids:
            row = work.get(sid, {})
            r = row.get('judges', {}).get(JUDGE)
            if not r or row.get('seeds') != seeds[sid]:
                continue
            judged.append(sid)
            self.verdict(sid, r)
            v = self.s['songs'][sid]['verdicts'][-1]
            report[sid] = dict(row, acc_take=v['acc_take'], voc_take=v['voc_take'])
        self.add_timing('check', time.time() - t0, len(judged))
        write_atomic(self.report_path, json.dumps(report, ensure_ascii=False, indent=1))
        for sid in judged:
            work.pop(sid, None)
        write_atomic(self.work_report, json.dumps(work, ensure_ascii=False, indent=1))
        self.save()
        if not judged:
            if rc != 0:
                self.systemic_failure('check')
            else:  # ran fine but judged nothing: count against the songs so a bad file cannot loop forever
                for sid in ids:
                    x = self.s['songs'][sid]
                    x['check_fail'] = x.get('check_fail', 0) + 1
                    if x['check_fail'] >= 2:
                        self.reject(sid, 'stem check failed twice')
                self.save()
        else:
            self.systemic = 0

    def verdict(self, sid: str, r: dict) -> None:
        x = self.s['songs'][sid]
        lv, la = r['leak_in_vocals_db'], r['leak_in_acc_db']
        voc_bad, acc_bad = lv > MAX_LEAK_VOCALS, la > MAX_LEAK_ACC
        x['verdicts'].append({'acc_take': x['acc_take'], 'voc_take': x['voc_take'],
                              'leak_in_vocals_db': lv, 'leak_in_acc_db': la, 'clean': not (voc_bad or acc_bad)})
        if not (voc_bad or acc_bad):
            x['status'] = 'qualified'
            log(f'{sid}: clean (vocals {lv} dB, accompaniment {la} dB) after {x["takes"]} take(s)')
            return
        if x['takes'] >= self.a.max_takes:
            self.reject(sid, f'unclean after {x["takes"]} takes (vocals {lv} dB, accompaniment {la} dB)')
            return
        k = x['takes']
        x['takes'] += 1
        x['voc_take'] = k
        if acc_bad:
            x['acc_take'] = k
        log(f'{sid}: unclean (vocals {lv} dB, accompaniment {la} dB), take {k}: '
            + ('both stems again' if acc_bad else 'vocal again'))

    def reject(self, sid: str, why: str) -> None:
        x = self.s['songs'][sid]
        x['status'], x['reason'] = 'rejected', why
        shutil.rmtree(self.out / sid, ignore_errors=True)
        log(f'{sid}: rejected, {why}')

    def finish(self) -> None:
        """Remixes, lyrics.json and song.json for qualified songs that are not finished yet (CPU)."""
        import numpy as np
        import soundfile as sf
        from remix import SR, find_ffmpeg, load, remix, rms_db

        todo = [sid for sid in self.songs('qualified') if not self.s['songs'][sid].get('done')]
        if not todo:
            return
        self.set_stage('mix', len(todo))
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            log('warning: ffmpeg not found, remixes get no codec step')
        for sid in todo:
            x = self.s['songs'][sid]
            d = self.out / sid
            t0 = time.time()
            try:
                if not (self.stem_ok(sid, 'inst') and self.stem_ok(sid, 'lego')):
                    raise RuntimeError('stems missing or damaged')
                (d / 'song.json').unlink(missing_ok=True)
                vocals, acc = load(d / 'vocals.wav'), load(d / 'accompaniment.wav')
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'{sid}|{x["acc_take"]}|{x["voc_take"]}|mix'.encode()).digest()[:8], 'big'))
                mixes = []
                for m in range(1, self.a.mixes + 1):
                    o = remix(vocals, acc, rng, ffmpeg=ffmpeg)
                    for part, suffix in (('mix', ''), ('vocals', '.vocals'), ('accompaniment', '.accompaniment')):
                        sf.write(str(d / f'mix{m}{suffix}.flac'), o[part], SR, subtype='PCM_16')
                    residual = rms_db(o['mix'] - o['vocals'] - o['accompaniment']) - rms_db(o['mix'])
                    info = {'mix': f'mix{m}.flac', 'vocals': f'mix{m}.vocals.flac', 'accompaniment': f'mix{m}.accompaniment.flac',
                            'peak': round(float(np.abs(o['mix']).max()), 3), 'answers_vs_mix_db': round(residual, 1), **o['params']}
                    (d / f'mix{m}.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
                    mixes.append(info['mix'])
                shutil.copyfile(self.a.lyrics / f'{sid}.json', d / 'lyrics.json')
                song = {'id': sid, 'lyrics': 'lyrics.json', 'vocals': 'vocals.wav', 'accompaniment': 'accompaniment.wav',
                        'timing': 'vocals.timing.json' if (d / 'vocals.timing.json').exists() else None, 'mixes': mixes,
                        'takes': x['takes'], 'acc_take': x['acc_take'], 'voc_take': x['voc_take'],
                        'acc_seed': seed_of(sid, 'inst', x['acc_take']), 'voc_seed': seed_of(sid, 'lego', x['voc_take']),
                        'judge': JUDGE, 'check': x['verdicts'][-1], 'recipe': self.a.recipe, 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
                write_atomic(d / 'song.json', json.dumps(song, ensure_ascii=False, indent=1))
                x['done'] = True
                self.add_timing('mix', time.time() - t0, 1)
                log(f'{sid}: finished ({self.a.mixes} remixes in {time.time() - t0:.0f} s), {self.n_done()} / {self.a.target} qualified')
            except Exception as e:
                x['mix_fail'] = x.get('mix_fail', 0) + 1
                log(f'{sid}: finishing failed: {type(e).__name__}: {e}')
                if x['mix_fail'] >= 2:
                    self.reject(sid, f'finishing failed: {e}')
            self.save()
            self.write_table()

    def process_round(self) -> None:
        while True:
            self.finish()
            live = self.songs('working')
            if not live:
                return
            if shutil.disk_usage(self.out).free < MIN_FREE_GB * 2**30:
                self.write_table('error', f'硬碟剩不到 {MIN_FREE_GB} GB')
                raise SystemExit(3)
            self.gen('inst', [i for i in live if not self.stem_ok(i, 'inst')])
            live = self.songs('working')
            self.gen('lego', [i for i in live if self.stem_ok(i, 'inst') and not self.stem_ok(i, 'lego')])
            live = self.songs('working')
            self.check([i for i in live if self.stem_ok(i, 'inst') and self.stem_ok(i, 'lego')])

    def plan_round(self) -> None:
        """Start a new round with enough fresh songs to reach the target at the pass rate seen so far."""
        working = self.songs('working')
        q, rej = len(self.songs('qualified')), len(self.songs('rejected'))
        rate = q / (q + rej) if q + rej >= 10 else 0.6
        want = min(self.a.round_size, math.ceil((self.a.target - q) / max(rate, 0.2)))
        add = want - len(working)
        if add <= 0:
            return
        new = self.ensure_lyrics(add)
        if not new:
            return
        self.s['round'] += 1
        for sid in new:
            self.s['songs'][sid] = {'status': 'working', 'round': self.s['round'], 'takes': 1, 'acc_take': 0,
                                    'voc_take': 0, 'verdicts': []}
        log(f'round {self.s["round"]}: {len(new)} new songs ({new[0]} .. {new[-1]}), {len(working)} carried over')
        self.save()

    def main(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock.acquire()
        try:
            self.load_state()
            self.t_mark = time.time()
            log(f'factory start: target {self.a.target}, round size {self.a.round_size}, out {self.out}; '
                f'{self.n_done()} qualified, {len(self.songs("rejected"))} rejected, {len(self.songs("working"))} in progress')
            self.set_stage('start')
            while True:
                self.finish()
                if self.n_done() >= self.a.target:
                    break
                self.plan_round()
                self.process_round()
            self.save()
            t = self.s['timing']
            log(f'done: {self.n_done()} qualified, {len(self.songs("rejected"))} rejected, '
                f'{self.s["active_seconds"] / 3600:.2f} h of running; timing {json.dumps(t)}')
            self.write_table('done')
        except KeyboardInterrupt:
            log('stopped by Ctrl+C / window close')
            self.save()
            self.write_table('paused')
            raise SystemExit(1)
        finally:
            self.lock.release()


def main() -> None:
    global LOG_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', type=int, default=500, help='qualified songs wanted')
    ap.add_argument('--round-size', type=int, default=40)
    ap.add_argument('--max-takes', type=int, default=3)
    ap.add_argument('--recipe', default='v2', choices=['v1', 'v2'],
                    help="make_songs.py stem settings: v2 (default since 2026-12-06) or v1 (the old ones)")
    ap.add_argument('--mixes', type=int, default=3, help='random remixes per qualified song')
    ap.add_argument('--out', type=Path, default=W / 'songs/cmn-v1')
    ap.add_argument('--lyrics', type=Path, default=W / 'lyrics/cmnA')
    ap.add_argument('--prefix', default='cmnA')
    ap.add_argument('--lyrics-batch', type=int, default=200, help='least number of new lyric ids per top-up')
    ap.add_argument('--progress', type=Path, default=REPO / '進度表.md')
    ap.add_argument('--log', type=Path, default=None, help='also append everything to this file')
    ap.add_argument('--hello', action='store_true', help='print the owner-facing messages (used by 繼續生成.bat)')
    ap.add_argument('--ace', type=Path, default=W / 'code/ACE-Step-1.5')
    ap.add_argument('--ace-python', type=Path, default=W / 'code/ACE-Step-1.5/.venv/Scripts/python.exe')
    ap.add_argument('--eval-python', type=Path, default=Path(sys.executable))
    ap.add_argument('--model-dir', type=Path, default=W / 'models/sep')
    ap.add_argument('--ffmpeg-dir', type=Path, default=W / 'tools/ffmpeg/bin')
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        LOG_FILE = args.log
    os.environ['PATH'] = str(args.ffmpeg_dir) + os.pathsep + os.environ.get('PATH', '')
    join_kill_job()
    keep_awake()
    if not args.hello:
        Factory(args).main()
        return
    # Started from 繼續生成.bat: plain words for the owner (kept out of the .bat, where cmd mangles UTF-8 lines).
    print('正在生成訓練用的歌。視窗開著就會一直跑；關掉視窗或關機都沒關係，下次雙擊就接著跑。')
    print(f'進度請看：{args.progress}\n', flush=True)
    code = 1
    try:
        Factory(args).main()
        code = 0
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int) and e.code:
            print(e.code)
    finally:
        print('\n全部做完了。' if code == 0 else
              f'\n停下來了（代碼 {code}）。可以再雙擊一次接著跑；一直停住就請 Claude 看 logs\\factory.log。')
        print('按任意鍵關閉視窗。', flush=True)
    sys.exit(code)


if __name__ == '__main__':
    main()
