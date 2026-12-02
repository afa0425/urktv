import { describe, expect, it } from 'vitest';
import { LiveNotes } from './liveNotes';

// a KTV lyric file: two verses of 4 lines, 4 characters each, an interlude between them
const lines = [10, 14, 18, 22, 40, 44, 48, 52].map((s) => ({
  start: s,
  end: s + 3.4,
  parts: [0, 0.8, 1.6, 2.4].map((d) => ({ start: s + d, end: s + d + 0.7 })),
}));
/** the separated vocal of an MV: `intro` s more at the front, `mid` s more in the interlude */
function heard(intro: number, mid: number, upTo = 200, noise = 0) {
  const ln = new LiveNotes();
  const hop = 512 / 22050;
  const sung = (t: number) =>
    lines.some((l, j) => {
      const o = intro + (j >= 4 ? mid : 0);
      return l.parts.some((p) => t >= p.start + o && t < p.end + o);
    });
  const n = Math.floor(upTo / hop);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  // noise: a rough separation (music heard as voice, voice missed) in short runs
  let flip = 0;
  const midi = Array.from({ length: n }, (_, k) => {
    if (flip > 0) flip--;
    else if (rnd() < noise / 8) flip = 8;
    const v = sung(k * hop);
    return (flip > 0 ? !v : v) ? 64 : null;
  });
  ln.add(0, hop, midi);
  return ln;
}

describe('KTV lyrics laid over the original singer, verse by verse', () => {
  it('leaves an MV that is the recording alone', () => {
    heard(0, 0).blockOffsets(lines, 0).forEach((o) => expect(Math.abs(o)).toBeLessThan(0.06));
  });
  it('corrects a whole-song shift that is a little off', () => {
    const o = heard(0, 0).blockOffsets(lines, 1.5);
    o.forEach((x) => expect(Math.abs(x)).toBeLessThan(0.06));
  });
  it('follows an MV whose interlude is longer', () => {
    const o = heard(20, 12).blockOffsets(lines, 20, [-3, 40]);
    expect(o[0]).toBeCloseTo(20, 1);
    expect(o[3]).toBeCloseTo(20, 1);
    expect(o[4]).toBeCloseTo(32, 1);
    expect(o[7]).toBeCloseTo(32, 1);
  });
  it('finds a long intro on its own, before the whole-song shift is known', () => {
    const o = heard(20, 0).blockOffsets(lines, 0, [-8, 28]);
    expect(o[0]).toBeCloseTo(20, 1);
  });
  it('keeps the shift for a verse not heard yet', () => {
    const o = heard(20, 12, 45).blockOffsets(lines, 20, [-3, 40]);
    expect(o[4]).toBeCloseTo(20, 1);
  });
  it('copes with a rough separation', () => {
    const o = heard(20, 12, 200, 0.2).blockOffsets(lines, 18, [-3, 40]);
    expect(Math.abs(o[0] - 20)).toBeLessThan(0.3);
    expect(Math.abs(o[4] - 32)).toBeLessThan(0.3);
  });
  it('stays inside what the MV can be', () => {
    const o = heard(0, 30).blockOffsets(lines, 0, [-3, 10]);
    expect(Math.max(...o)).toBeLessThanOrEqual(10);
  });
});
