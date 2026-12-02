import { describe, expect, it } from 'vitest';
import { followLines, sungOnsets } from './follow';

// a song: 4 lines, an interlude, 4 lines (lyric file times)
const lines = [10, 14, 18, 22, 40, 44, 48, 52].map((s) => ({ start: s, end: s + 3.5 }));
/** the singer in an MV: `intro` seconds more at the front, `mid` seconds more in the interlude */
const sing = (intro: number, mid: number) =>
  lines.flatMap((l, j) => {
    const s = l.start + intro + (j >= 4 ? mid : 0);
    return [0, 0.9, 1.8, 2.7].map((d) => ({ start: s + d, end: s + d + 0.8 }));
  });

describe('lyrics following the singer', () => {
  it('finds where singing starts', () => {
    expect(sungOnsets(sing(0, 0)).length).toBe(8);
    expect(sungOnsets([{ start: 5, end: 5.2 }])).toEqual([]); // one stray sound is not singing
  });
  it('leaves a song that already fits alone', () => {
    const o = followLines(lines, 0, sing(0, 0), [0, 60]);
    o.forEach((x) => expect(Math.abs(x)).toBeLessThan(0.05));
  });
  it('carries on through an interlude the MV made longer', () => {
    const o = followLines(lines, 20, sing(20, 12), [0, 90], [-3, 40]);
    expect(o[3]).toBeCloseTo(20, 1);
    expect(o[4]).toBeCloseTo(32, 1);
    expect(o[7]).toBeCloseTo(32, 1);
  });
  it('corrects a first guess that was a little off', () => {
    const o = followLines(lines, 1.8, sing(0, 0), [0, 60]);
    expect(Math.abs(o[0])).toBeLessThan(0.05);
  });
  it('makes a line wait while the interlude is still going on', () => {
    const heardTo = 46; // the second half would start at 40, nobody sings yet at 46
    const o = followLines(lines, 0, sing(0, 12).filter((n) => n.end < heardTo), [0, heardTo]);
    expect(o[4]).toBeCloseTo(6, 1);
  });
  it('does not touch lines it has not heard', () => {
    const o = followLines(lines, 3, sing(20, 0), [0, 5]);
    expect(o).toEqual(lines.map(() => 3));
  });
  it('stays inside what the MV can be', () => {
    const o = followLines(lines, 0, sing(0, 30), [0, 120], [-3, 10]);
    expect(Math.max(...o)).toBeLessThanOrEqual(10);
  });
});
