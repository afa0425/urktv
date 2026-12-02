import { describe, expect, it } from 'vitest';
import { charTokens, ctcAlign, parseTokens } from './ctcAlign';

const enc = (ch: string) => {
  const P = [...Array(32)].map((_, i) => 256 + i).concat([...Array(95)].map((_, i) => 32 + i), [...Array(18)].map((_, i) => 288 + i), [...Array(11)].map((_, i) => 308 + i), [...Array(8)].map((_, i) => 321 + i), [...Array(53)].map((_, i) => 330 + i), [...Array(39)].map((_, i) => 384 + i));
  return [...new TextEncoder().encode(ch)].map((b) => String.fromCharCode(P[b])).join('');
};

describe('forced alignment', () => {
  it('reads the byte-level tokens: whole characters, else their bytes', () => {
    const txt = ['<blk> 0', '<sos/eos> 1', '<unk> 2', `▁${enc('我')} 3`, `${enc('你')} 4`, ...[...new TextEncoder().encode('鬱')].map((_b, i) => `${enc('鬱')[i]} ${10 + i}`)].join('\n');
    const v = parseTokens(txt);
    expect(charTokens('我', v)).toEqual([3]);
    expect(charTokens('你', v)).toEqual([4]);
    expect(charTokens('鬱', v)).toEqual([10, 11, 12]);
    expect(charTokens('a', v)).toBeNull();
  });
  it('finds where each token is said', () => {
    // 3 tokens (cols 1..3) said at frames 5, 12, 20 of 30; blank elsewhere
    const F = 30;
    const C = 4;
    const lp = new Float32Array(F * C).fill(-8);
    const at = [5, 12, 20];
    for (let t = 0; t < F; t++) {
      const k = at.indexOf(t);
      if (k >= 0) lp[t * C + 1 + k] = -0.05;
      else lp[t * C] = -0.05;
    }
    const r = ctcAlign(lp, F, C, [1, 2, 3])!;
    expect(r.spans.map((s) => s![0])).toEqual(at);
    expect(r.conf).toBeGreaterThan(-0.5);
  });
  it('the same token twice needs a blank between', () => {
    const F = 12;
    const C = 2;
    const lp = new Float32Array(F * C).fill(-8);
    for (let t = 0; t < F; t++) lp[t * C + (t === 3 || t === 8 ? 1 : 0)] = -0.05;
    const r = ctcAlign(lp, F, C, [1, 1])!;
    expect(r.spans.map((s) => s![0])).toEqual([3, 8]);
  });
});
