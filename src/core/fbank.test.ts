import { describe, expect, it } from 'vitest';
import { fbank } from './fbank';

describe('speech features', () => {
  it('a tone lands in the right band and has the right frame count', () => {
    const x = new Float32Array(16000);
    for (let i = 0; i < x.length; i++) x[i] = 0.5 * Math.sin((2 * Math.PI * 1000 * i) / 16000);
    const { data, frames } = fbank(x);
    expect(frames).toBe(100);
    const row = data.subarray(50 * 80, 51 * 80);
    let best = 0;
    for (let b = 1; b < 80; b++) if (row[b] > row[best]) best = b;
    // 1 kHz on this mel scale (20 Hz – 7.6 kHz, 80 bands) is band 26 or so
    expect(best).toBeGreaterThan(22);
    expect(best).toBeLessThan(30);
  });
});
