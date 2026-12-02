// Lyrics that follow the singer. A lyric file is timed to one recording; an MV of the same song often
// has a longer intro or interlude, so one shift for the whole song goes wrong part-way. Here each
// line that starts after a breath is moved to where the original singer (the separated vocal, known
// a few seconds before the picture gets there) really starts singing; the shift found carries on to
// the lines after it.
export interface Sung {
  start: number;
  end: number;
}

/** Where singing starts after a pause of `gap` seconds, counting only real singing (not one stray sound). */
export function sungOnsets(notes: Sung[], gap = 0.35): number[] {
  const out: number[] = [];
  let prevEnd = -Infinity;
  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    if (n.start - prevEnd >= gap) {
      let sung = 0;
      for (let k = i; k < notes.length && notes[k].start < n.start + 3; k++) sung += Math.min(notes[k].end, n.start + 3) - notes[k].start;
      if (sung >= 0.8) out.push(n.start);
    }
    prevEnd = n.end;
  }
  return out;
}

/**
 * The shift of every line (media seconds = line time + shift). `off0` is the shift of the whole
 * song found so far; `heard` is the stretch of the song whose vocal is known; `range` is how far the
 * shift may go in all (an MV cannot have more extra than its extra length).
 */
export function followLines(
  lines: { start: number; end: number }[],
  off0: number,
  notes: Sung[],
  heard: [number, number],
  range: [number, number] = [-60, 60],
): number[] {
  const ons = sungOnsets(notes);
  const [from, edge] = heard;
  const clamp = (o: number) => Math.max(range[0], Math.min(range[1], o));
  const singingIn = (a: number, b: number) => notes.some((n) => n.end > a && n.start < b);
  let off = off0;
  const out: number[] = [];
  lines.forEach((l, j) => {
    const pause = j > 0 ? l.start - lines[j - 1].end : 99;
    const e = l.start + off;
    // only a line sung after a breath has a start that can be heard
    if (pause >= 0.35 && e - 2.5 >= from && e <= edge) {
      const far = pause >= 4; // after an interlude (or the intro): this is where an MV differs
      const w = far ? 2.5 : Math.min(1.2, Math.max(0.4, pause * 0.8));
      let best: number | null = null;
      for (const o of ons) if (Math.abs(o - e) <= w && (best === null || Math.abs(o - e) < Math.abs(best - e))) best = o;
      if (best === null && far && !singingIn(e - 1, Math.min(edge, e + 2.5))) {
        // nobody sings where the line should be: the interlude is longer here. The line waits for
        // the next singing, or for as far as the song has been heard
        const next = ons.find((o) => o > e + 2.5);
        best = next ?? (edge > e + 1 ? edge : null);
      }
      if (best !== null) off = clamp(best - l.start);
    }
    out.push(off);
  });
  return out;
}
