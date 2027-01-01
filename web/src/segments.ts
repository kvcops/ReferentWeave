import type { Done, Link } from "./types";

export interface Mark {
  start: number;
  end: number;
  role: "ref" | "ant" | "quote";
  link?: Link;
}

export interface Segment {
  start: number;
  text: string;
  marks: Mark[];
}

/**
 * Python counts characters by code point, JavaScript by UTF-16 unit. One emoji
 * would shift every later highlight, so offsets are converted through a table.
 * Returns null when the text needs no conversion.
 */
export function offsetTable(text: string): Uint32Array | null {
  if (!/[\ud800-\udfff]/.test(text)) return null;
  const out = new Uint32Array(text.length + 1);
  let cp = 0;
  let i = 0;
  while (i < text.length) {
    out[cp++] = i;
    i += (text.codePointAt(i) ?? 0) > 0xffff ? 2 : 1;
  }
  out[cp] = i;
  return out.slice(0, cp + 1);
}

/** Cut text at every mark edge, so overlapping and nested marks render correctly. */
export function segment(text: string, base: number, marks: Mark[]): Segment[] {
  const table = offsetTable(text);
  const length = table ? table.length - 1 : text.length;
  const at = (i: number) => (table ? (table[i] ?? text.length) : i);
  const inside = marks.filter((m) => m.start < base + length && m.end > base && m.end > m.start);
  const cuts = new Set([0, length]);
  for (const m of inside) {
    cuts.add(Math.max(0, m.start - base));
    cuts.add(Math.min(length, m.end - base));
  }
  const edges = [...cuts].sort((a, b) => a - b);
  const out: Segment[] = [];
  for (let i = 0; i + 1 < edges.length; i++) {
    const a = edges[i] as number;
    const b = edges[i + 1] as number;
    out.push({
      start: base + a,
      text: text.slice(at(a), at(b)),
      marks: inside.filter((m) => m.start <= base + a && m.end >= base + b),
    });
  }
  return out;
}

export const THREADS = 5;

/** The same antecedent always gets the same thread colour. */
export const threadOf = (link: Link) => (Math.imul(link.ant_start + 1, 2654435761) >>> 0) % THREADS;

export type Piece = { text: string; cite?: number; at?: { start: number; end: number } };

/** Quotes keep their own "[168]" footnotes as text. Only our own numbers become links. */
export function pieces(done: Done | null, draft: string): Piece[] {
  if (done?.mode !== "quotes") return citations(done?.answer ?? draft);
  return done.quotes.flatMap((q, i) => [
    { text: `${i ? " " : ""}${q.text} ` },
    { text: `[${q.n}]`, cite: q.n, at: { start: q.start, end: q.end } },
  ]);
}

/** Split "fact [1][2]." into text and citation pieces. */
export function citations(answer: string): Piece[] {
  return answer
    .split(/(\[\d+\])/)
    .filter(Boolean)
    .map((t) => {
      const m = /^\[(\d+)\]$/.exec(t);
      return m ? { text: t, cite: Number(m[1]) } : { text: t };
    });
}
