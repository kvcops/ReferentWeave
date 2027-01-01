import { describe, expect, it } from "vitest";
import { readEvents } from "./api";
import { citations, type Mark, offsetTable, pieces, segment } from "./segments";
import type { Link } from "./types";

const stream = (...parts: Uint8Array[]) =>
  new ReadableStream<Uint8Array>({
    start(c) {
      for (const p of parts) c.enqueue(p);
      c.close();
    },
  });
const collect = async (s: ReadableStream<Uint8Array>) => {
  const out = [];
  for await (const e of readEvents(s)) out.push(e);
  return out;
};

describe("readEvents", () => {
  const bytes = new TextEncoder().encode(
    ': ping\n\nevent: delta\ndata: "తెలుగు 🧵"\n\nevent: done\r\ndata: {"a":1}\r\n\r\n',
  );
  it("survives a split at every byte, including inside an emoji", async () => {
    const whole = await collect(stream(bytes));
    expect(whole).toEqual([
      { event: "delta", data: "తెలుగు 🧵" },
      { event: "done", data: { a: 1 } },
    ]);
    for (let i = 1; i < bytes.length; i++)
      expect(await collect(stream(bytes.slice(0, i), bytes.slice(i)))).toEqual(whole);
  });
  it("drops an unfinished last event", async () => {
    expect(await collect(stream(new TextEncoder().encode('event: done\ndata: {"a"')))).toEqual([]);
  });
});

describe("segment", () => {
  const link = { ref_start: 0, ant_start: 5 } as Link;
  const mark = (start: number, end: number, role: Mark["role"] = "ref"): Mark => ({ start, end, role, link });
  it("keeps the text intact for nested and overlapping marks", () => {
    const text = "the Panthers and their coach";
    const s = segment(text, 100, [
      mark(100, 112),
      mark(104, 120, "ant"),
      mark(90, 103, "quote"),
      mark(128, 140),
    ]);
    expect(s.map((x) => x.text).join("")).toBe(text);
    expect(s.find((x) => x.start === 104)?.marks).toHaveLength(2);
  });
  it("uses code point offsets after an emoji", () => {
    const s = segment("🧵🧵 It broke", 0, [mark(3, 5)]);
    expect(s.find((x) => x.marks.length)?.text).toBe("It");
    expect(offsetTable("plain")).toBeNull();
  });
  it("handles empty text and empty marks", () => {
    expect(segment("", 0, [mark(0, 0)])).toEqual([]);
    expect(segment("a", 0, [mark(0, 0)])).toHaveLength(1);
  });
});

it("does not turn footnotes of a quoted text into citations", () => {
  const quotes = [
    { n: 2, start: 5, end: 9, text: "Oxygen leaked.[1][169]" },
    { n: 2, start: 20, end: 30, text: "It burned." },
  ];
  const got = pieces({ answer: "", mode: "quotes", cited: [2], quotes, warnings: [] }, "");
  expect(got.filter((p) => p.cite).map((p) => [p.cite, p.at?.start])).toEqual([
    [2, 5],
    [2, 20],
  ]);
  expect(got[0]?.text).toBe("Oxygen leaked.[1][169] ");
});

it("finds citations", () => {
  expect(
    citations("A [1][12]. [x]")
      .filter((p) => p.cite)
      .map((p) => p.cite),
  ).toEqual([1, 12]);
});
