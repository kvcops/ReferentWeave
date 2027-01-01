import { X } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { getDocument } from "./api";
import { IconButton } from "./Library";
import { linkKey, PassageText } from "./Passage";
import { type Mark, threadOf } from "./segments";
import type { FullDoc, Link } from "./types";

interface Props {
  id: string;
  /** Changes when the document was indexed again. */
  revision: string;
  target: { start: number; end: number } | null;
  onClose(): void;
}

export function Reader({ id, revision, target, onClose }: Props) {
  const [doc, setDoc] = useState<FullDoc | null>(null);
  const [error, setError] = useState("");
  const [active, setActive] = useState<Link | null>(null);
  const [path, setPath] = useState("");
  const scroller = useRef<HTMLDivElement>(null);
  const sheet = useRef<HTMLDivElement>(null);

  // biome-ignore lint/correctness/useExhaustiveDependencies: revision forces a reload
  useEffect(() => {
    const ctl = new AbortController();
    setDoc(null);
    setError("");
    setActive(null);
    getDocument(id, ctl.signal).then(setDoc, (e) => {
      if (!ctl.signal.aborted) setError(e instanceof Error ? e.message : "The document could not be opened.");
    });
    return () => ctl.abort();
  }, [id, revision]);

  const marks = useMemo(() => {
    const perPassage: Mark[][] = [];
    if (!doc) return perPassage;
    const links = doc.passages.flatMap((p) => p.links).filter((l) => l.kind !== "table_header");
    const ants = [...new Map(links.map((l) => [l.ant_start, l])).values()].sort(
      (a, b) => a.ant_start - b.ant_start,
    );
    for (const p of doc.passages) {
      const list: Mark[] = p.links
        .filter((l) => l.kind !== "table_header")
        .map((link) => ({ start: link.ref_start, end: link.ref_end, role: "ref", link }));
      for (const link of ants)
        if (link.ant_start < p.end && link.ant_end > p.start)
          list.push({ start: link.ant_start, end: link.ant_end, role: "ant", link });
      if (target && target.start < p.end && target.end > p.start) list.push({ ...target, role: "quote" });
      perPassage.push(list);
    }
    return perPassage;
  }, [doc, target]);

  useEffect(() => {
    if (!doc || !target) return;
    const p = doc.passages.find((x) => target.start >= x.start && target.start < x.end);
    if (p) document.getElementById(`p${p.id}`)?.scrollIntoView({ block: "center" });
  }, [doc, target]);

  const draw = useCallback(() => {
    const box = sheet.current;
    if (!box || !active) return setPath("");
    const from = box.querySelector(`[data-ref="${linkKey(active)}"]`);
    const to = box.querySelector(`[data-ant="${active.ant_start}"]`);
    if (!from || !to) return setPath("");
    const o = box.getBoundingClientRect();
    const a = from.getClientRects()[0] ?? from.getBoundingClientRect();
    const b = to.getClientRects()[0] ?? to.getBoundingClientRect();
    const [x1, y1, x2, y2] = [a.left - o.left, a.bottom - o.top + 1, b.left - o.left, b.bottom - o.top + 1];
    // Leave the word, run up the margin, arrive at the name.
    const m = 12;
    const r = Math.min(14, Math.abs(y1 - y2) / 2);
    const s = Math.sign(y2 - y1) || -1;
    setPath(
      `M${x1} ${y1} H${m + r} Q${m} ${y1} ${m} ${y1 + s * r} V${y2 - s * r} Q${m} ${y2} ${m + r} ${y2} H${x2}`,
    );
  }, [active]);

  useLayoutEffect(draw, [draw]);
  useEffect(() => {
    if (!sheet.current) return;
    const ro = new ResizeObserver(draw);
    ro.observe(sheet.current);
    return () => ro.disconnect();
  }, [draw]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === "Escape" && setActive(null);
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, []);

  const jump = (start: number) =>
    sheet.current?.querySelector(`[data-ant="${start}"]`)?.scrollIntoView({ block: "center" });

  return (
    <section aria-label="Document" className="flex h-full min-h-0 flex-col bg-sheet">
      <header className="flex items-center gap-3 border-b border-rule px-5 py-3">
        <h2 className="min-w-0 flex-1 truncate font-semibold">
          {doc?.name ?? (error ? "Document" : "Opening")}
        </h2>
        <IconButton label="Close document" onClick={onClose}>
          <X aria-hidden size={18} />
        </IconButton>
      </header>
      <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto">
        {error && <p className="p-5 text-bad">{error}</p>}
        <div ref={sheet} className="relative mx-auto max-w-[44rem] py-6 pr-5 pl-10">
          {path && active && (
            <svg
              aria-hidden
              className={`thread-${threadOf(active)} pointer-events-none absolute inset-0 size-full`}
            >
              <path
                key={linkKey(active)}
                className="pull"
                d={path}
                pathLength={1}
                fill="none"
                stroke="var(--thread)"
                strokeWidth={2}
              />
            </svg>
          )}
          {doc?.passages.map((p, i) => (
            <div
              key={p.id}
              id={`p${p.id}`}
              className="lazy pb-5 font-read text-[1.09rem] leading-[1.65] whitespace-pre-wrap"
            >
              {p.page && p.page !== doc.passages[i - 1]?.page ? (
                <span className="block pb-1 font-sans text-xs text-soft">Page {p.page}</span>
              ) : null}
              <PassageText
                text={p.text}
                base={p.start}
                marks={marks[i] ?? []}
                active={active}
                onLink={(l) => setActive((cur) => (cur && linkKey(cur) === linkKey(l) ? null : l))}
              />
            </div>
          ))}
        </div>
      </div>
      {active && (
        <div
          aria-live="polite"
          className={`thread-${threadOf(active)} flex items-center gap-4 border-t-2 border-(--thread) px-5 py-3`}
        >
          <p className="min-w-0 flex-1 text-sm">
            <span className="ref">{active.ref}</span> refers to <strong>{active.ant}</strong>
            <span className="block text-soft">
              {active.kind === "alias"
                ? "Defined by the author"
                : `${Math.round(active.confidence * 100)}% sure`}
            </span>
          </p>
          <button
            type="button"
            className="shrink-0 text-sm font-semibold text-dye"
            onClick={() => jump(active.ant_start)}
          >
            Show where
          </button>
        </div>
      )}
    </section>
  );
}
