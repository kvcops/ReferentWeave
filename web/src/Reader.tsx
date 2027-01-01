import { X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { getDocument } from "./api";
import { IconButton } from "./Library";
import { linkKey, PassageText } from "./Passage";
import { type Mark, threadOf } from "./segments";
import { Thread } from "./thread";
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
  const [away, setAway] = useState(false);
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

  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === "Escape" && setActive(null);
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, []);

  const pick = (l: Link) => {
    setAway(false);
    setActive((cur) => (cur && linkKey(cur) === linkKey(l) ? null : l));
  };
  /** Go to where the thing was named, and back again. */
  const jump = (l: Link) => {
    const spot = away ? `[data-ref="${linkKey(l)}"]` : `[data-ant="${l.ant_start}"]`;
    sheet.current?.querySelector(spot)?.scrollIntoView({ block: "center" });
    setAway(!away);
  };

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
          {active && (
            <Thread
              box={sheet}
              from={`[data-ref="${linkKey(active)}"]`}
              to={`[data-ant="${active.ant_start}"]`}
              colour={threadOf(active)}
            />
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
                onLink={pick}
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
            onClick={() => jump(active)}
          >
            {away ? "Back to reference" : "Show where"}
          </button>
        </div>
      )}
    </section>
  );
}
