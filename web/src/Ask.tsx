import { ArrowUp, ChevronDown, Square } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { ask } from "./api";
import { PassageText } from "./Passage";
import { citations, type Mark, threadOf } from "./segments";
import type { Done, Found, Source, Status } from "./types";

interface Turn {
  id: number;
  query: string;
  scope: number;
  found: Found | null;
  draft: string;
  done: Done | null;
  error: string;
}

interface Props {
  status: Status | null;
  readyDocs: number;
  scope: string[];
  onShow(docId: string, start: number, end: number): void;
}

export function Ask({ status, readyDocs, scope, onShow }: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const ctl = useRef<AbortController | null>(null);
  const nextId = useRef(0);
  const last = useRef<HTMLElement>(null);
  const field = useRef<HTMLTextAreaElement>(null);

  useEffect(() => () => ctl.current?.abort(), []);
  const count = turns.length;
  useEffect(() => {
    if (count) last.current?.scrollIntoView({ block: "start" });
  }, [count]);

  const blocked =
    status?.state === "loading"
      ? "Models are loading. The first start downloads about 600 MB."
      : status?.state === "error"
        ? status.error
        : !status
          ? "Connecting to the server."
          : readyDocs === 0
            ? "Add a document first."
            : "";

  async function send(query: string) {
    query = query.trim();
    if (!query || busy || blocked) return;
    const id = nextId.current++;
    const mine = new AbortController();
    ctl.current = mine;
    const patch = (fn: (t: Turn) => Partial<Turn>) =>
      setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...fn(t) } : t)));
    setTurns((all) => [
      ...all,
      { id, query, scope: scope.length, found: null, draft: "", done: null, error: "" },
    ]);
    setText("");
    setBusy(true);
    try {
      await ask(query, scope.length ? scope : null, mine.signal, {
        onSources: (found) => patch(() => ({ found })),
        onDelta: (d) => patch((t) => ({ draft: t.draft + d })),
        onDone: (done) => patch(() => ({ done })),
      });
    } catch (e) {
      const stopped = mine.signal.aborted;
      patch(() => ({
        error: stopped ? "Stopped." : e instanceof Error ? e.message : "Something went wrong.",
      }));
    } finally {
      if (ctl.current === mine) ctl.current = null;
      setBusy(false);
      field.current?.focus();
    }
  }

  return (
    <section aria-label="Ask" className="flex h-full min-h-0 flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[46rem] px-5 py-8">
          {turns.length === 0 ? (
            <Intro />
          ) : (
            turns.map((t, i) => (
              <article
                key={t.id}
                ref={i === turns.length - 1 ? last : undefined}
                className="scroll-mt-6 pb-12"
              >
                <TurnView turn={t} onShow={onShow} onRetry={() => send(t.query)} busy={busy} />
              </article>
            ))
          )}
        </div>
      </div>
      <form
        className="border-t border-rule bg-linen px-5 py-4"
        onSubmit={(e) => {
          e.preventDefault();
          send(text);
        }}
      >
        <div className="mx-auto max-w-[46rem]">
          <div className="flex items-end gap-2 rounded-xl border border-soft/50 bg-sheet p-2 focus-within:border-dye">
            <textarea
              ref={field}
              value={text}
              maxLength={2000}
              rows={1}
              aria-label="Your question"
              placeholder={blocked || "Ask about your documents"}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                // isComposing: Enter also confirms a word in Telugu, Japanese and other input methods.
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  send(text);
                }
              }}
              className="field-sizing-content max-h-40 min-h-9 flex-1 resize-none bg-transparent px-2 py-1.5 outline-none placeholder:text-soft"
            />
            {busy ? (
              <button
                type="button"
                aria-label="Stop"
                title="Stop"
                onClick={() => ctl.current?.abort()}
                className="grid size-9 place-items-center rounded-lg bg-ink text-linen"
              >
                <Square aria-hidden size={14} fill="currentColor" />
              </button>
            ) : (
              <button
                type="submit"
                aria-label="Ask"
                title="Ask"
                disabled={!text.trim() || !!blocked}
                className="grid size-9 place-items-center rounded-lg bg-dye text-on-dye disabled:opacity-40"
              >
                <ArrowUp aria-hidden size={18} />
              </button>
            )}
          </div>
          <p className="mt-2 text-sm text-soft">
            {scope.length ? `Searching ${scope.length} selected` : "Searching all documents"}.{" "}
            {status?.llm
              ? `Answers written by ${status.llm}.`
              : "Answers are exact quotes. Add an LLM key for written answers."}
          </p>
        </div>
      </form>
    </section>
  );
}

function Intro() {
  return (
    <div className="pt-[8vh]">
      <h1 className="max-w-[20ch] text-4xl leading-[1.15] font-semibold tracking-tight text-balance">
        Find the passage that only says “it”.
      </h1>
      <p className="mt-4 max-w-[56ch] text-lg text-soft">
        Most search loses a sentence once the name has scrolled away. ReferentWeave ties every reference back
        to the place it was named, and never changes your text.
      </p>
      <figure
        className="relative mt-10 rounded-xl bg-sheet px-6 py-6 font-read text-xl leading-relaxed"
        aria-label="Example"
      >
        <svg
          aria-hidden
          viewBox="0 0 20 100"
          preserveAspectRatio="none"
          className="thread-1 absolute top-[3.2rem] bottom-[3.4rem] left-3 w-4"
        >
          <path
            className="pull"
            d="M20 0 H8 Q2 0 2 8 V92 Q2 100 8 100 H20"
            pathLength={1}
            fill="none"
            stroke="var(--thread)"
            strokeWidth={2}
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        <p className="pl-4">
          <span className="thread-1 ant lit">Project Odyssey</span> was launched by the aerospace division in
          January.
        </p>
        <p className="mt-5 pl-4">
          <span className="thread-1 ref">It</span> was delayed by six months due to fuel valve leaks.
        </p>
      </figure>
    </div>
  );
}

interface TurnProps {
  turn: Turn;
  busy: boolean;
  onShow: Props["onShow"];
  onRetry(): void;
}

function TurnView({ turn, onShow, onRetry, busy }: TurnProps) {
  const sources = turn.found?.sources ?? [];
  const answer = turn.done?.answer ?? turn.draft;
  const waiting = !turn.done && !turn.error;
  const show = (n: number) => {
    const s = sources.find((x) => x.n === n);
    const q = turn.done?.quotes.find((x) => x.n === n);
    if (s) onShow(s.doc_id, q?.start ?? s.start, q?.end ?? s.end);
  };
  const warnings = [...(turn.found?.warnings ?? []), ...(turn.done?.warnings ?? [])];
  const cited = new Set(turn.done?.cited);
  return (
    <>
      <h2 className="text-2xl leading-snug font-semibold text-balance break-words">{turn.query}</h2>
      <div aria-live="polite" aria-busy={waiting} className="mt-4">
        {answer ? (
          <p className="font-read text-[1.2rem] leading-relaxed whitespace-pre-wrap break-words">
            {citations(answer).map((p, i) =>
              p.cite ? (
                <button
                  // biome-ignore lint/suspicious/noArrayIndexKey: pieces have no identity of their own
                  key={i}
                  type="button"
                  onClick={() => show(p.cite as number)}
                  aria-label={`Open source ${p.cite}`}
                  className="mx-0.5 rounded bg-dye px-1.5 align-[0.12em] font-sans text-xs font-semibold text-on-dye"
                >
                  {p.cite}
                </button>
              ) : (
                p.text
              ),
            )}
          </p>
        ) : waiting ? (
          <p className="text-soft">{turn.found ? "Reading the passages" : "Searching"}…</p>
        ) : null}
        {turn.error && (
          <p className="mt-2 text-bad">
            {turn.error}{" "}
            <button type="button" disabled={busy} className="font-semibold underline" onClick={onRetry}>
              Ask again
            </button>
          </p>
        )}
        {warnings.map((w) => (
          <p key={w} className="mt-2 text-sm text-soft">
            {w}
          </p>
        ))}
      </div>
      {sources.length > 0 && (
        <details className="group mt-6" open={turn.done?.mode !== "none"}>
          <summary className="flex cursor-pointer list-none items-center gap-1 text-sm font-semibold">
            <ChevronDown
              aria-hidden
              size={16}
              className="-rotate-90 transition-transform group-open:rotate-0"
            />
            {turn.done?.mode === "none" ? "Closest passages" : "Sources"}
            <span className="font-normal text-soft">{timing(turn.found)}</span>
          </summary>
          <ol className="mt-3 space-y-3">
            {sources.map((s) => (
              <SourceCard key={s.id} source={s} cited={cited.has(s.n)} onShow={() => show(s.n)} />
            ))}
          </ol>
        </details>
      )}
    </>
  );
}

function timing(found: Found | null) {
  if (!found) return "";
  const ms = Object.values(found.timings).reduce((a, b) => a + b, 0);
  return ` found in ${ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`}`;
}

function SourceCard({ source: s, cited, onShow }: { source: Source; cited: boolean; onShow(): void }) {
  const [full, setFull] = useState(false);
  const marks = useMemo<Mark[]>(
    () =>
      s.links
        .filter((l) => l.kind !== "table_header")
        .map((link) => ({ start: link.ref_start, end: link.ref_end, role: "ref", link })),
    [s],
  );
  const long = s.text.length > 420;
  return (
    <li className={`rounded-lg bg-sheet p-4 ${cited ? "ring-2 ring-dye/60" : ""}`}>
      <div className="flex items-baseline gap-3 text-sm">
        <span className="font-semibold text-dye tabular-nums">{s.n}</span>
        <button
          type="button"
          onClick={onShow}
          className="min-w-0 flex-1 truncate text-left font-semibold hover:underline"
        >
          {s.doc_name}
          {s.page ? <span className="font-normal text-soft">, page {s.page}</span> : null}
        </button>
        <span className="text-soft tabular-nums" title="Place in meaning search and in keyword search">
          meaning {s.dense_rank ?? "–"}, words {s.keyword_rank ?? "–"}
        </span>
      </div>
      <div
        className={`mt-2 font-read text-[1.05rem] leading-relaxed whitespace-pre-wrap break-words ${long && !full ? "line-clamp-5" : ""}`}
      >
        <PassageText text={s.text} base={s.start} marks={marks} />
      </div>
      {long && (
        <button type="button" className="mt-1 text-sm font-semibold text-dye" onClick={() => setFull(!full)}>
          {full ? "Show less" : "Show all"}
        </button>
      )}
      {s.links.length > 0 && (
        <ul className="mt-3 space-y-1 border-t border-rule pt-3 text-sm">
          {s.links.map((l) => (
            <li key={`${l.ref_start}-${l.ant_start}`} className={`thread-${threadOf(l)} break-words`}>
              {l.kind === "table_header" ? "Table columns" : <span className="ref">{l.ref}</span>}
              <span className="text-soft"> is </span>
              {l.ant}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}
