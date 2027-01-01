import { useCallback, useEffect, useMemo, useState } from "react";
import { Ask } from "./Ask";
import { follow, type Library as LibraryData, setToken } from "./api";
import { Library } from "./Library";
import { Reader } from "./Reader";

interface Place {
  doc: string;
  target: { start: number; end: number } | null;
}

/** The open document lives in the URL, so back, reload and links work. */
function readPlace(): Place | null {
  const q = new URLSearchParams(location.hash.slice(1));
  const doc = q.get("doc");
  if (!doc) return null;
  const [start, end] = (q.get("at") ?? "").split("-").map(Number);
  const ok = Number.isFinite(start) && Number.isFinite(end);
  return { doc, target: ok ? { start: start as number, end: end as number } : null };
}

export function App() {
  const [lib, setLib] = useState<LibraryData | null>(null);
  const [down, setDown] = useState("");
  const [locked, setLocked] = useState(false);
  const [session, setSession] = useState(0);
  const [scope, setScope] = useState<Set<string>>(new Set());
  const [place, setPlace] = useState(readPlace);
  const [drawer, setDrawer] = useState(false);

  // biome-ignore lint/correctness/useExhaustiveDependencies: session restarts the stream after sign-in
  useEffect(() => {
    const ctl = new AbortController();
    follow(
      ctl.signal,
      (l) => {
        setLib(l);
        setDown("");
        setLocked(false);
      },
      (e) => (e.status === 401 ? setLocked(true) : setDown(e.message)),
    );
    return () => ctl.abort();
  }, [session]);

  useEffect(() => {
    const go = () => setPlace(readPlace());
    addEventListener("hashchange", go);
    return () => removeEventListener("hashchange", go);
  }, []);

  const open = useCallback((doc: string, start?: number, end?: number) => {
    const next = `#doc=${doc}${start === undefined ? "" : `&at=${start}-${end}`}`;
    if (location.hash === next)
      setPlace(readPlace()); // scroll there again
    else location.hash = next;
    setDrawer(false);
  }, []);
  const close = () => {
    history.pushState(null, "", location.pathname + location.search);
    setPlace(null);
  };

  const ready = useMemo(
    () => new Map(lib?.documents.filter((d) => d.status === "ready").map((d) => [d.id, d])),
    [lib],
  );
  // A selected document may be deleted elsewhere. Never search a ghost.
  const live = useMemo(() => [...scope].filter((id) => ready.has(id)), [scope, ready]);
  const shown = place && lib ? ready.get(place.doc) : undefined;

  if (locked)
    return (
      <SignIn
        onToken={(t) => {
          setToken(t);
          setLocked(false);
          setSession((n) => n + 1);
        }}
      />
    );

  return (
    <div className="flex h-full flex-col">
      {down && (
        <p role="alert" className="bg-bad px-5 py-2 text-center text-sm text-sheet">
          {down} Trying again.
        </p>
      )}
      <div className="flex items-center justify-between border-b border-rule px-4 py-2 lg:hidden">
        <span className="font-semibold">ReferentWeave</span>
        <button
          type="button"
          aria-expanded={drawer}
          className="rounded-md px-3 py-1.5 font-semibold text-dye"
          onClick={() => setDrawer(!drawer)}
        >
          {drawer ? "Close library" : "Library"}
        </button>
      </div>
      <div className="relative flex min-h-0 flex-1">
        <aside
          className={`z-20 w-full shrink-0 flex-col border-r border-rule bg-linen max-lg:absolute max-lg:inset-0 lg:flex lg:w-[19rem] ${drawer ? "flex" : "hidden"}`}
        >
          <p className="px-4 pt-4 text-lg font-semibold tracking-tight max-lg:hidden">ReferentWeave</p>
          <Library
            docs={lib?.documents ?? null}
            scope={new Set(live)}
            openId={shown?.id ?? null}
            maxMb={lib?.status.max_upload_mb ?? 50}
            onOpen={(id) => open(id)}
            onScope={(id) =>
              setScope((s) => {
                const next = new Set(s);
                if (!next.delete(id)) next.add(id);
                return next;
              })
            }
          />
        </aside>
        <main className="min-w-0 flex-1">
          <Ask status={lib?.status ?? null} readyDocs={ready.size} scope={live} onShow={open} />
        </main>
        {shown && place && (
          <div className="z-10 w-full border-l border-rule max-xl:absolute max-xl:inset-0 xl:w-[44%] xl:max-w-[46rem]">
            <Reader
              id={shown.id}
              revision={`${shown.chunks}-${shown.links}`}
              target={place.target}
              onClose={close}
            />
          </div>
        )}
      </div>
    </div>
  );
}

function SignIn({ onToken }: { onToken(t: string): void }) {
  const [value, setValue] = useState("");
  return (
    <form
      className="mx-auto flex h-full max-w-sm flex-col justify-center gap-3 px-5"
      onSubmit={(e) => {
        e.preventDefault();
        if (value.trim()) onToken(value.trim());
      }}
    >
      <h1 className="text-2xl font-semibold">This server needs a token</h1>
      <label htmlFor="token" className="text-soft">
        Paste the value of RW_API_TOKEN.
      </label>
      <input
        id="token"
        type="password"
        autoComplete="current-password"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        className="rounded-lg border border-soft/50 bg-sheet px-3 py-2"
      />
      <button type="submit" className="rounded-lg bg-dye px-4 py-2 font-semibold text-on-dye">
        Continue
      </button>
    </form>
  );
}
