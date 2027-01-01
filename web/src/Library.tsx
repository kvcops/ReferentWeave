import { FileUp, RotateCcw, Trash2, X } from "lucide-react";
import { useRef, useState } from "react";
import { ApiError, cancelDocument, removeDocument, retryDocument, upload } from "./api";
import type { DocInfo, DocStatus } from "./types";

const LABEL: Record<DocStatus, string> = {
  queued: "Waiting",
  parsing: "Reading file",
  resolving: "Following references",
  indexing: "Indexing",
  ready: "Ready",
  failed: "Failed",
  cancelled: "Cancelled",
};
const ACCEPT = ".pdf,.md,.markdown,.txt,.html,.htm,.docx,.pptx,.xlsx";

interface Props {
  docs: DocInfo[] | null;
  scope: Set<string>;
  openId: string | null;
  maxMb: number;
  onScope(id: string): void;
  onOpen(id: string): void;
}

export function Library({ docs, scope, openId, maxMb, onScope, onOpen }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [sending, setSending] = useState(0);
  const [notes, setNotes] = useState<{ id: number; text: string }[]>([]);
  const next = useRef(0);
  const note = (text: string) => setNotes((n) => [...n.slice(-3), { id: next.current++, text }]);

  async function add(files: Iterable<File>) {
    const list = [...files];
    setNotes([]);
    setSending((n) => n + list.length);
    for (const f of list) {
      try {
        if (f.size > maxMb * 1024 * 1024) throw new ApiError(413, `The file is larger than ${maxMb} MB.`);
        const { created } = await upload(f);
        if (!created) note(`${f.name} is already in your library.`);
      } catch (e) {
        note(`${f.name}: ${e instanceof Error ? e.message : "Upload failed."}`);
      } finally {
        setSending((n) => n - 1);
      }
    }
  }

  const run = (job: Promise<unknown>) =>
    job.catch((e) => {
      // Someone else deleted it first: the list will catch up by itself.
      if (!(e instanceof ApiError && e.status === 404))
        note(e instanceof Error ? e.message : "That did not work.");
    });

  return (
    <section aria-label="Library" className="flex h-full min-h-0 flex-col">
      <div className="p-4">
        <button
          type="button"
          onClick={() => input.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            add(e.dataTransfer.files);
          }}
          className={`flex w-full items-center gap-3 rounded-lg border border-dashed px-4 py-4 text-left transition-colors ${
            over ? "border-dye bg-dye/10" : "border-soft/60 hover:border-dye hover:bg-sheet"
          }`}
        >
          <FileUp aria-hidden size={20} className="shrink-0 text-dye" />
          <span>
            <span className="block font-semibold">{sending ? `Uploading ${sending}` : "Add documents"}</span>
            <span className="block text-sm text-soft">
              PDF, Markdown, HTML, text, Office. Up to {maxMb} MB.
            </span>
          </span>
        </button>
        <input
          ref={input}
          type="file"
          multiple
          hidden
          accept={ACCEPT}
          onChange={(e) => {
            if (e.target.files) add(e.target.files);
            e.target.value = ""; // so the same file can be picked again
          }}
        />
        <div aria-live="polite">
          {notes.map((n) => (
            <p key={n.id} className="mt-2 flex gap-2 text-sm text-bad">
              <span className="min-w-0 flex-1 break-words">{n.text}</span>
              <button
                type="button"
                aria-label="Dismiss"
                onClick={() => setNotes((all) => all.filter((x) => x !== n))}
              >
                <X aria-hidden size={14} />
              </button>
            </p>
          ))}
        </div>
      </div>

      <div className="flex items-baseline justify-between px-4 pb-2 text-sm text-soft">
        <span>{docs ? `${docs.length} ${docs.length === 1 ? "document" : "documents"}` : "Connecting"}</span>
        {scope.size > 0 && <span>{scope.size} selected</span>}
      </div>
      <ul className="min-h-0 flex-1 overflow-y-auto border-t border-rule">
        {docs?.map((d) => (
          <Row
            key={d.id}
            doc={d}
            open={d.id === openId}
            checked={scope.has(d.id)}
            onScope={() => onScope(d.id)}
            onOpen={() => onOpen(d.id)}
            run={run}
          />
        ))}
      </ul>
    </section>
  );
}

interface RowProps {
  doc: DocInfo;
  open: boolean;
  checked: boolean;
  onScope(): void;
  onOpen(): void;
  run(job: Promise<unknown>): void;
}

function Row({ doc, open, checked, onScope, onOpen, run }: RowProps) {
  const [sure, setSure] = useState(false);
  const busy = doc.status !== "ready" && doc.status !== "failed" && doc.status !== "cancelled";
  const ready = doc.status === "ready";
  return (
    <li className={`border-b border-rule px-4 py-3 ${open ? "bg-sheet" : ""}`}>
      <div className="flex items-start gap-3">
        <input
          type="checkbox"
          className="mt-1 size-4 accent-(--dye)"
          checked={checked}
          disabled={!ready}
          onChange={onScope}
          aria-label={`Search only in ${doc.name}`}
          title="Search only in selected documents"
        />
        <button type="button" disabled={!ready} onClick={onOpen} className="min-w-0 flex-1 text-left">
          <span className={`block truncate font-medium ${open ? "text-dye" : ""}`} title={doc.name}>
            {doc.name}
          </span>
          <span className="block text-sm text-soft tabular-nums">
            {ready
              ? `${doc.chunks} passages, ${doc.links} references tied`
              : `${LABEL[doc.status]}${busy && doc.progress > 0 ? ` ${Math.round(doc.progress * 100)}%` : ""}`}
          </span>
        </button>
        {busy && (
          <IconButton label={`Cancel ${doc.name}`} onClick={() => run(cancelDocument(doc.id))}>
            <X aria-hidden size={16} />
          </IconButton>
        )}
        {(doc.status === "failed" || doc.status === "cancelled") && (
          <IconButton label={`Try ${doc.name} again`} onClick={() => run(retryDocument(doc.id))}>
            <RotateCcw aria-hidden size={16} />
          </IconButton>
        )}
        {!busy && (
          <IconButton label={`Delete ${doc.name}`} onClick={() => setSure(true)}>
            <Trash2 aria-hidden size={16} />
          </IconButton>
        )}
      </div>
      {busy && (
        <div
          role="progressbar"
          aria-label={LABEL[doc.status]}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(doc.progress * 100)}
          className="mt-2 ml-7 h-1 overflow-hidden rounded-full bg-sunk"
        >
          <div
            className="h-full bg-dye transition-[width]"
            style={{ width: `${Math.max(3, doc.progress * 100)}%` }}
          />
        </div>
      )}
      {doc.error && <p className="mt-1 ml-7 text-sm text-bad">{doc.error}</p>}
      {ready &&
        doc.warnings.map((w) => (
          <p key={w} className="mt-1 ml-7 text-sm text-soft">
            {w}
          </p>
        ))}
      {sure && (
        <div className="mt-2 ml-7 flex items-center gap-3 text-sm">
          <span>Delete this document?</span>
          <button
            type="button"
            className="font-semibold text-bad"
            onClick={() => {
              setSure(false);
              run(removeDocument(doc.id));
            }}
          >
            Delete
          </button>
          <button type="button" onClick={() => setSure(false)}>
            Keep
          </button>
        </div>
      )}
    </li>
  );
}

export function IconButton(p: { label: string; onClick(): void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      aria-label={p.label}
      title={p.label}
      onClick={p.onClick}
      className="-m-1 grid size-8 shrink-0 place-items-center rounded-md text-soft hover:bg-sunk hover:text-ink"
    >
      {p.children}
    </button>
  );
}
