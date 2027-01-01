import type { DocInfo, Done, Found, FullDoc, Status } from "./types";

const KEY = "rw-token";
let token = sessionStorage.getItem(KEY) ?? "";

export function setToken(value: string) {
  token = value;
  sessionStorage.setItem(KEY, value);
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function call(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  let res: Response;
  try {
    res = await fetch(`/api${path}`, { ...init, headers });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, "The server is not reachable. Check that it is running.");
  }
  if (!res.ok) {
    let detail = `The server answered ${res.status}.`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail[0]?.msg ?? detail;
    } catch {
      // not JSON; keep the default message
    }
    throw new ApiError(res.status, detail);
  }
  return res;
}

export interface SseEvent {
  event: string;
  data: unknown;
}

/** Parse a server-sent event stream. Handles events split across network chunks. */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<SseEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      buf += done ? decoder.decode() : decoder.decode(value, { stream: true });
      buf = buf.replaceAll("\r\n", "\n");
      let cut = buf.indexOf("\n\n");
      while (cut >= 0) {
        const raw = buf.slice(0, cut);
        buf = buf.slice(cut + 2);
        let event = "message";
        const data: string[] = [];
        for (const line of raw.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        }
        if (data.length) yield { event, data: JSON.parse(data.join("\n")) };
        cut = buf.indexOf("\n\n");
      }
      if (done) return;
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

export interface AskHandlers {
  onSources(found: Found): void;
  onDelta(text: string): void;
  onDone(done: Done): void;
}

export async function ask(query: string, docIds: string[] | null, signal: AbortSignal, h: AskHandlers) {
  const res = await call("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, doc_ids: docIds }),
    signal,
  });
  let finished = false;
  if (res.body)
    for await (const { event, data } of readEvents(res.body)) {
      if (event === "sources") h.onSources(data as Found);
      else if (event === "delta") h.onDelta(data as string);
      else if (event === "done") {
        finished = true;
        h.onDone(data as Done);
      } else if (event === "error") throw new ApiError(500, (data as { detail: string }).detail);
    }
  if (!finished) throw new ApiError(0, "The connection closed before the answer was complete.");
}

export interface Library {
  status: Status;
  documents: DocInfo[];
}

/** Follow the library forever, reconnecting with growing pauses. */
export async function follow(
  signal: AbortSignal,
  onData: (l: Library) => void,
  onDown: (e: ApiError) => void,
) {
  let wait = 500;
  while (!signal.aborted) {
    try {
      const res = await call("/events", { signal });
      if (res.body)
        for await (const { event, data } of readEvents(res.body)) {
          wait = 500;
          if (event === "library") onData(data as Library);
        }
    } catch (e) {
      if (signal.aborted) return;
      const err = e instanceof ApiError ? e : new ApiError(0, "The connection to the server was lost.");
      onDown(err);
      if (err.status === 401) return;
    }
    await new Promise((r) => setTimeout(r, wait));
    wait = Math.min(wait * 2, 10_000);
  }
}

export async function upload(file: File): Promise<{ id: string; created: boolean }> {
  const form = new FormData();
  form.append("file", file);
  return (await call("/documents", { method: "POST", body: form })).json();
}

export const getDocument = async (id: string, signal: AbortSignal): Promise<FullDoc> =>
  (await call(`/documents/${id}`, { signal })).json();
export const removeDocument = (id: string) => call(`/documents/${id}`, { method: "DELETE" });
export const retryDocument = (id: string) => call(`/documents/${id}/retry`, { method: "POST" });
export const cancelDocument = (id: string) => call(`/documents/${id}/cancel`, { method: "POST" });
