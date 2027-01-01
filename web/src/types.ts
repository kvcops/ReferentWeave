export type DocStatus = "queued" | "parsing" | "resolving" | "indexing" | "ready" | "failed" | "cancelled";

export interface DocInfo {
  id: string;
  name: string;
  size: number;
  status: DocStatus;
  progress: number;
  error: string | null;
  title: string;
  pages: number | null;
  warnings: string[];
  timings: Record<string, number>;
  chars: number | null;
  chunks: number;
  links: number;
}

export interface Link {
  kind: "coref" | "alias" | "table_header";
  ref_start: number;
  ref_end: number;
  ant_start: number;
  ant_end: number;
  confidence: number;
  ref: string;
  ant: string;
}

export interface Passage {
  id: number;
  doc_id: string;
  doc_name: string;
  ord: number;
  start: number;
  end: number;
  page: number | null;
  crumbs: string;
  notes: string;
  text: string;
  links: Link[];
}

export interface Bridge {
  start: number;
  end: number;
  text: string;
  ref: string;
  ant: string;
}

export interface Source extends Passage {
  n: number;
  score: number;
  dense_rank: number | null;
  keyword_rank: number | null;
  fused_rank: number;
  bridges: Bridge[];
}

export interface FullDoc extends DocInfo {
  text: string | null;
  passages: Passage[];
}

export interface Status {
  state: "loading" | "ready" | "error";
  error: string;
  resolver: string;
  embed_model: string;
  rerank_model: string | null;
  llm: string | null;
  chunks: number;
  max_upload_mb: number;
}

export interface Found {
  sources: Source[];
  timings: Record<string, number>;
  counts: Record<string, number>;
  warnings: string[];
}

export interface Done {
  answer: string;
  mode: "llm" | "quotes" | "none";
  cited: number[];
  quotes: { n: number; start: number; end: number; text: string }[];
  warnings: string[];
}
