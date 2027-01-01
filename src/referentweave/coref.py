"""Neural coreference, rebuilt for long documents on ordinary CPUs.

Runs the published F-coref weights (Otmazgin et al., 2022, MIT licence) with a
new inference path:

* span scores are computed only on the legal band (width <= 30 tokens), so
  memory grows with n, not n^2;
* segments end on sentence boundaries and re-read a little of the previous
  segment, so a pronoun right after a cut still has context;
* segments are length-sorted across documents before batching;
* documents longer than one window are resolved in overlapping windows whose
  clusters are merged through shared mentions;
* every mention carries a calibrated-by-softmax probability, so weak links can
  be dropped instead of trusted.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .gate import COMPUTE
from .text import sentences, words
from .types import Mention

Cluster = list[Mention]


class _Mlp(nn.Module):
    def __init__(self, d_in: int, d_out: int, eps: float) -> None:
        super().__init__()
        self.dense = nn.Linear(d_in, d_out)
        self.layer_norm = nn.LayerNorm(d_out, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        return self.layer_norm(nn.functional.gelu(self.dense(x)))


class _Head(nn.Module):
    """Mention and antecedent scorers. Names match the published checkpoint."""

    def __init__(self, d: int, f: int, eps: float) -> None:
        super().__init__()
        self.start_mention_mlp = _Mlp(d, f, eps)
        self.end_mention_mlp = _Mlp(d, f, eps)
        self.start_coref_mlp = _Mlp(d, f, eps)
        self.end_coref_mlp = _Mlp(d, f, eps)
        self.mention_start_classifier = nn.Linear(f, 1)
        self.mention_end_classifier = nn.Linear(f, 1)
        self.mention_s2e_classifier = nn.Linear(f, f)
        self.antecedent_s2s_classifier = nn.Linear(f, f)
        self.antecedent_e2e_classifier = nn.Linear(f, f)
        self.antecedent_s2e_classifier = nn.Linear(f, f)
        self.antecedent_e2s_classifier = nn.Linear(f, f)

    def spans(self, h: Tensor, max_width: int, top: float) -> tuple[Tensor, Tensor, Tensor]:
        n = h.size(0)
        s, e = self.start_mention_mlp(h), self.end_mention_mlp(h)
        s_score = self.mention_start_classifier(s).squeeze(-1)
        e_score = self.mention_end_classifier(e).squeeze(-1)
        s_proj = self.mention_s2e_classifier(s)
        width = min(max_width, n)
        band = h.new_full((n, width), -1e4)
        for w in range(width):
            m = n - w
            band[:m, w] = (s_proj[:m] * e[w:]).sum(-1) + s_score[:m] + e_score[w:]
        k = max(1, min(int(n * top), band.numel()))
        score, flat = band.flatten().topk(k)
        keep = score > -1e3
        score, flat = score[keep], flat[keep]
        start = flat // width
        end = start + flat % width
        order = torch.argsort(start * n + end)
        return start[order], end[order], score[order]

    def antecedents(self, h: Tensor, start: Tensor, end: Tensor, score: Tensor) -> Tensor:
        s = self.start_coref_mlp(h[start])
        e = self.end_coref_mlp(h[end])
        logits = (self.antecedent_s2s_classifier(s) + self.antecedent_e2s_classifier(e)) @ s.T + (
            self.antecedent_e2e_classifier(e) + self.antecedent_s2e_classifier(s)
        ) @ e.T
        logits = logits + score[:, None] + score[None, :]
        mask = torch.ones_like(logits, dtype=torch.bool).tril(-1)
        return logits.masked_fill(~mask, float("-inf"))


class CorefModel:
    def __init__(
        self,
        name: str = "biu-nlp/f-coref",
        device: str = "cpu",
        window: int = 8192,
        overlap: int = 2048,
        batch_tokens: int = 2048,
        context: int = 128,
    ) -> None:
        if not 0 <= overlap < window:
            raise ValueError("overlap must be smaller than window")
        cfg = AutoConfig.from_pretrained(name)
        head = cfg.coref_head
        self.seg_len: int = head["max_segment_len"]
        self.max_width: int = head["max_span_length"]
        self.top: float = head["top_lambda"]
        self.window, self.overlap, self.batch_tokens = window, overlap, batch_tokens
        self.context = min(context, self.seg_len // 4)
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, add_prefix_space=True)
        self.encoder = AutoModel.from_config(cfg, add_pooling_layer=False)
        self.head = _Head(cfg.hidden_size, head["ffnn_size"], cfg.layer_norm_eps)
        self._load(name)
        self.encoder.to(self.device).eval()
        self.head.to(self.device).eval()
        self.cls, self.sep, self.pad = (
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id,
            self.tokenizer.pad_token_id,
        )
        self._lock = threading.Lock()  # fast tokenizers are not re-entrant

    def _load(self, name: str) -> None:
        from huggingface_hub import hf_hub_download

        state = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        enc = {k.split(".", 1)[1]: v for k, v in state.items() if k.startswith("roberta.")}
        rest = {k: v for k, v in state.items() if not k.startswith("roberta.")}
        known = set(self.encoder.state_dict())
        self.encoder.load_state_dict({k: v for k, v in enc.items() if k in known}, strict=True)
        self.head.load_state_dict(rest, strict=True)

    # ------------------------------------------------------------ public API

    def resolve(
        self,
        text: str,
        ranges: Sequence[tuple[int, int]] | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> list[Cluster]:
        """Clusters for one document; ``ranges`` limits which parts are read."""
        return self.resolve_many([(text, ranges)], on_progress)[0]

    @torch.inference_mode()
    def resolve_many(
        self,
        docs: Sequence[tuple[str, Sequence[tuple[int, int]] | None]],
        on_progress: Callable[[float], None] | None = None,
    ) -> list[list[Cluster]]:
        with self._lock:
            jobs = []  # (doc, token ids, char spans, segment bounds)
            for d, (text, ranges) in enumerate(docs):
                ids, spans, cuts = self._tokenize(text, ranges or [(0, len(text))])
                for a, b in self._windows(len(ids), cuts):
                    local = [c - a for c in cuts if a < c < b]
                    jobs.append((d, ids[a:b], spans[a:b], self._segments(b - a, local)))
            hidden = self._encode(jobs, on_progress)
            found: list[list[Cluster]] = [[] for _ in docs]
            for (d, _, spans, _), h in zip(jobs, hidden, strict=True):
                with COMPUTE.background():
                    found[d].extend(self._decode(h, spans))
            return [_merge(c) for c in found]

    # -------------------------------------------------------------- internals

    def _tokenize(self, text: str, ranges: Sequence[tuple[int, int]]):
        spans: list[tuple[int, int]] = []
        starts: list[int] = []  # word index where a sentence begins
        for a, b in ranges:
            for sa, sb in sentences(text, a, b):
                starts.append(len(spans))
                spans.extend(words(text, sa, sb))
        if not spans:
            return [], [], []
        enc = self.tokenizer(
            [text[a:b] for a, b in spans],
            is_split_into_words=True,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )
        owner = enc.word_ids()
        first: dict[int, int] = {}
        for i, w in enumerate(owner):
            first.setdefault(w, i)
        cuts = sorted({first[s] for s in starts if s in first})
        return enc["input_ids"], [spans[w] for w in owner], cuts

    def _windows(self, n: int, cuts: list[int]) -> list[tuple[int, int]]:
        if n == 0:
            return []
        out, a = [], 0
        while True:
            b = min(n, a + self.window)
            out.append((a, b))
            if b == n:
                return out
            target = b - self.overlap
            # Start the next window on a sentence, so its first segment reads well.
            a = max((c for c in cuts if a < c <= target), default=target)

    def _segments(self, n: int, cuts: list[int]) -> list[tuple[int, int, int]]:
        """``(context start, start, end)`` triples; ``start:end`` ranges tile the window."""
        room = self.seg_len - 2
        out: list[tuple[int, int, int]] = []
        a = 0
        while a < n:
            lead = 0
            if a:
                lead = a - min((c for c in cuts if a - self.context <= c < a), default=a - self.context)
            b = min(n, a + room - lead)
            if b < n:
                b = max((c for c in cuts if a + room // 2 < c <= b), default=b)
            out.append((a - lead, a, b))
            a = b
        return out

    def _encode(self, jobs, on_progress) -> list[Tensor]:
        hidden = [torch.empty(len(j[1]), self.encoder.config.hidden_size, device=self.device) for j in jobs]
        flat = [(j, c, a, b) for j, job in enumerate(jobs) for c, a, b in job[3]]
        flat.sort(key=lambda t: t[3] - t[1])
        i = 0
        while i < len(flat):
            batch: list[tuple[int, int, int, int]] = []
            while i < len(flat) and (
                not batch or (len(batch) + 1) * (flat[i][3] - flat[i][1] + 2) <= self.batch_tokens
            ):
                batch.append(flat[i])
                i += 1
            longest = batch[-1][3] - batch[-1][1] + 2
            ids = torch.full((len(batch), longest), self.pad)
            mask = torch.zeros((len(batch), longest), dtype=torch.long)
            for r, (j, c, _, b) in enumerate(batch):
                ids[r, : b - c + 2] = torch.tensor([self.cls, *jobs[j][1][c:b], self.sep])
                mask[r, : b - c + 2] = 1
            with COMPUTE.background():
                out = self.encoder(ids.to(self.device), attention_mask=mask.to(self.device)).last_hidden_state
            for r, (j, c, a, b) in enumerate(batch):
                hidden[j][a:b] = out[r, 1 + a - c : 1 + b - c]
            if on_progress:
                on_progress(i / len(flat))
        return hidden

    def _decode(self, h: Tensor, spans: list[tuple[int, int]]) -> list[Cluster]:
        start, end, score = self.head.spans(h, self.max_width, self.top)
        if len(start) < 2:
            return []
        logits = self.head.antecedents(h, start, end, score)
        null = logits.new_zeros((len(start), 1))
        full = torch.cat([logits, null], dim=1)
        best = full.argmax(1)
        linked = (best < len(start)).nonzero().flatten().tolist()
        if not linked:
            return []
        prob = full.softmax(1)
        parent = list(range(len(start)))

        def root(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        best_l = best.tolist()
        for m in linked:
            parent[root(m)] = root(best_l[m])
        groups: dict[int, list[int]] = {}
        for m in {*linked, *(best_l[m] for m in linked)}:
            groups.setdefault(root(m), []).append(m)
        s_l, e_l = start.tolist(), end.tolist()
        out = []
        for members in groups.values():
            members.sort()
            seen: dict[tuple[int, int], tuple[float, tuple[int, int] | None]] = {}
            for pos, m in enumerate(members):
                # Mass on any earlier member of the same cluster. The first
                # mention opens the cluster, so it has nothing to doubt.
                p = float(prob[m, members[:pos]].sum()) if pos else 1.0
                key = (spans[s_l[m]][0], spans[e_l[m]][1])
                up = best_l[m] if pos and best_l[m] < m else None
                prev = (spans[s_l[up]][0], spans[e_l[up]][1]) if up is not None else None
                if key not in seen or p > seen[key][0]:
                    seen[key] = (p, prev if prev != key else None)
            if len(seen) > 1:
                out.append([Mention(a, b, c, prev) for (a, b), (c, prev) in seen.items()])
        return out


def _merge(clusters: list[Cluster]) -> list[Cluster]:
    """Union clusters from overlapping windows that share a mention."""
    parent = list(range(len(clusters)))

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: dict[tuple[int, int], int] = {}
    for i, c in enumerate(clusters):
        for m in c:
            j = owner.setdefault((m.start, m.end), i)
            if j != i:
                parent[root(i)] = root(j)
    joined: dict[int, dict[tuple[int, int], Mention]] = {}
    for i, c in enumerate(clusters):
        bucket = joined.setdefault(root(i), {})
        for m in c:
            key = (m.start, m.end)
            # A window's first mention scores 1.0 because nothing stands before it. Prefer the
            # window that linked it to something; of two such, the earlier one saw more text.
            have = bucket.get(key)
            if have is None or (have.prev is None and (m.prev is not None or m.confidence < have.confidence)):
                bucket[key] = m
    out = [[m for _, m in sorted(b.items())] for b in joined.values()]
    out.sort(key=lambda c: c[0].start)
    return out
