# ReferentWeave

**Document search that knows what "it" means.**

ReferentWeave answers questions from your own files. It follows words such as *it*, *they*, *the company* and *SLA* back to the thing they name, and it does this without changing a single character of your documents. Everything runs on your machine. No API key is needed.

![A question, its answer, and the reference tied back to its source](docs/screenshot.png)

## The problem

A long document is cut into small passages before it can be searched. The cut separates names from the words that stand for them:

> **Passage 1:** Project Odyssey was launched by the aerospace division in January 2026.
>
> **Passage 2:** It was delayed by six months due to fuel valve leaks.

Ask *"Why was Project Odyssey delayed?"* and a normal search prefers passage 1, because it has the name. The answer is in passage 2, which only says "It".

## The idea

1. Read the whole document once and find what every reference points to.
2. Give passage 2 a small note: `It = Project Odyssey`.
3. Search the text **and** the note. Show and quote **only** the text.

The note is kept beside the passage, never inside it. That matters because reference models make mistakes: about 1 in 10 is wrong on Wikipedia, and 1 in 6 on novels (see [Results](#results)). If you write links into the text, each mistake becomes a false fact in your document. Here it is only a bad search hint, and you can see and check it.

## How it works

```mermaid
flowchart LR
  F[File] --> P[Parse<br/>text + structure]
  P --> C[Chunk<br/>as offsets]
  P --> R[Resolve references<br/>whole document]
  C --> W[Weave<br/>notes per passage]
  R --> W
  W --> DB[(SQLite<br/>text, links, BM25, vectors)]
  Q[Question] --> S[Meaning search + keyword search]
  DB --> S
  S --> X[Rank fusion, then reranker]
  X --> A[Quotes, or an LLM answer<br/>with checked citations]
```

| Step | What happens |
| --- | --- |
| **Parse** | PDF, Markdown, HTML and text are read directly. Word, PowerPoint, Excel and scans go through Docling if you install it. PDF lines are joined back into paragraphs, and repeated headers and page numbers are removed. The result is the *canonical text*. It never changes again. |
| **Chunk** | A passage is a start and an end position in that text, not a copy. Sections, tables and code are kept apart. A long table is split between rows, and later parts link back to the header row. |
| **Resolve** | A local coreference model ([F-coref](https://huggingface.co/biu-nlp/f-coref)) groups all mentions of the same thing. Author-written definitions, such as `Service Level Agreement (SLA)` or `Acme Corp (the "Licensee")`, are found by rule. |
| **Weave** | The model's own links are followed back, step by step, to the first name on that path. A note is only as sure as its weakest step, and a path without a name gives no note. Impossible pairs are dropped: "she" for Mr. Darcy, the Eighth Circuit for the Seventh, 3M for its unit 3M Belgium. What the author defined beats what the model thinks. A passage gets a note only if it needs one. If the name is already there, nothing is added. Weak links (under 70% sure) are dropped. If the name itself contains a pronoun ("*their* cloud platform"), that pronoun is followed too. |
| **Search** | Meaning search and BM25 each propose 50 passages. A passage with notes is placed halfway between its meaning with and without them, so a wrong note does limited harm. Reciprocal rank fusion merges them, and a cross-encoder reranks the best 24. The reranker reads the notes as well. |
| **Answer** | Without an LLM you get the best sentences, word for word. With one you get a written answer. In both cases, the sentence where the name was introduced is added as evidence, also word for word. Citations to passages that do not exist are removed. |

A link is stored as two positions in the source: where the reference is, and where the name is. So a note can point to the wrong place, but it can never contain an invented name.

## Results

All numbers come from real public datasets, were run on a 4-core CPU, and can be repeated with the scripts in `bench/`. The search settings were tuned on Natural Questions only; the other sets are checks. The link rules were improved by reading mistakes in LitBank, CUAD and a 3M filing, so the link numbers on those are not blind tests.

**Hard questions** are the ones this project is about: the question names the topic, but the passage with the answer never does.

### Full search, real Google questions

300 Wikipedia articles from Natural Questions, 7,277 passages. Tested on 100 questions, 50 of them hard. "Top 3" means the right passage was in the first three results.

| What search and reranker can read | Hard: top 1 | Hard: top 3 | Other: top 3 |
| --- | ---: | ---: | ---: |
| Text only | 20% | 44% | 96% |
| Text + notes | 24% | **56%** | 98% |
| Text + title | 54% | 86% | 94% |
| Text + title + notes (default) | 52% | 86% | 96% |
| Same, but the reranker sees only raw text | 24% | 48% | 96% |

What this says:

- **Without a good title, notes help.** Top 3 on hard questions rises by 12 points (95% interval: 2 to 24).
- **With a good title, notes add nothing measurable here.** A Wikipedia title already names what "it" is. Notes matter more when a document covers many things or its title says little.
- **The reranker must see the context too.** Otherwise it throws away the passage that the index worked to find.

### Search before reranking

Top 5 hits. NQ has 300 questions (50 hard), SQuAD has 2,000 (65 hard).

| System | NQ all | NQ hard | SQuAD all | SQuAD hard |
| --- | ---: | ---: | ---: | ---: |
| Text only | 80.0 | 42.0 | 93.2 | 75.4 |
| Previous passage added | 76.3 | 48.0 | 83.0 | 76.9 |
| References replaced inside the text | 81.0 | 48.0 | 93.2 | 80.0 |
| Text + notes | 81.3 | 46.0 | 93.2 | 76.9 |
| Text + title | 83.0 | 64.0 | 93.2 | 93.8 |
| Text + title + notes (default) | 84.0 | 66.0 | 93.5 | 93.8 |

On the average question, notes change almost nothing, and no difference between "title" and "title + notes" in this table is statistically clear. Replacing words inside the text finds hard passages about as well, at top 1 even better, but it damages the source text, which is why we do not do it.

### Inside one long document

Every passage of a paper or contract shares its title, so here the title cannot help. Each question searches its own document. Top 3 after reranking, 100 questions each.

| What is read | Research papers (QASPER, 50) | Contracts (CUAD, 40) |
| --- | ---: | ---: |
| Text only | 68% | 80% |
| Text + notes | 72% | 80% |
| Text + title and headings | 69% | 82% |
| Text + title, headings and notes (default) | 69% | 83% |

None of these differences is statistically clear. Most of these questions ask for words that stand in the passage itself ("governing law", "which datasets"), so there is little for a note to add.

### Raw PDFs, end to end

Twelve company filings (1,308 pages) exactly as published, searched together, with 44 questions from financial analysts ([FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench)). A hit counts if it comes from the page that the analysts marked as evidence, or overlaps it from a neighbouring page.

| | With notes (default) | Notes off |
| --- | ---: | ---: |
| First result is from the right filing | 89% | 89% |
| Evidence page: top 1 | 25% | 23% |
| Evidence page: top 3 | 48% | 48% |
| Evidence page: top 10 | 61% | 61% |
| Indexing, pages per second | 2.0 | 5.9 |

This is the hardest test here and the weakest result. Many questions need a number from a balance sheet or a calculation over several pages, and notes do not help with that. If your files are mostly tables, `RW_RESOLVER=off` indexes three times faster and loses little.

### The parts

| Part | Result |
| --- | --- |
| Reference model, 2,000 GAP test examples | 90.6% of links right, 77.5% of references found |
| Finished notes, 100 novels (LitBank) | 83.6% right, of 636 that could be checked. Notes marked 95% sure or more: 89.2%. |
| Saying "I could not find this", threshold 6 | Keeps 100% (NQ) and 97% (SQuAD) of answerable questions. Notices 35% (NQ) and 92% (SQuAD) of unanswerable ones. 60 questions each. |
| Question to passages | 0.6 s with the reranker, 0.02 s without |
| Indexing | 15-page PDF in 7 s, 20,000 characters of text in 3 s |
| Vector search, 300,000 passages | 11.4 ms exact, 4.6 ms with TurboVec, same top 50 (synthetic vectors) |

`bench/synthetic.json` holds 20 small documents written for this project. They are a demo of the problem, not evidence, so they are not reported here.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Node 22 or newer.

```bash
git clone https://github.com/kvcops/ReferentWeave.git
cd ReferentWeave
npm --prefix web ci && npm --prefix web run build
uv run referentweave serve
```

Open <http://localhost:8000>. The first start downloads about 600 MB of models.

Or with Docker:

```bash
docker build -t referentweave .
docker run -p 127.0.0.1:8000:8000 -v referentweave:/data referentweave
```

Or ask from the terminal:

```bash
uv run referentweave ask "Why was Project Odyssey delayed?" plan.pdf
```

### Options

Copy `.env.example` to `.env`. The most useful settings:

| Setting | Default | Meaning |
| --- | --- | --- |
| `RW_LLM_API_KEY` | none | Turns on written answers. Without it, answers are exact quotes. |
| `RW_LLM_BASE_URL`, `RW_LLM_MODEL` | Gemini | Any OpenAI-compatible server, including a local one such as Ollama. |
| `RW_RESOLVER` | `neural` | `llm` lets the LLM find the references. Each link must match the source exactly or it is dropped. `off` turns the idea off. |
| `RW_MIN_CONFIDENCE` | `0.7` | Higher means fewer, safer notes. |
| `RW_MIN_SCORE` | `6.0` | Below this reranker score, the app says it found nothing. Raise it to 8 for a stricter app. |
| `RW_API_TOKEN` | none | Required in every request once set. Set it before you use `RW_HOST=0.0.0.0`. |
| `RW_DEVICE` | `cpu` | `cuda` needs a CUDA build of PyTorch: remove the `tool.uv.sources` block in `pyproject.toml` and run `uv sync`. |

For Word, PowerPoint, Excel and scanned PDFs: `uv sync --extra docling`.

If you change a model or a chunk setting, documents are indexed again on the next start. You do not upload them again.

## What can go wrong, and what happens

| Situation | Behaviour |
| --- | --- |
| The server is killed while indexing | The document starts again after the restart. Half-finished work is never visible. |
| You cancel or delete during indexing | The worker stops at the next batch and nothing is written. |
| The same file is uploaded twice | You get the existing document. |
| You ask while documents are being indexed | The question goes first. Indexing waits between batches. |
| Two documents contain the same paragraph | It is shown once. |
| The reranker or meaning search fails | The other parts still answer, and the page says so. |
| The LLM is down, slow or sends nothing | You get exact quotes instead. |
| The LLM cites a passage that does not exist | The citation is removed and you are told. |
| Nothing in your files fits the question | The app usually says so and does not ask the LLM. Near misses can slip through (see Results). |
| You cancel or a model fails while a finished document is indexed again | The old index stays and keeps answering. |
| You cancel and retry at once | The old run ends, a new one starts clean. They cannot mix. |
| The source has its own footnotes, like [2] | They stay plain text and are never shown as our citations. |
| Broken, empty, locked or mislabelled files | A clear message on that document. Others continue. |

## Limits

- **English only.** The reference model was trained on English. Other languages can be searched, but notes will be rare or wrong.
- **Tables of numbers** are searched as text. Questions that need arithmetic or a cell deep in a financial table often miss.
- **Plural groups** ("they" for two companies named apart) are usually not resolved.
- **Notes can be wrong.** Open the document and click a marked word to see where it points and how sure the model is.
- **PDF layout** is rebuilt from text lines. Complex tables and multi-column pages come out better with Docling.
- **One process.** Vectors are held in memory and one worker does the indexing. This is made for one machine, not a cluster.

## Code map

```
src/referentweave/
  text.py      canonical text, sentences, words
  parse.py     files to text and blocks
  chunk.py     blocks to passages
  coref.py     the coreference model, rebuilt for long documents
  weave.py     the core idea: which passage needs which note
  encoders.py  embedding and reranking models
  gate.py      questions go before indexing
  vectors.py   exact search, TurboVec above 150,000 passages
  store.py     SQLite: one transaction for text, links, keywords, vectors
  search.py    fusion and reranking
  answer.py    quotes, evidence, citation checks
  llm.py       optional LLM for answers and for finding references
  engine.py    document states and the background worker
  api.py, cli.py
web/           React, TypeScript, Tailwind
bench/         every number on this page
```

```bash
uv run pytest             # fast tests, no downloads
uv run pytest -m models   # with the real models
npm --prefix web test
```

## Credits

F-coref by Otmazgin, Cattan and Goldberg (MIT). Granite Embedding by IBM (Apache 2.0). Ettin Reranker by the Sentence Transformers team (Apache 2.0). Benchmarks use [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), [Natural Questions](https://ai.google.com/research/NaturalQuestions) through [BEIR](https://github.com/beir-cellar/beir), [GAP](https://github.com/google-research-datasets/gap-coreference), [LitBank](https://github.com/dbamman/litbank), [CUAD](https://www.atticusprojectai.org/cuad), [QASPER](https://allenai.org/data/qasper) and [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench).
