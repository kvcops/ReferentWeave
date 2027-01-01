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

The note is kept beside the passage, never inside it. That matters because reference models make mistakes: in our test on 2,000 human-labelled Wikipedia examples, about 1 link in 10 was wrong. If you write links into the text, each mistake becomes a false fact in your document. Here it is only a bad search hint, and you can see and check it.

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
| **Weave** | A passage gets a note only if it needs one. If the name is already there, nothing is added. Weak links (under 70% sure) are dropped. If the name itself contains a pronoun ("*their* cloud platform"), that pronoun is followed too. |
| **Search** | Meaning search and BM25 each propose 50 passages. A passage with notes is placed halfway between its meaning with and without them, so a wrong note does limited harm. Reciprocal rank fusion merges them, and a cross-encoder reranks the best 24. The reranker reads the notes as well. |
| **Answer** | Without an LLM you get the best sentences, word for word. With one you get a written answer. In both cases, the sentence where the name was introduced is added as evidence, also word for word. Citations to passages that do not exist are removed. |

A link is stored as two positions in the source: where the reference is, and where the name is. So a note can point to the wrong place, but it can never contain an invented name.

## Results

All numbers come from real public datasets, were run on a 4-core CPU, and can be repeated with the scripts in `bench/`. The search settings were tuned on Natural Questions only. SQuAD was kept aside as the check.

**Hard questions** are the ones this project is about: the question names the topic, but the passage with the answer never does.

### Full search, real Google questions

300 Wikipedia articles from Natural Questions, 7,277 passages. Tested on 100 questions, 50 of them hard. "Top 3" means the right passage was in the first three results.

| What search and reranker can read | Hard: top 1 | Hard: top 3 | Other: top 3 |
| --- | ---: | ---: | ---: |
| Text only | 20% | 44% | 96% |
| Text + notes | 26% | **60%** | 98% |
| Text + title | 54% | 86% | 94% |
| Text + title + notes (default) | 52% | 86% | 96% |
| Same, but the reranker sees only raw text | 24% | 50% | 96% |

What this says:

- **Without a good title, notes help.** Top 3 on hard questions rises by 16 points (95% interval: 6 to 28).
- **With a good title, notes add nothing measurable here.** A Wikipedia title already names what "it" is. Notes matter more when a document covers many things or its title says little.
- **The reranker must see the context too.** Otherwise it throws away the passage that the index worked to find.

### Search before reranking

Top 5 hits. NQ has 300 questions (50 hard), SQuAD has 2,000 (65 hard).

| System | NQ all | NQ hard | SQuAD all | SQuAD hard |
| --- | ---: | ---: | ---: | ---: |
| Text only | 80.0 | 42.0 | 93.2 | 75.4 |
| Previous passage added | 76.3 | 48.0 | 83.0 | 76.9 |
| References replaced inside the text | 80.7 | 50.0 | 93.2 | 83.1 |
| Text + notes | 81.7 | 48.0 | 93.3 | 80.0 |
| Text + title | 83.0 | 64.0 | 93.2 | 93.8 |
| Text + title + notes (default) | 84.3 | 66.0 | 93.5 | 95.4 |

On the average question, notes change almost nothing, and no difference between "title" and "title + notes" in this table is statistically clear. Replacing words inside the text finds hard passages about as well, at top 1 even better, but it damages the source text, which is why we do not do it.

### The parts

| Part | Result |
| --- | --- |
| Reference model, 2,000 GAP test examples | 90.6% of links right, 77.6% of references found |
| Saying "I could not find this", threshold 6 | Keeps 100% (NQ) and 97% (SQuAD) of answerable questions. Notices 33% (NQ) and 92% (SQuAD) of unanswerable ones. 60 questions each. |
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
| Broken, empty, locked or mislabelled files | A clear message on that document. Others continue. |

## Limits

- **English only.** The reference model was trained on English. Other languages can be searched, but notes will be rare or wrong.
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

F-coref by Otmazgin, Cattan and Goldberg (MIT). Granite Embedding by IBM (Apache 2.0). Ettin Reranker by the Sentence Transformers team (Apache 2.0). Benchmarks use [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), [Natural Questions](https://ai.google.com/research/NaturalQuestions) through [BEIR](https://github.com/beir-cellar/beir), and [GAP](https://github.com/google-research-datasets/gap-coreference).
