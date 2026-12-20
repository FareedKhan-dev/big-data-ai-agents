<h1 align="center">Big Data AI Agents</h1>

<p align="center">
  <b>An agentic data pipeline for 200M+ messy web PDFs.</b><br>
  AI agents study a small sample and write the programs, labels and rules. Plain code and one small model read the rest.
</p>

<p align="center">
  <a href="https://github.com/FareedKhan-dev/big-data-ai-agents/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/FareedKhan-dev/big-data-ai-agents/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-3776ab">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2f9e44"></a>
  <a href="https://huggingface.co/datasets/HuggingFaceFW/finepdfs"><img alt="Data: FinePDFs" src="https://img.shields.io/badge/data-FinePDFs-f2b705"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#running-the-full-pipeline">Running it yourself</a> ·
  <a href="#known-limits">Known limits</a>
</p>

<p align="center">
  <img src="docs/images/refinery.gif" width="920" alt="Agents study a sample and write programs, then one read of the dataset feeds the full pipeline and the index">
</p>

## Overview

The English part of [FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) holds the text of 206,917,202 PDFs
from the public web: 2.48 TB with no shared template, about 30% of the files read by OCR. A small model that reads every
document once would need about 21,900 GPU hours.

In this project twelve AI agents study about 15,600 documents and write what a pipeline needs: the kinds of document, a
data contract for each kind, labels that quote their evidence, and extraction programs. Code and a 32M tagger then read
the collection. The run recorded here rented one GPU for 11.77 hours and a few CPU machines, and produced:

- **A lake from the full pipeline:** 8,068,000 documents as sections, typed table cells and field values, in
  14.28 GB of Parquet.
- **An index of nearly everything:** one small row for 206,916,202 documents, with each one's kind, its counts and what
  the programs found in its head and tail.
- **A measured result:** eight exams, with the predictions sealed by hash before any exam was graded.

### What makes it different

- **Agents write code, not answers.** An extraction program is a list of RE2 patterns and a short chooser. A sandbox checks
  its syntax tree, its budget and whether it memorized a label before it may run.
- **No character goes missing in silence.** The splitter's blocks tile each text, and a check stops at the first character
  without a place.
- **Every value can be traced.** The lake stores positions in the pinned source, the program or model that found the value,
  and a calibrated chance that it is right.
- **Values are accepted on evidence.** A field must pass a test on held-out labels before its values are trusted. In this run
  no core field passed, so all 34.8 million stored values wait in a review queue instead of being called clean.
- **It resumes, and it cannot overspend.** Jobs, shards and model answers are cached and idempotent, and every budget is a
  hard stop in code.

## Results

| | Full pipeline | Index |
|---|---|---|
| Documents | **8,068,000** | **206,916,202** |
| What reads them | the splitter on the whole text, programs on the first 10,000 and last 3,500 characters, a 32M tagger on the best 512 tokens | counts on the whole text, programs on the first 3,500 and last 800 characters |
| Output | 14.28 GB | 5.07 GB, 24.5 bytes a document |
| Runs on | one RTX A6000 (48 GB) with its 28 vCPUs | CPUs only |
| Failures | 0 documents | 1,000 documents never read, one row group whose read failed twice |

**Quality and cost** on 400 random documents with a reviewed answer, over six core fields (title, authors, date, issuer,
identifier, place):

| System | F1 | GPU time a document | Right values a GPU second |
|---|---|---|---|
| **This pipeline** (version 2) | **0.420** | **3.36 ms** | **386.7** |
| This pipeline before the repair loop (version 1) | 0.407 | not measured | not measured |
| Qwen3.5-4B reading every document | 0.695 | 381 ms | 5.3 |
| The index | 0.192 | CPU only | CPU only |

The 4B is more accurate on a single document. The pipeline finds 72 times as many right values for each GPU second,
which is what makes a collection of this size affordable. GPU time counts the whole main run, 7.53 hours with setup
included. Counting every hour this project rented, it is 46 times. Over the 10 million documents drawn for the full pipeline, an
estimated 55.8% of its core-field decisions are right (95% interval 53.8% to 57.7%). That estimate comes from 3,400
judged documents, corrected by the reviewed ones.

**The sealed predictions, as they came out:**

| | Prediction | Outcome |
|---|---|---|
| H1 | at least 95% of the 4B's F1, at under 1/100 of its GPU time | **not met**: 0.604 of its F1 (0.560 to 0.650), at 0.0088 of its time |
| H2 | version 2 beats version 1 | **met**: +0.0147 F1, lower bound +0.0050 |
| H3 | accepted values are at least 90% right | not testable: no value was accepted |
| H4 | the record answers more questions than BM25 passages of the same size | **not met**: 0.136 against 0.579 |
| H5 | the index loses at most 5 points on documents from new files | **met**: a drop of 0.0023, at most 0.0226 |
| H6 | where a document states its official title, ours matches it at least 85% of the time | **not met**: 0.707, lower end 0.661 |
| H7 | routing by expected gain fixes more than lowest confidence first | not testable: no value was accepted |

`notes/hypotheses.md` holds the sealed text with its tests, and `python tools/check_seal.py check` verifies its hashes.

## Quickstart

```bash
git clone https://github.com/FareedKhan-dev/big-data-ai-agents.git
cd big-data-ai-agents
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[notebook]"
jupyter lab notebook/big_data_ai_agents.ipynb
```

Run all cells. The notebook needs **no GPU, no API key and no paid request**, and finishes in about a minute. Its first run
fetches 20 public test documents from the Hugging Face Hub (about 34 MB).

| Notebook | What it is |
|---|---|
| [`notebook/big_data_ai_agents.ipynb`](notebook/big_data_ai_agents.ipynb) | **Start here.** The pipeline part by part on saved records of the real run, ending with a cell for your own text |
| [`notebook/full_study.ipynb`](notebook/full_study.ipynb) | The complete study for reading, 347 cells with every output and figure in place |

The package works on any text:

```python
from refinery import split

text = "MINUTES\nMarch 5, 2024\n\n| Item | Cost |\n|---|---|\n| Paper | $1,200 |\n"
doc = split.split_document(text, page_ends=[len(text)])
doc.check()           # raises if one character has no block
print(doc.totals())   # {'paragraph': 22, 'blank': 1, 'table': 45}
```

## Architecture

```mermaid
flowchart TB
    source[("FinePDFs<br/>206.9M documents")]
    source -- "a small random sample" --> kinds
    source -- "one ranged read<br/>per 1,000 documents" --> read

    subgraph study["Agents study about 15,600 documents"]
        kinds["Surveyor, Taxonomist, Critics<br/>19 kinds of document"]
        contract["Schema Architect, Loss Auditor<br/>a data contract per kind"]
        labels["Readers, Adjudicator<br/>labels with their quotes"]
        programs["Engineer, Reviewer, Analyst<br/>49 extraction programs"]
        kinds --> contract --> labels --> programs
    end

    subgraph run["Code and a 32M tagger read the rest"]
        read["Row group reader"]
        full["Full pipeline<br/>split, kind, programs,<br/>tagger, vote, guards"]
        index["Index<br/>programs on head<br/>and tail, counts"]
        read --> full
        read --> index
    end

    labels -- "train the tagger" --> full
    programs --> full
    programs --> index
    full --> lake[("Lake<br/>8.07M documents")]
    index --> rows[("Index<br/>206.9M rows")]
    lake --> exams{{"Eight sealed exams"}}
    rows --> exams
    lake -. "failures of a 1M trial" .-> programs

    classDef agent fill:#e9e3ff,stroke:#7c6bd6,color:#1b1f24
    classDef code fill:#ffe9d6,stroke:#d98a3d,color:#1b1f24
    classDef store fill:#dff0ff,stroke:#3b82c4,color:#1b1f24
    classDef exam fill:#eceff3,stroke:#8a94a3,color:#1b1f24
    class kinds,contract,labels,programs agent
    class read,full,index code
    class source,lake,rows store
    class exams exam
    style study fill:none,stroke:#7c6bd6
    style run fill:none,stroke:#d98a3d
```

**The agents** run under a Conductor (`refinery/conductor.py`), a plain state machine in SQLite that plans jobs, retries,
versions every artifact and survives a crash. Each agent is a prompt, a tool schema and code that checks its answer.

| Agent | Model | Job | Module |
|---|---|---|---|
| Surveyor | Qwen3.8-Flash-Next | names the kind of each sampled document | `kinds.py` |
| Taxonomist | Qwen3.7-Max | turns hundreds of names into a short list of kinds | `kinds.py` |
| Two Critics | Qwen3.7-Plus, Qwen3.8-27B | sort new documents alone, until their kappa passes 0.75 | `kinds.py` |
| Schema Architect | Qwen3.7-Max | writes each kind's fields under a seven-rule contract | `schemas.py` |
| Loss Auditor | Qwen3.8-27B | lists facts in real documents that no field holds | `schemas.py` |
| Reader A, Reader B | Qwen3.8-27B, Qwen3.8-Flash-Next | label documents, each value with the words that state it | `readers.py`, `labelling.py` |
| Adjudicator | Qwen3.7-Max | settles what the two Readers disagree on | `adjudicator.py` |
| Engineer | Qwen3.8-27B | writes and repairs the extraction programs | `loop2.py` |
| Reviewer | Qwen3.7-Max | reads the failures and says what to change | `loop2.py` |
| Failure Analyst | Qwen3.8-27B | turns the trial's failures into tickets | `loop3.py` |

**The pipeline** is plain code around a kind classifier and a small tagger:

| Step | What happens | Module |
|---|---|---|
| Read | one counted request per file an hour, then one ranged read per row group, with no file on disk | `data.py`, `passrun.py` |
| Split | blocks that tile the text, typed table cells, page furniture set aside with a reason | `split.py` |
| Kind | fastText gives the two likeliest kinds | `kindclf.py` |
| Programs | that kind's RE2 patterns run over the text's head and tail, and a chooser picks among the hits | `programs.py`, `toolbox.py` |
| Tag | the best 512 tokens go to a 32M encoder that marks the core fields | `lines.py`, `tagger.py` |
| Vote | each source is weighed by its record for that kind and field | `vote.py` |
| Accept | a calibrated chance against a threshold tested on held-out labels | `calibrate.py`, `threshold.py` |
| Route | the hardest documents go to small reader models | `route.py`, `textreader.py` |
| Guard | a value must be in the text, fit its type and hold no private detail | `guards.py`, `privacy.py` |
| Store | Parquet tables of positions, checked shard by shard | `lake.py` |
| Index | the cheap path that covers every document | `tier200.py` |

## Repository layout

| Path | What it holds |
|---|---|
| `refinery/` | the Python package, imported as `refinery`: 47 modules for the agents, the pipeline, the lake and the exams |
| `vm/` | what runs on the rented machines: setup, training, the trial, the production pass, the CPU fill |
| `scripts/` | the laptop's side: one script per stage, the session driver, the exams |
| `notebook/` | the runnable notebook and the full study |
| `tests/` | offline tests with fake models and a fake dataset host |
| `tools/` | the seal, the review sheets, a key scanner |
| `notes/` | the sealed predictions, the decision log, the facts log with sources, the review of all 49 programs |
| `runs/` | the small records the notebook reads ([what each one holds](runs/README.md)) |

## Running the full pipeline

The full run needs a rented 48 GB GPU with about 28 vCPUs and 58 GB of memory, an OpenAI-compatible endpoint that serves the
Qwen models named in `refinery/config.py`, and a Claude key for the judge. The laptop never does the
heavy work: a pipeline step refuses more than 500 documents unless it runs on a rented machine.

### Configuration

Copy `.env.example` to `.env`, fill it in and load it into your shell. Keys stay in files and are read at the first paid call.

| Variable | What it sets |
|---|---|
| `PR_QWEN_BASE_URL`, `PR_QWEN_KEY_FILE` | the endpoint that serves the Qwen models, and the file with its key |
| `PR_QWEN_MODEL_PREFIX` | the namespace your endpoint puts in front of model names, if it has one |
| `PR_CLAUDE_KEY_FILE` | the file with the Claude key |
| `PR_GPU_CLOUD_API`, `PR_GPU_CLOUD_KEY_FILE` | your GPU cloud's REST API, and the file with its key |
| `PR_GPU_CLOUD_ENVIRONMENT`, `PR_GPU_CLOUD_REGION` | where machines are created |

Name your cloud's machine types in `CARDS` in `refinery/gpu.py`. Budgets and their caps per stage are in `refinery/config.py`. A
file named `STOP` in the project's root halts every paid call.

> [!IMPORTANT]
> Start your own run from an empty `runs/` folder: `mv runs runs_study && mkdir runs`. The shipped records include this run's
> ledger, which already counts 11.77 of the 12 GPU hours, so the budget check would refuse your first machine. Two constants name
> this run's production machines and need yours: `PROD_VMS` in `scripts/exam_score.py` and `OUTSIDE_FULL` in
> `scripts/pass_summary.py`.

### Stages

| # | Stage | Command |
|---|---|---|
| 1 | Pin the file list | `python scripts/fetch_tree.py` |
| 2 | Draw the samples and measure the speed gates | `python scripts/session_a.py start --session A`, then `watch` |
| 3 | Probe the models, then review the Readers | `scripts/probe_models.py`, `scripts/review_set.py run` |
| 4 | Find the kinds of document | `scripts/loop1.py run` |
| 5 | Label the core fields | `scripts/core_labels.py run` |
| 6 | Write each kind's contract and label its fields | `scripts/kind_schemas.py` (`merge`, `pools`, `schemas`, `repair`, `refill`, `labels`, `coverage`) |
| 7 | Write the extraction programs | `scripts/loop2.py run` |
| 8 | Seal the predictions | `tools/check_seal.py write` |
| 9 | Train the tagger and run the trial on one million documents | `scripts/session_a.py start --session B`, then `watch` |
| 10 | Turn its failures into version 2 | `scripts/loop3.py` (`labels`, `tickets`, `repairs`) |
| 11 | Gate the release, then read the dataset | `scripts/session_a.py start --session C`, then `watch` |
| 12 | Index what is left on CPU machines | `scripts/tier_fill.py` (`start`, `plan`, `go`, `watch`) |
| 13 | Count the output and grade it | `scripts/pass_summary.py`, then `scripts/exam_*.py` |

Every stage can be stopped and started again. Finished jobs, shards and model answers are skipped.

### What this run spent

| Budget | Spent | Hard stop |
|---|---|---|
| One RTX A6000, in 6 sessions | 11.77 hours, $5.06 | 12 hours |
| CPU machines for the index, 7 rented | 12.87 machine hours, at most $7.72 | |
| Qwen models, billed per request | 691.70 credits, 2,972 requests | 1,000 credits |
| Claude models, as judge and second labeller | $10.96, 11,511 requests | $12 |

## What is not in this repository

- **Other people's documents.** The lake, the index and the cache of model answers quote them or point into them. The records
  in `runs/` keep ids, numbers and what the agents wrote. Text is masked to the same length, except one US federal bill.
- **Trained weights.** The scripts in `vm/` train the kind classifier, the tagger and the text reader again from the labels.
- **A replay of the full study.** It needs the records above, so `full_study.ipynb` ships with its outputs instead.

## Known limits

- **A model that reads everything is more accurate on each document.** This design trades that accuracy for scale.
- **No stored value is accepted yet.** Treat the lake as candidates with evidence and a chance, not as clean data.
- **The index is an index.** It names a kind for each document and keeps what the programs found at its two ends. Its kind was
  right for 57% of 400 checked documents, and it runs no tagger and no reader.
- **The full pipeline read 8.07 of the 10 million documents drawn for it.** The 12-hour stop came first.
- **No person checked the answers.** A Claude model read the review set and settled the gold set's disagreements.
- **One dataset, one language, one run of each step.** The input is the text FinePDFs extracted, not the PDFs themselves.

## Development

```bash
pip install -e ".[test]"
python scripts/fetch_fixtures.py                          # 20 public documents, each checked by its sha256
python -m pytest                                          # 407 tests, no network, no keys
python -m pyflakes refinery scripts vm tests tools
python tools/check_seal.py check                          # the predictions and exam rules are unchanged
```

Every decision behind the code is in [`notes/decisions.md`](notes/decisions.md) with the measurement that led to it, and every
outside fact is in [`notes/facts_log.md`](notes/facts_log.md) with its source.

## License

The code is released under the [MIT License](LICENSE). FinePDFs is ODC-BY 1.0 and CUAD is CC BY 4.0, and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists everything else this project builds on.

## Citation

```bibtex
@misc{khan2026bigdataaiagents,
  author = {Fareed Khan},
  title  = {Big Data AI Agents: An Agentic Data Pipeline for 200M+ Messy Web PDFs},
  year   = {2026},
  url    = {https://github.com/FareedKhan-dev/big-data-ai-agents}
}
```
