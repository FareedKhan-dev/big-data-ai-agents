# runs/

The records of the real run that the notebook and the tests read. The scripts write far more here: the lake, the index, the
cache of model answers and the machines' logs. Those quote other people's documents or point into them, so they are not
published.

**What is masked.** Records keep ids, numbers and what the agents wrote. Document text is replaced by `x`s of the same length,
so every count and position still holds. One document is shown whole, the US House bill H.R. 8019 of 2020, and one federal
research report shows only the place and the issuer that the programs read from it. Rented machines are numbered in the order
they were created.

| File | What it holds |
|---|---|
| `artifacts/survey_notes/v1.json` | the kind the Surveyor named for each sampled document |
| `artifacts/kinds/v1.json`, `artifacts/critic_labels/v1.json` | the Taxonomist's 30 kinds, and how the two Critics sorted new documents with them |
| `artifacts/kinds_final/v1.json` | the 19 kinds left after the rare ones were merged |
| `artifacts/schemas/v1.json`, `artifacts/schemas/v4.json` | each kind's fields as first drafted, and after the contract and the coverage gate |
| `artifacts/programs/v1.json`, `artifacts/programs_v2/v3.json` | the extraction programs as the agents wrote them, before and after loop 3 |
| `artifacts/core_development/v2.json`, `artifacts/core_training/v1.json` | the labels of the two documents above |
| `session_a/runs/home/building.parquet` | 38,400 sampled documents: ids, lengths, pages, extractor, size flag, masked text |
| `session_b/runs/reader/baseline.json` | how long Qwen3.5-4B took to read 400 documents |
| `session_b/runs/trial/release_v1.json` | the thresholds and calibration fitted on the development documents |
| `session_c/runs/lake/c/fields/004_00044/0107.parquet` | the lake's field rows for H.R. 8019 |
| `pass_summary.json` | what the production pass and the CPU fill wrote, counted once |
| `exams/card.json`, `exams/gold_scores.json`, `exams/population.json` | every exam's result, the scores on the reviewed documents, the whole-collection estimates |
| `exams/exam6_items.json` | the judge's and the gold's verdicts per document and field, as right or wrong |
| `gpu/ledger.jsonl`, `tier_fill/ledger.jsonl` | when each rented machine was created and deleted, and its price an hour |
