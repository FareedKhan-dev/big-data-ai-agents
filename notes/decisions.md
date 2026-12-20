# Decision log

Every choice made after the study was planned on Dec 16 2026, in the order it was made, with its reason and what it
changed. Code and notebook cite these entries by number (D5, D62). Times are UTC.

**The reviewer** in this log is a Claude model (Opus 5.5) reading short windows of evidence. It read the review set
(D20, D22), the 49 programs, the gold set's disagreements (D62) and 200 question grades (D65). No person checked any of
them. A **session** is one rented machine, from its creation to its deletion: A and A2 measured and drew the data, B ran
the trial on a million documents, C and C2 ran production.

## D1 (Dec 16): the test documents and the row groups they come from

- **What:** the unit tests read 20 saved documents, `data/fixtures/fixtures.parquet`. They come from file `000_00000` (the first file in path order), row group 194 (its middle one; every row in it was read by OCR) and row group 221 (the first later row group read wholly from a digital text layer).
- **How they were picked:** by fixed rules in `scripts/fetch_fixtures.py`, in order: 3 with a table, 4 digital, 3 OCR, 2 cut off, 2 over 100,000 characters, 2 under 1,500, 2 from US government hosts, then 2 at random (seed 0). The result is 15 OCR and 5 digital documents.
- **The rule they impose:** shards `000_00000/0194` and `000_00000/0221` are excluded from every pool session A draws (`data/fixtures/manifest.json`, key `excluded_from_pools`), so no test document can reach an exam or a training set.
- **Why:** the plan's Stage 0 tests its parts on about 20 saved documents. The rule of D5 allows light reads here: 1 counted request, 3 ranged reads, 35.7 MB read, 0.8 MB kept.

## D2 (Dec 16): FinePDFs groups documents by extractor, and the footer says which

- **The finding:** every row of row group 194 in file `000_00000` was extracted by `rolmOCR`.
- **What the footer shows:** the parquet footer's column statistics hold each row group's extractor as a min and a max. In this file, 285 row groups are all `docling`, 89 all `rolmOCR`, and 14 mixed.
- **Change to the plan:** session A's shard index records each row group's extractor from the footers, at no extra read. The "scans" weak-spot slice (exam 8) and any check of the mix can then be computed without reading a row.
- **The 10M draw:** it stays as sealed in the plan (random shards spread over all files). Its extractor mix is printed from the index, never tuned.

## D3 (Dec 16): page ends drift, so they are snapped to line breaks

- **The finding:** the dataset's `page_ends` are character offsets taken before a final clean-up of the text. In 7 of the 12 documents checked, the last end differs from the text's length by 6 to 25 characters, either way.
- **What the splitter does:** it moves each page end to the nearest line break within 400 characters, ends the last page at the text's end, and records every shift. On the 20 test documents the median shift is 1 character and the largest 195.

## D4 (Dec 16): a repeated header keeps its first copy

- **The rule:** a header or footer repeated across pages is set aside only from its second copy on. The first stays as content.
- **Why:** setting aside every copy would also remove a title, or the header row of a table that continues across pages, which is information the exams count as lost. Page numbers are set aside on every page.

## D5 (Dec 16): nothing is timed on this PC

- **The rule:** the laptop writes code, sends requests and runs short tests. It never does big work, and that includes timing runs.
- **What it means for the code:** the unit tests print counts, never speeds, and every budget an agent's program must meet is counted (patterns, compiled size, characters scanned), not timed. Speeds are measured only on the VM, in session A's gates.

## D7 (Dec 16): the shard draw, made exact

- **What the plan says:** the 10M is "10,000, spread evenly over all 579 files". The files hold from about 5 to about 390 row groups (67.9 MB to 4.9 GB). An equal count per file would make a document in a small file far more likely to be drawn, so "evenly" is implemented as allocation in proportion to each file's full row groups. Remainders are rounded by largest remainder, ties going to the lower file. Shards are then chosen uniformly within each file.
- **What that gives:** every document in a full row group is equally likely to be in the 10M, and the 10M holds exactly 10,000,000 documents.
- **Then:** a seeded permutation of the 10M gives the exam shards (the first 300), the trial (the next 1,000) and the building shards (the next 1,000). The rest are production-only. 100 outside shards are drawn uniformly from full shards not in the 10M.
- **Never drawn:** the D1 shards and every file's partial last row group (under 1,000 rows; 579 groups in all, a negligible share).
- **Random streams:** each purpose has its own stream derived from `config.DRAW_SEED` (20261216), so changing one count never moves another list.
- **The record:** `refinery/pools.py`, tests in `tests/test_pools.py`. The draw's manifest (counts and a sha256 per list) is written in session A, together with the code's hash.

## D8 (Dec 16): the documents inside the drawn shards

- **Naming:** a document is named `shard:row`, for example `000_00000/0194:123`. Each list is drawn with its own random stream from `config.DRAW_SEED`, from sorted candidates (`refinery/docs.py`).
- **Exam shards:**
  - `exam_random` 3,400, whose first 400 are the random gold set;
  - `questions` 500;
  - `spare` 3,000.
  - These three are disjoint.
- **Registry documents:** found by website (arxiv.org, govinfo.gov, eric.ed.gov) or by a DOI on the first page: up to 600 arXiv, 450 GovInfo, every ERIC, then Crossref to fill 2,000.
- **Outside shards:** `new_docs` 1,700, whose first 200 are the new gold set.
- **Building shards:**
  - 100 shards are for development only;
  - `development` 1,500 come from them;
  - from the rest: `embed_pool` 20,000 (the Surveyor's groups), `kind_tests` 900 and `training` 16,000, all disjoint.
- **Near-duplicates (`refinery/neardup.py`):** every building document is checked against every exam document, both for exact copies (sha256 of the normalized text) and for near copies (MinHash with 128 hashes over word 5-grams of the first 20,000 characters, LSH in 32 bands, estimated Jaccard of 0.8 or more). Flagged documents are removed and listed in `runs/pools/neardup.json`. The hash uses the prime 2**31 - 1, so no product can overflow 64 bits.
- **The Surveyor's groups (`vm/embed.py`):** 16 topic clusters (k-means of Qwen3-Embedding-0.6B vectors) by 4 layout classes (digital or OCR, short or long against the median pages), 12 documents drawn per group; a smaller group is taken whole and its shortfall counted.

## D9 (Dec 16): positions are characters, never bytes

- **The finding:** Arrow's `utf8_slice_codeunits` cuts UTF-8 bytes. On "é" it split characters and produced broken text, so slicing a whole batch with it would corrupt boundary characters and store byte positions.
- **The rule:** the 200M tier (`refinery/tier200.py`) slices each document in Python by characters. Arrow is used only for whole-text counts (`utf8_length` counts code points, the same unit as Python's `len`).
- **Checked:** on the 20 test documents, the tier's counts of characters, pages and table lines equal the splitter's.

## D10 (Dec 16): a program's size budget comes from the VM's timing

- **The finding:** a realistic program at the full 16 patterns (the stand-in in `vm/gates.py`: dates, DOI, ISBN, ISSN, report and docket numbers, issuer cues, place, title lines) compiles to RE2 size 7,457. The ceiling first written into `programs.py` (4,000) was a guess and would have refused it.
- **The change:** the ceiling is 12,000.
- **Session A's role:** the cpu200 and cpu10m gates time this exact program with every vCPU busy. If the tier misses 1.2 ms per document per vCPU, the plan's fallback applies (fewer patterns per program first). The final budget the Engineer works to is written here from those numbers.

## D6 (Dec 16): signed links are personal and are never written down

- **The finding:** the host's signed link carries the requester's address (query fields `xip` and `user_id`).
- **The rule:** the reader keeps links in memory only, never logs or prints them, and each machine resolves its own. The VM needs no login and never sees a key.

## D11 (Dec 16): session A's deadline, and a hard stop nothing can block

- **The change:** `SESSION_HOURS` is 1.75 (it was 1.5), because the GPU gates add two vLLM cold starts. About 1.3 hours are expected; the deadline is a ceiling, and the VM is deleted as soon as the copy is home. In the worst case the three sessions use 1.75 + 0.25 + 2.85 + 5.70 = 10.55 of the 12.0 running hours (a test checks this).
- **Holes found while checking `watch`, the only thing that deletes the VM:**
  - a failed step past the deadline returned before the delete branch, leaving the VM running;
  - a final copy that timed out raised and ended `watch` with the VM up;
  - with SSH broken, the loop retried forever.
- **The rule now:**
  - before the deadline, a failed step returns 2 with the VM up, so it can be fixed and the chain resumed (its finished steps are skipped);
  - from the deadline on, what exists is copied and the VM is deleted, failed step or not;
  - from 0.25 hours past the deadline (`COPY_GRACE_HOURS`), the VM is deleted through the provider's API even when nothing could be copied.
- **Tested:** every exit of `watch` with a fake provider and fake copies.
- **The fix path:** `scripts/session_a.py resume` sends fixed code and restarts the chain on the same VM. It is refused unless the VM is session A's and alive and the last copied state says failed, so two chains never run at once.
- **Still true:** only the laptop holds the provider's key, so the laptop must stay on until `watch` has deleted the VM.

## D12 (Dec 16): the GPU gates, and what counts as a pass

- **`vm/gpu_gates.py`, three steps after the rehearsal:**
  - **tagger** (venv-work): Ettin 17M and 32M, untrained, on full 512-token windows of real building documents, batch 256 for 30 seconds each, FlashAttention from the kernel hub if it loads, else PyTorch's own (recorded); real tokens a second against 700,000;
  - **reader** (venv-work): Qwen3.5-0.8B in vLLM at 30% of the card and 8,192 tokens, 320 documents of up to 8,000 characters with 200 output tokens and thinking off, 64 in flight, against 20 documents a second; then the card shared, the tagger running beside the server for 40 seconds, each keeping 80% of its speed alone;
  - **page** (venv-serve): Qwen3.5-4B in vLLM at 60% of the card and 16,384 tokens; the first OCR, uncut building document whose original PDF arrives whole from the crawl (`refinery/crawl.py`: one request at a time, a one-second pause, a 1.3 MB ranged read from the row's offset, the first record kept) has page 1 rendered by pypdfium2 at scale 1.5, and the gate passes when the server answers it.
- **A server is ready only when it answers to its own name** (an earlier server left on the port answers too), within 15 minutes, and is stopped by its process group.
- **A gate that cannot measure is recorded, never fatal:** each gate, CPU and GPU, writes `passed: false` with its error and trace, and its step ends cleanly, so the chain reaches the report, the copy home and the deletion.
- **The report counts a gate with no result as failed:** all six (cpu200, cpu10m, readpath, tagger, reader, page) must be present and passed for `all_passed`.
- **A failed gate switches to the plan's fallback** before any credit is spent (the plan's table of speed gates).

## D13 (Dec 17): what a reader returns, and what code keeps of it

- **The tool:** a reader calls one tool, `record_fields`, with one entry per document (short ids D01, D02 ... in the message, mapped back by code). Each core field has a status: found (a value and the exact words that state it), not_stated, or unclear. Unclear exists so a reader is never pushed to guess.
- **What code keeps (`refinery/readers.py`):**
  - a found value only when its quote is in the document (any run of whitespace, and the usual quote and dash variants, allowed) and the quote states the value: the same date at the value's precision (any date of the quote), the same identifier, the author surnames, or 80% of the value's words;
  - otherwise the value is unresolved, with the reason; a date after the crawl date is unresolved too;
  - emails and phone numbers are masked inside stored values; an identifier is never masked, but one that is a phone number is refused.
- **Packing:** by estimated tokens at 3.5 characters a token until the probe measures the real ratio, up to 60,000 tokens or 25 documents (8 for kind fields). A pack whose answer is cut off is asked again in halves, a skipped document alone, at most three levels deep; a document never answered stays, every field unresolved (`refinery/labelling.py`).
- **Documents cannot break the message:** a document's own `<document` or `</document` text is made inert before packing.
- **Kinds:** once loop 1 has its list, the same tool also takes the document's kind, as an enum of the list's names, so a reader cannot invent one. Without a list the request is unchanged, byte for byte.

## D14 (Dec 17): the development set's two halves and the review set

- **The halves:** the 1,500 development documents in a seeded order (`stream(DRAW_SEED, "development_halves")`), cut in two. The first 750 make choices and run the release gate's precision check; the other 750 set one accept threshold per core field.
- **The review set:** the first 150 of the first half, the documents the reviewer checks value by value. Both readers label them in packs, and Reader A also labels the first 100 one at a time (the packing test, charged to the probe sub-cap, as in the plan's credit table).
- **Scoring the review (`tools/adjudicate.py`):** an item per document and core field; readers that agree under the sealed rules share an entry, each differing value comes with the words around its quote. A value counts as given only when code kept it (found), as in the pipeline. The packing test bootstraps the single-minus-packed accuracy per document; packs of 25 stay unless the one-sided 80% lower bound is above 2 points. The readers' gate is accuracy of at least 90% of core values.

## D15 (Dec 17): loop 1 in code

- **`refinery/kinds.py`:** the Surveyor (3.8-Flash-Next, one request per survey group of 12, short views of 2,500 tokens from the start and 500 from the end), the Taxonomist (3.7-Max, 24 to 30 kinds plus 'other', each kind listing its notes' ids, checked for size, coverage, the 1% and 10% rules), and two critics (3.7-Plus and 3.8-27B) that sort the same 300 new documents in packs of 25 through a tool whose kind is an enum of the list. Kappa over documents both sorted; the ten kind pairs they split on most go back to the Taxonomist with the opening of two documents each.
- **`scripts/loop1.py`:** the 64 survey groups are Conductor jobs run 8 at a time (`Conductor.run_parallel`, new); the rounds are one job after them. The Conductor now takes its lock for reads too: a test of 40 parallel jobs found a read racing a write on the shared connection.

## D16 (Dec 17): session A's CPU gates timed the wrong thing; session A2 measures again

- **What session A found:** cpu200 2.93 ms (needs 1.2), cpu10m 36.8 ms (needs 6), read path 0.055 GB a second streamed and 0.040 whole (needs 0.2).
- **What was wrong with the measurement:**
  - the gate divided the pool's wall time by the documents, so process start-up, model loading (a 512 MB stand-in fastText model in each of 28 processes) and an uneven split (40 shards over 28 processes) all counted as work. Each worker timed its own steady state, and that figure was dropped;
  - the read-path gate used 16 connections on one file at a time, while the read step had reached 0.13 GB a second with 24 connections across files.
- **The change:**
  - a CPU gate now decides on the steady state, the workers' own CPU seconds over the documents, with the wall figure kept beside it, and runs four shards per process;
  - `vm/profile_cpu.py` times every part of both tiers in one process, overall and by document length, and reads with 16, 32 and 64 connections across six files.
- **Session A2** (`scripts/session_a.py --session A2`): setup, index, draw, read, docs, both CPU gates, the parts profile, the read path, the read profile and the text reader's gate again; about 25 minutes, deadline 1.0 hour, only small JSON files come home. It starts only after session A's VM is deleted (both share runs/gpu/vm.json).
- **Expected:** the 10M CPU part stays several times over its budget even in the steady state (about 26 ms a document after start-up), so it needs engineering; what to change waits for the profile.

## D17 (Dec 17): the text reader's server needs vLLM's own tools on its path

- **What happened:** the reader gate runs from venv-work and starts vLLM from venv-serve. vLLM's FlashInfer sampler builds itself with ninja on first use, ninja lives in venv-serve, and the server inherited venv-work's path: it ended with code 1 (`FileNotFoundError: 'ninja'`). The page gate, run from venv-serve, built the same sampler and passed.
- **The fix:** `start_server` puts venv-serve's bin first on the server's path. A2 runs the reader gate again.

## D18 (Dec 17): session A2's numbers, and what each gate now decides

Session A2: spot A6000, 07:22 to 07:43, so sessions A and A2 used 0.89 running hours and $0.36 together; the VM is deleted.

| Gate | Needed | A2 measured (every vCPU busy unless said) | Decision |
|---|---|---|---|
| 200M tier, CPU | 1.2 ms a document a vCPU | 1.137 ms in the steady state (112,000 documents, 28 processes); 1.81 counting start-up | passes at the full 16-pattern stand-in: the Engineer keeps 16 patterns; session B times the real programs again |
| 10M CPU part | 6 ms | 12.54 ms in the steady state (24.9 counting start-up) | fails; engineering first (below), then the plan's fallback (programs on the opening and end only) if still short |
| read path | 0.2 GB a second | 0.122, 0.139, 0.123 GB a second with 16, 32, 64 connections over 6 files (one counted request a file); the gate's own run 0.068 streamed, 0.048 whole files | limited near 1 Gbit a second, whatever the connections: the flavor is not network-optimised. Session C's single pass waits on the network (about 5.3 hours for 2.48 TB); decided before session C (below) |
| tagger | 700,000 tokens a second | 1.33 million (Ettin-17M, PyTorch's attention) | passes: Ettin-17M |
| text reader | 20 documents a second | 19.73 (320 documents, prompts of 1,269 tokens on average, 200 out) | at the line: the plan's fallback, fewer hard documents, would cost about 1.4% of them; kept as planned |
| the card shared | each keeps 80% | the reader keeps 45.8%, the tagger 55.2% | fails: the plan's fallback, the text reader waits until tagging ends |
| page reader | it answers | answered (session A) | passes |

**Where the 10M part's time goes** (one core, 6,000 documents, mean 18,803 characters; `profile_parts.json`): the splitter 1.97 ms (6.49 on the longest quarter), a program on the full text 1.20 ms each and three a document (3.65 each on the longest quarter), tokenizing one document at a time 1.64 ms against 0.25 in a shard's batch, the rest under 0.1. With every vCPU busy each part costs about twice its one-core time (28 vCPUs are 14 cores with two threads).

**Engineering planned for the 10M part, each change proven to give the same output:**
1. tokenize a shard in one batch (1.64 to 0.25 ms on one core);
2. a program first runs one RE2 Set over the text to learn which of its patterns match at all, and searches only those (the plan's first design: count hits, then find them only where they are);
3. measure the splitter's longest documents, and speed up its hot loop if one stands out.
The real programs and the new parts are timed again at the start of session B, as the plan already does for the 200M tier.

**Session C, since the pass waits on the network:** the CPU has room in a 5.3-hour pass (200M tier 65 vCPU-hours, 10M part 35 at today's speed, against 28 vCPUs times 5.3 hours), so both tiers fit. The choices: a longer session C (about 7.1 hours, all three sessions about 10.8 of the 12.0 hours), the plan's fallback (an even share of every file, at least 100M documents, about half the reading), or a network-optimised machine for session C if one with a 48 GB card is in stock (to check, read-only, before session C).

## D19 (Dec 17): what the probes measured, and two fixes they forced

`scripts/probe_models.py`, 6.4 credits by the ledger (Qwen3.8-Omni-Flash priced at 0.5 until a balance reading says otherwise) and under $0.0001 of Claude. Full rows in `runs/probes/probes.json`.

| Probe | Result |
|---|---|
| hello, thinking off | Qwen3.8-27B, 3.8-Flash-Next, 3.7-Plus, 3.7-Max and 3.8-Omni-Flash answer; no reasoning text from any of them. Qwen3.8-Max still answers HTTP 403 "Model access denied", so the plan's fallback holds: 3.7-Max takes every Max role |
| tool call (one document, six core fields) | Flash-Next, Plus and 3.7-Max: all six right. 27B: all six right only after the two fixes below |
| long prompt (420,423 characters of real documents, code words at both ends) | Flash-Next, Plus, 27B and 3.7-Max all accept about 111,700 tokens and return both code words (4.5, 38.8, 22.0 and 5.2 seconds) |
| long output (count to 2,000, 8,892 tokens) | all three finish, none cut off: Flash-Next 64 s, 27B 100 s, Plus 144 s |
| the 429 wall (Flash-Next, one attempt each) | 8 in flight: 8 answered; 12 in flight: 2 answered, 10 refused with HTTP 429 |
| Claude | Haiku 5.5 and Sonnet 5.5 answer |

- **Characters per token:** 420,423 characters made 111,749 prompt tokens, 3.76 a token. `readers.CHARS_PER_TOKEN` stays 3.5: it overestimates tokens by about 7%, so packs stay under their budget on denser text (D13).
- **At most 8 requests in flight, across every script together:** the wall sits between 8 and 12, so paid scripts run one at a time, each with the client's default of 8.
- **27B's tool calls, two fixes in `refinery/clients.py`:**
  - 27B sent the documents as one JSON string (`{"documents": "[{...}]"}`), so the parser walked the string character by character. `coerce` now decodes a string wherever the tool's own schema asks for an array or an object, and nowhere else;
  - inside that string 27B closed its brackets out of order (`}]}]` for `}}]`). `repair_json` closes skipped containers first, drops a closer with nothing to close, and closes what is left open at the end, outside string literals. A repaired call is marked (`repaired`), and the labelling log counts them.
  - Both run when a reply is read, so a replay from the cache gives the same arguments. Neither can plant a value: every value still has to pass the quote and type checks. The tool probe, replayed from the cache at no cost, now gives 27B all six fields right.

## D20 (Dec 17): the review set's first round, and what reading 150 documents fixed

**The round.** Three readers in packs of up to 25 on the 150 review documents, and two of them one document at a time on the first 100 (the packing test). The reviewer checked every core value against the document's own words: 900 values, 31 skipped as truly ambiguous, 431 not stated.

| Reader | Requests | Right (of 869) | Precision of values given |
|---|---|---|---|
| A, Qwen3.8-Flash-Next in packs | 13 (19 before the parser fixes), 5 re-asks after early stops | 0.880 | 0.850 |
| B, Qwen3.7-Plus in packs | 8, no re-ask | 0.869 | 0.802 |
| C, Qwen3.8-27B in packs (added, D19) | 9, 1 re-ask | 0.900 | 0.899 |
| S, Flash-Next alone (100 documents) | 100 | 0.865 | 0.876 |
| T, 27B alone (100 documents) | 100 | 0.880 | 0.919 |

- **Packing does not cost accuracy:** single minus packed is -1.3 points for Flash-Next (one-sided 80% bound -2.7) and -1.9 for 27B (-2.9), so packs of 25 stay.
- **No reader reaches the 0.90 gate on this round** (27B at 0.8999). D21 says why and what was done.
- **Credits:** probe 46.4 and core_labels 8.4 by the ledger. The probe stage held both single-document packing tests (200 requests), so 20 credits moved from kind_labels (170 to 150) to probe (35 to 55); the sub-caps still add to 980.

**Fixes the reading found, each with a test, none able to plant a value:**
- `refinery/clients.py`: a list whose object was left open (Flash-Next), a stray `{` after a value (27B, which `readers.entries` merges back into its document), trailing commas and text after the value are repaired; a tool call written as text is recovered only when one tool was offered, and an `<invoke>` block naming another tool decides alone.
- `refinery/readers.py`: a quote may have markdown between its words (`**`, `#`, table bars); a numbers-only date states both readings, day or month first, with a year of 2 or 4 digits, spaces around the separators or en dashes ('4 / 9 / 2016', '30/03/15', '1-1-23'), and the matching rules judge the reading.
- `refinery/toolbox.py`: '4th day of FEB. 1986'; an ordinal apart from its day ('5 th June 2016'); a hyphenated date only when one part is over 12.
- `refinery/matching.py` (before any sealing): an identifier's label ('No.', '#', a short 'Word:') is formatting; a title printed beside a name ('MATEY, Circuit Judge') is not a first name, and a surname printed alone matches any initial; in a case caption the parties' roles and 'et al.' are formatting. Replayed from the cache, A and B then agree on 754 of 900 values (747 before).

## D21 (Dec 17): the review's conventions go into the field rules, and the readers are measured again on documents that did not shape them

**Why.** Most first-round errors were conventions the field rules never stated. For 27B's 87 errors: 23 places, mostly taken from an author's affiliation, a meeting's venue or the place a document is about, or missed when the issuer's address or name gave it; 13 author lists that left out whoever signed or prepared the document, or the judge who wrote an opinion; 19 issuers missed, taken from an affiliation, or wrong; 10 dates, half of them dates of events or of other documents. The plan's fallback for a failed gate (packs of 10, 8,000 training labels) answers a packing problem, and the packing test found none.

**The rules written out** (`readers.FIELD_RULES`; the first rules stay as `FIELD_RULES_V1`, so the first round replays from the cache only and can never be paid for again):
- title: as printed; not a section heading, a series name, a label such as 'Annex 1' or 'Exhibit A', or an event's name; a letter's subject line; a court decision's parties ('X v. Y');
- issuer: the issuing organization, or the journal, magazine or paper series of an article; never an affiliation or a sponsor;
- authors: bylined writers, whoever signs a letter, memo, order or minutes ('Respectfully submitted', 'Recorder:', 'Prepared by'), the judge who wrote an opinion; not people listed, quoted or approving;
- date: not a deadline, a reported event or another document's date; a notice with no date of its own takes its event's date;
- identifier: an ISSN only for a whole journal issue, never for one article; never a web address;
- place: where the issuer is, by its address or its name; never an affiliation, a venue or a place the document is about.

The same rules reach the Adjudicator, the Schema Architect and the Engineer, which read `FIELD_RULES`.

**Conventions too rare for the rules, applied in every review and in the gold:** a repository's number printed in a citation is the identifier ('Honors Theses. 561.'); a periodical issue (newsletter, bulletin, newspaper) has a title only if its masthead's name is printed, no single author list, and a date or identifier only when the issue's own is printed; a value the document gives two ways (two printed titles, a docket and a signature that name different people) is skipped.

**Measuring again.** The rules came from the review set, so its second-round score is optimistic. The three readers also read a check set: the next 40 documents of the first development half (R150 to R189), reviewed the same way. The gate is read on the check set; the review set's second round is reported beside it.

## D22 (Dec 17): the check set, the readers chosen, and how the core labels fit their credits

**Repairs to what code reads from a reply** (each with a test; each runs when a reply is read, so replays apply it; none can plant a value, because every value still passes the quote and type checks):
- `clients.coerce` unwraps a one-item list where the schema wants an object or a string (27B wrapped the authors slot, and wrote `"status": ["found"]`), and moves fields nested inside a child object up to their parent (Flash-Next nested a document's other fields inside its open title);
- a bare string in a field's slot is its own quote (Plus gave titles that way), so it is kept only where the document prints exactly those words;
- `readers.salvage` cuts entries out one by one when a list broke (27B closed its stringified list after one entry and reopened it), so those documents are not asked again; a re-ask that a cache-only replay cannot serve is logged and skipped.
- The Adjudicator wrapped 40 of 200 text values in one-item lists, which the check refused as "value not text"; `settle_pack` unwraps them.

**Bugs the check set's documents exposed in the quote check and the matching rules.** Each is general and tested. They are noted because they were found while reviewing the very documents the gate is read on:
- folding dropped every character with no ASCII form, so a Japanese issuer or title had no words at all: the quote check refused a value equal to its own quote, and any two Japanese titles compared as equal. `matching.fold` now keeps letters it cannot reduce, `words` makes each kana, Chinese character and Hangul syllable a word, and an apostrophe of any shape joins its word;
- `parse_date` read a stored month ('2018-06', the form readers are asked for) as the year 2018, so the check and every score compared months as years. A whole string written as an ISO month now keeps its month (inside text, '2011-12' stays a financial year). Ranges now state both ends ('April-May 2014', 'May 6-7, 2017'), a numbers-only date states its month and year ('PL00-06/18', '1-1-23'), and an ordinal may sit on a line of its own ('9\nth\nJuly 2018'); '2024 年 5 月 9 日' and its Korean form parse;
- a web address runs a name's words together, so 'ChurchillDowns.com' now states 'Churchill Downs';
- a postal code is formatting in a place ('Palayamkottai- 627 002 Tirunelveli').
Replayed from the cache at no cost, the quote-check fixes changed the status of 3 first-round values and 15 second-round ones (6 of them R150's); with the matching changes, every first-round score moved by at most one item (27B in packs now 782 of 868, 0.901, which passes the review set's gate by that item).

**The check set** (R150 to R189, 40 documents, 225 judged values after 15 skips): the verdicts follow the conventions above. New ones: a brief is titled as printed, filed by its party (the court only receives it), and signed by its counsel; a news release is issued by its company, not the wire service that carries it; a conference paper is dated by its presentation, at the precision printed; the place may come from the issuer's name ('University of St Andrews', 'SunnyHost Australia').

| Labels | Review set (868) | Check set (225) | Precision on the check set |
|---|---|---|---|
| 3.8-Flash-Next (A2) | 0.899 | 0.871 | 0.887 |
| 3.7-Plus (B2) | 0.859 | 0.858 | 0.821 |
| 3.8-27B (C2) | 0.921 | **0.907** | 0.927 |
| 27B and Flash-Next, disputes settled by 3.7-Max (M2) | 0.933 | **0.920** | 0.922 |

- **The gate passes for 27B alone and for the Adjudicator's merge, and for no other reader.** Both clear it narrowly: with 225 values a point is about two values, and the fixes above turned five of 27B's check-set values from refused to right (R150's date and issuer, R163's issuer, R187's and R188's dates); without them 27B has 199 of 225 (0.884). The fixes are general, so the true rate on new documents is likely between the two.
- **What the referee adds:** where 27B and Flash-Next agree (84% of values) they are right 97.3% of the time; on the 16% they dispute, 27B is right on 63% and Flash-Next on 47%, and one of them on 87%. A perfect referee would reach 0.956; 3.7-Max reaches 0.920 on the check set and 0.933 on the review set, about 1.3 points above 27B alone on both. It cost 3.5 credits for 190 documents' disputes (7 requests, then 0.5 for one changed pack).

**Choices (in `config.READER_A`, `config.READER_B`):**
- Reader A is 3.8-27B: the training labels, development, and every kind pool's labels.
- Reader B is 3.8-Flash-Next: development and the sealed kind pools only, as the second opinion the Adjudicator settles. Plus is dropped: it is the least precise, and it invents places from subjects and authors from organizations.
- Packs stay at 25 documents (the packing test). The plan's fallback of packs of 10 answers a packing problem that does not exist, so `scripts/core_labels.py` no longer falls back; it stops if the review stops backing its readers or its packs.

**Credits.** The plan's 16,000 training labels assumed 25 documents a request; packs filled by tokens hold about 19 (190 documents made 10 packs). 27B asks again for about 27% of its packs and Flash-Next 36%, and two thirds of development's documents hold a dispute, which six documents a request would have made the Adjudicator's dearest part (about 81 credits). So:
- the Adjudicator is packed by tokens like the readers (about 28 credits for development, by the review's rate), and a dispute left unanswered is asked once more in a pack of 6;
- the run does development first (27B about 20 credits, Flash-Next about 22, the Adjudicator about 28), then measures what 27B really cost per document there and sizes the training set to 92% of what the sub-cap has left, at most 8,000 documents (the plan's own fallback size), recorded as the artifact `core_training_plan` so a resumed run asks the same jobs. By the review's rates it comes to about 7,900.
- Consequence: kind pools need 160 labelled documents a kind, so with about 8,000 training labels a kind must hold about 2% of the documents to keep its own pool; the merge step will fold more small kinds into broader ones than 16,000 labels would have.
- The 20 credits no stage holds (the sub-caps add to 980) stay unassigned.

**Credits by the ledger now:** probe 46.4, core_labels 21.0 (review set 17.0 before the referee).

## D23 (Dec 17): loop 1 and the core labels, and session B's code (threshold, guards, lake, pipeline, calibration)

**Loop 1** (`runs/logs/loop1_run.log`): 64 survey groups read, 731 of 768 notes usable; the Taxonomist's 30 kinds; the critics (3.7-Plus and 3.8-27B) agreed at kappa 0.802 on 275 of 300 kind-test documents in round 1, over the 0.75 gate, so the loop stopped. 17.7 credits of the 80 'kinds' sub-cap.

**The core labels, development** (1,500 documents, both readers, disputes settled by 3.7-Max in 59 requests): 2,038 disputes over 1,500 documents. Status of the merged labels by field: title found 1,284 (not stated 203), authors 556 (910), date 813 (617), issuer 1,010 (416), identifier 323 (1,174), place 684 (805); unresolved or unclear at most 76 a field.
- **A slip in the Adjudicator's kinds:** 75 of the 336 kind disputes came back with no kind. 3.7-Max answered every one, but wrote the kind into the `status` slot (65), as a one-item list (6), as free text with the listed kind in the status slot (3) or with underscores ('financial_report', 1), and code took it only from `kind_name`. `adjudicator.kind_decision` now reads it from any slot, and a free-text kind beside a listed one ('technical report' with 'other') takes the listed one. Read again from the cached replies, all 75 give a listed kind; the development labels are rebuilt from the cache at no cost once the run ends.
- **Training:** the plan artifact says 8,000 documents for 27B (the cap), sized from development's measured cost.

**The accept threshold (`refinery/threshold.py`).** The fixed-sequence test first started at 30 accepted values, where 30 of 30 cannot clear a 99.2% bound of 0.947, so it stopped at its first test. Then it started at the fewest values that could pass at all, which left no slack: one wrong label among them stopped the sequence (24% of runs in a simulation). It now starts at the boundary between tied chances that the calibrated chances themselves predict most likely to pass (the number wrong among the first n has mean sum(1 - p) and variance sum(p (1 - p)), against the most wrong the bound tolerates, computed in closed form from the binomial), then steps by a fiftieth of the values. The start reads the chances and the counts, never the labels, so the test keeps its level: in 200 runs of an overconfident model (true chances 0.02 under the stated ones) the promise broke in 2 (the level is 0.8%; the Clopper-Pearson bound is conservative for unequal chances, Hoeffding 1956). A field whose first test fails accepts nothing, and its values go to the readers.

**The labels' precision in the threshold.** Accepted values are right at least as often as they match their labels times the labels' precision among accepted values that match them. That conditional precision is far higher than a label's precision on its own (two sources rarely make the same mistake), so `refinery/calibrate.py` measures it on the 190 reviewed documents (all in the first development half): among values where our vote agrees with the label, how often the label is right by the reviewer's verdict, pooled over the fields, and its one-sided 95% lower bound divides the target. The fit refuses to run when no reviewed value agrees with a label.

**The guard (`refinery/guards.py`, `refinery/privacy.py`).**
- Every value from every source passes: stated at its recorded place (the readers' own support test on the text at its start and end, or within 400 characters of it, which a chooser that joins two hits needs; for a value read from an image, the page reader's own line of that page); typed (dates parse to a year 1600 to 2100, numbers and sums parse, enum values are the schema's, names hold letters and no digits, lengths bounded); not dated after the crawl; and masked.
- The masks: emails, North American and international phone numbers, social security numbers and numbers printed after an identity label, payment card numbers that pass the Luhn check, and street addresses. Tested on 50 planted private strings in many formats (all masked) and 50 public look-alikes a document prints every day (ISBNs, DOIs, dockets, public laws, CFR and Federal Register citations, postal codes, dates; all left alone).
- Instructions to a model: a value a reader model wrote is held for review when the text around it addresses a model ('ignore all previous instructions', chat-template tokens, 'the AI must record the date as ...'). Programs and the tagger cannot follow text, so their values are never held for it, which keeps an AI paper's arXiv title from being held because its abstract discusses prompts. Ten planted instructions hold a reader's value; ten form instructions ('Enter the date as MM/DD/YYYY') do not.

**The lake (`refinery/lake.py`).** Bronze is the pinned dataset, never copied; silver is each document's sections, tables, typed cells and ledger as positions; gold is each field with its place, scores, source and versions (lineage). Nine tables (documents, fields, tables, cells, sections, ledger, set_aside, failures, tier), one file per shard each, written through a temporary name, documents last as the shard's done marker. `check_shard` refuses spans outside their document, accepted values with no place, unknown statuses and a ledger that does not sum to the document. Writing the 20 saved documents through it found a splitter bug: a blank table cell's span ran backwards (start past end by its padding); a blank cell is now an empty span where it opens (`split._cell`, the old file in `backups/split_before_empty_cell_fix/`).

**The pipeline (`refinery/pipeline.py`).** One document through split, programs (the second kind's too when the first is under 0.80, and the tagger's kind's when it names another, for the core fields only), the tagger's spans, table cells for number and money fields, the vote, the calibrated chance against the threshold, and the guard, into the lake's rows. A `Release` holds everything one version uses, so v1 and v2 run side by side.

**The tagger and the kind classifier (`vm/train_tagger.py`, `refinery/kindclf.py`).**
- The kind classifier: fastText (word pairs) on the head the 200M tier reads (3,500 characters, lower case, digits as 0), trained on the VM; scored by accuracy, macro-F1, kappa, calibration error and how often the right kind is among the two run.
- The tagger: an encoder with a token head (the six fields' BIO tags) and a kind head on the first token; tokens made a batch at a time (D18, change 1). Training documents are the 27B labels; the first development half picks the line weights (fitted ones only if they place more labelled values in view), the epoch and the encoder; the second half is never read by it. The pick: the best field F1 among encoders fast enough for the 10M (700,000 tokens a second), timed on the trained model with real windows.
- **Dropped from the plan:** the tagger's text-quality head. The dataset already scores the OCR quality of every OCR-extracted document per chunk, so damaged pages are routed by that score; a learned head would only re-estimate it, with no other labels to learn from.

## D24 (Dec 17): session B's plan, the readers' design, and the hard documents

**The plan** (`scripts/session_a.py --session B`, steps in `B_STEPS`): setup; the kind classifier; the 200M tier timed with the real classifier and programs (`vm/gates.py cpu200 --real`); the tagger prepared, the three encoders trained the same way and the rule's pick; the development pass and release v1's fit; the kill-and-resume rehearsal with the real parts (`vm/rehearse.py real`); the 1,000 trial shards; v1 on every exam document; the hard documents; Qwen3.5-4B's baseline for H1, early so a late cut cannot lose it; then the text reader (prep, tune, dev, route) and the page reader. Deadline 3.0 running hours (the plan's 2.85 with slack), copy grace 0.25; A and A2 used 0.89, so B and C with their graces fit the 12-hour cap.
- `start --session B` refuses to rent a card until every input exists: seven artifacts (core training and development labels, the final kinds, schemas, kind pools, kind labels, programs), the review's verdicts, and session A's index and lists. It sends only the building documents some artifact names (zstd), with a manifest of each artifact's version and sha256.
- What comes home: every result, the lakes (v1, v1 exams, v1r), the hard documents, the tuned reader's adapter and the picked tagger's weights (session C trains both further). The fastText model (about 0.5 GB) and the readers' exported models stay on the VM: session C retrains the kind classifier and re-exports the base.
- Copies now stream through a temporary file (the lakes would not fit comfortably in memory), and a finished chain whose copy still lacks a file is deleted after three complete copies, not kept to the deadline.

**Bugs found while mapping the plan:** the page reader's step runs in venv-work, where pypdfium2 and Pillow were not installed (only venv-serve had them); `vm/setup.sh` now installs and checks them there. The tagger's pick exited cleanly when no encoder met the speed gate, which would have failed later inside the trial; it now stops the chain at once (exit 2), with the VM still up for a fix.

**The trial's shard loop overlaps the GPU and the CPU:** the GPU tags shard i+1 while the worker pool runs shard i's plain-code part, one shard on each, and the shards reach the writer in their order. Sequential, the 1M trial would take about 17 minutes and session C's 10M about twice what it needs.

**The real rehearsal:** the trial's own `run_shards` on the first two trial shards, once clean, once with an exact hard exit after its first shard (`PR_KILL_AFTER_SHARDS`, `os._exit(9)` in the writer: no cleanup of the reader thread, the worker pool or the GPU work) and then resumed. Every lake table must match the clean run's, floats to 4 decimals (the tagger's GPU arithmetic may differ in the last bits), and every character must be placed.

**The 200M tier with the real parts:** each kind's one program for the tier is the kept program with the best mean F1 over the core fields on its validation pool (`tier200.tier_programs`); timed as session A2 timed the stand-in, the shards read from the host into local files first so the reading is not timed.

**The hard documents for loop 3** (`vm/trial.py hard`): 5,000 trial documents drawn uniformly, in a seeded order, from every document v1 did not take straight through or that failed a step, so they show the failures in proportion; none may be a near copy of an exam document (the same MinHash check as session A, against all 10,543 exam documents, the outside documents of exam 7 included). 6,000 candidates are drawn to cover what that check removes. Their texts are read again from the host and stored with v1's outputs.

## D25 (Dec 17): a field no source finds can be stored as not stated, where that is measured to be true

The pipeline stored every field no source found as `not_found`, so a document with no identifier (most of them: the development labels call it not stated on 1,174 of 1,500) could never count as straight through, and the straight-through rate the plan reports would be near zero by construction. Document-processing teams count a document as straight through when nobody needs to touch it, and a field the document does not have needs no one.

- **The rule (`calibrate.absences`), the thresholds' rule applied to absence:** on the second development half, among the known items the vote leaves empty, count how many labels say not stated. A field's absence is trusted when that rate's one-sided lower bound (the thresholds' level, 0.8% each) reaches 0.90 divided by the readers' own precision on "not stated", measured on the 190 reviewed documents (`calibrate.absence_label_precision`), and at least 30 empty items back it. The six absence promises form their own family at 95%, beside the thresholds' six.
- **What changes:** where the rule holds, an empty core field is stored as `not_stated` (`pipeline.process`, `Release.absent_ok`); elsewhere it stays `not_found`. A settled field is accepted or not stated (`lake.SETTLED`): straight through means every core field settled, and the readers route only documents with a field not settled (`route.select`, `vm/readers.py hard_docs`), with not stated as its own state in the routing gains.
- **What does not change:** accepted values and their thresholds; kind fields (no absence rule for them); and the exams, which already score an empty field as our answer "not stated".

**A fact found during the core labels run:** the provider rejects some packs with HTTP 400 `data_inspection_failed` ("Input text data may contain inappropriate content"), 28 of the run's first 1,777 requests. A rejected pack returns no tool call, so `labelling._label_pack` asks again in halves, three levels deep, and only the flagged document's last small pack stays unlabelled. The ledger records these rejections at 0 credits; a balance reading shows whether they are billed.

## D26 (Dec 17): the quote finder moves to RE2, after it hung the schemas run

**What happened:** the schemas step stopped making requests with six kinds in flight while one core stayed busy (19 CPU seconds in 20). `readers.find_quote` built a Python regular expression from a model's quote, with a gap between words that may hold whitespace, `*`, `#`, `|` and spaced dashes. A quote whose words are such marks themselves (a table row, `| 2019 | 2020 |`, or a contents page's dash leaders) lets each word and each gap match the same characters in many ways, so a search that fails backtracks without end: four bars before a missing word against 400 bars never finished. The run was stopped (its worker process first, then the shell, so no process was orphaned); its requests were cached and its jobs resume.

**The fix:** the same pattern, compiled by RE2 (`google-re2`, already the engine of every program), which takes time linear in the text whatever the pattern holds. Two details keep the old meaning: RE2's `\s` is ASCII only, so the gap spells out Python's whitespace (`\p{Z}`, the C0 separators, NEL), and RE2 has no lookbehind, so "a dash between spaces" is written as whitespace, a run of dashes, whitespace, which also accepts the dash variants and a double dash ('A -- B'). A first attempt that instead dropped mark-only words from the quote was tried and rejected: it lost a quote holding a table rule (`|---|`), whose dashes sit between bars, and moved 286 of the stored quotes.

**What it changes in stored labels:** nothing. Every found value of the core labels (28,329 in training and development) was located again with the old finder and with the new one: 28,328 get the same place, and one ('Jerry Cronin', 'Chairperson') gets an earlier place holding the same words with an en dash between them, which the old gap did not accept. None of the 547 quotes rejected as "not in the document" is found by the new finder. The stored artifacts are kept as produced. The old file is in `backups/readers_before_quote_backtracking_fix/`.

## D27 (Dec 17): a contract for every kind field, checked before any label is paid for

**What the schemas held (v1, 175 fields in 18 kinds):** reading every field before the kind labels found breaches that labels would have turned into wrong data:
- defaults a reader would fill in: `meeting_type` with not stated "regular_meeting", `quorum_status` with "assumed_present", `currency` "Default to USD" (USD was missing from its values), `effective_date` "use the core date field value";
- private data: a registration form's applicant name, nationality, test score and outcome, and a newsletter's prayer requests (illness) and deaths;
- one of many items: every event program field described one session or race, and most product catalog fields one listed product;
- summaries and long passages: abstracts, About sections, "a concise phrase summarizing", units converted;
- repeats of core fields: headline, a letter's subject line, DOI, case and bill numbers, the organization that issued it;
- evidence copied from particular documents with the revision's ids (47 fields), which would have steered readers.

**What changed:**
1. `refinery/schemas.CONTRACT` states seven rules (one value, the document's own words, not stated means not given, enum values, private data, evidence, core repeats) and `contract_findings` checks them by code. It found 99 of the 175 fields; the reviewer (`tools/review_aids/schema_findings.py`, REVIEW) added 17 that its patterns missed, each with a reason.
2. **Repair:** one 3.7-Max request per kind with the findings (18 requests). Fields without findings are kept as they were; a rewritten or new field is kept only when it passes `vet_field` and the whole contract again; catch-all enum values are removed by code. Schemas v2.
3. **The review's drops after the repair** (AFTER_REPAIR): five repaired fields still broke a rule in substance while passing code's patterns (an About section cut at 300 characters, quoted executives gathered from the whole release, a key performance indicator chosen by judgement, a product's warranty and certifications in a catalog of many products).
4. **Refill:** one request for each kind left with fewer than four fields (event program 0, registration form 3, product catalog 1), asking for whole-document fields under the same contract. Schemas v3: 132 fields.
5. **Coverage, after the labels:** a field stays only when Reader A found it in at least 10% of its kind's labelled documents (16 of 160), the plan's rule measured on 160 documents in place of the audit's 8 or 16, and when its values do not repeat a core field's (90% the same under the sealed rules, over at least 8 documents). The audit's rule had let a field in on one document of eight (correspondence's storage requirements). Loop 2 reads the version this writes.

**Cost:** repair 9.0 and refill 1.5 credits from 'kinds' (66.5 of 80 spent). **Guard found by a test:** a rerun of the repair after the refill would have rebuilt v2 from its cached jobs over the later version; the repair now refuses a schemas version that has been through the contract, and the refill and coverage steps each run once.

## D28 (Dec 17): opening the job file never takes a live run's jobs

**What happened:** while the kind labels ran, we opened the Conductor's file from a second process to read an artifact. Opening it ran the recovery meant for crashes: every job in state `running` went back to `pending`, including the 8 the live run was working on. The live run's other threads then claimed some of those jobs a second time, so the same pack was asked twice. The ledger shows 6 requests sent twice (1.2 credits) before we stopped the run (its worker process first, then its launcher).

**The fix:** a claim records the worker's process id (`<pid>/<name>`), and recovery resets a running job only when that process has ended; a job that names no process (claimed before this change) still counts as ended. Whether a process is alive is asked without a signal: on Windows `os.kill(pid, 0)` would end the process, so the check opens the process and reads its exit code (`STILL_ACTIVE`). A test claims a job from the live test process, one from a process that has ended and one with an old worker name, and checks that only the last two are recovered. The labels were restarted; every pack the first run finished came back from the cache.

## D29 (Dec 17): session C's design, before its code

**What decides its shape:** the pass waits on the network (D18: about 0.12 GB a second whatever the connections, so 2.48 TB take about 5.7 hours), the CPU has room for both tiers in that time (200M tier about 65 vCPU-hours, the 10M part about 35, against 28 vCPUs), and the card cannot share at full load (D18: the text reader kept 45.8% of its speed and the tagger 55.2% when both ran flat out). The rule since Dec 17 is scale first: all 206.9M documents, the longer session C (about 7.1 hours; with A, A2 and B about 10.8 of the 12.0).

**The steps, each one resumable on the VM (`vm/production.py`, driven by `scripts/session_a.py --session C`):**
1. **setup** as in session B (both environments, the models).
2. **kind classifier, again:** fastText on the training documents' kinds plus the hard documents' kinds from Reader A, scored on the first development half against session B's model.
3. **top-ups on the card, before the pass:** the picked tagger trained further on the hard documents' core labels, and the text reader's adapter on them; each kept only when its development score does not fall.
4. **the release gate:** version 2 (loop 3's programs, calibration and thresholds fitted again on the development pass) replaces version 1 only when it wins on the development set, keeps accepted values at least 90% right on the half that did not set the thresholds, and keeps 80% of version 1's speed. Otherwise version 1 runs, and the notebook says so.
5. **the single pass:** every row group of all 579 files, read once by ranged reads (one counted request a file an hour), feeds the 200M tier (every row) and, for the 10M's 10,000 shards and 500 shards outside it, the full pipeline (tagger on the card). Each file's tier rows are one task and each shard's lake tables another, so a stopped pass resumes. The exam shards keep every document's votes.
6. **the card during the pass:** one queue. Tag batches go first; the text reader's server runs at a fixed share of memory and gets requests only while no tag batch waits (the plan's "reader batches fill the gaps"), on the hard documents whose expected gain per GPU second clears the cut the trial measured, within its fixed 0.6 hour.
7. **after the pass:** the next 0.6 hour of readers by the rule (the best remaining hard documents of the whole 10M), then the page reader on pages of damaged scans (original PDFs fetched one at a time with a one-second pause), with loop 3's damaged-scan priorities first.
8. **exams:** both tiers' outputs for every exam document come from the pass; the text reader then reads every gold and spare-pool document.
9. **home:** results and the lakes copied every 5 minutes during the pass, a last copy, then the VM deleted. Space at home: the 10M lake (5 to 12 GB, measured per million in session B) and the tier's rows (about 5 GB) against about 80 GB free.

Session B measures what this design still assumes: the real programs' speed on the CPU (cpu200 --real, profile_split), the lake's size per million documents, the reader's gain per GPU second (route.json), and whether the tagger's own top-up helps (the tagger's pick).

## D30 (Dec 17): the kind labels, and what the coverage gate kept

**The labels:** Reader A (3.8-27B) on all 160 documents of each of the 18 kind pools, Reader B (3.8-Flash-Next) on the 30 sealed of each, against schemas v3 (132 fields): 92.6 of the 150 'kind_labels' credits, no request failed. Of that, 1.2 credits were the requests sent twice before D28's fix.

**The gate (`kind_schemas.py coverage`, no requests), schemas v4: 90 fields in 18 kinds.**
- 39 fields stated in fewer than 16 of their kind's 160 documents were dropped. Most were the audit's one-document additions (adjusted EBITDA, subscribers, share prices) and narrow items (a quorum line, a refund deadline).
- 3 fields that only repeated a core field were dropped: an event program's organizer (the same value as the issuer in 76 of the 83 documents where both are found), a legal filing's filing date (the document's date in 106 of 110) and a news article's event date (30 of 32).

**How far the two readers agree on the kind fields** (the sealed 30 of each kind, every field where both gave found or not stated, the sealed rules for its type): 1,749 of 2,076, 0.842. That is lower than on the core fields (27B was right on 0.907 of core values on the check set), from 0.981 on financial reports to 0.713 on promotional flyers. The pooled kind-field calibration fits its threshold on these sealed documents, so the lower agreement becomes a higher threshold, never a promise the labels cannot back.

## D31 (Dec 17): loop 2 kept nothing on its first run; four causes, three of them ours

**What happened:** the first run of loop 2 ended three kinds with no program at all (correspondence, educational worksheet, legal filing) after 7 Engineer requests (1.4 credits), and we stopped it. Replaying the Engineer's cached replies (cache only, no request) showed why:
1. **The Tester cut its own results.** The sandbox keeps at most 20,000 characters of a run's output, a guard for untrusted code. The Tester's runner prints every document's results, about 120,000 characters for 100 documents, so the JSON was cut and every program that ran read as "does not run". No program could ever have been kept. The runner now has its own limit (`programs.RESULT_CAP`), and a cut is reported as such; a test runs 100 documents.
2. **Several capture groups were refused.** The Engineer marks a date as month, day and year, or a caption as two names, in separate groups, and the rule allowed one. The value is now the text from the first group that took part in the match to the end of the last (`programs.value_span`), the Engineer is told so, and a test checks a three-group date, a caption and a pattern with no group.
3. **The memorization check refused schema words.** An enum value ('certificate_of_service') and a US state ('Massachusetts', from a place pattern that lists the states) count as "a training label inside the program". Enum values and the states the sealed rules already know no longer count; document-specific answers (an issuer's full name, a title) still do.
4. **Patterns RE2 cannot compile** (a lookahead, an unbalanced group) refused a whole program. Such a pattern is now dropped with a note, and the program is judged on the rest; a program left with no field mapped is still refused.

The three kinds' jobs were reset with the reason on record (`Conductor.reset` keeps the old result in the events), and loop 2 was started again. The Engineer's prompt changed, so its first 7 requests are not reused.

**Found while designing session C:** session B's reader step voted the routed hard documents again without the tagger's spans, while the release it used was fitted on development votes that held them. `vm/readers.revote` now runs the trial's own models first, so the sources match; a test checks the wiring.


## D32 (Dec 17): loop 2's second run lost a third of its programs to rules the Engineer was never told

**What the run showed:** four kinds finished before we stopped it (12.9 'programs' credits by then, counting the first run): correspondence and educational worksheet with 2 programs, legal filing and legislation with 1, and legislation's one right on no field of the repair documents. Reading every round's log found five causes, all in our loop, not in the model:
1. **Rules the contract never stated.** The chooser check refused helper functions ("nested function ... is not allowed", "must define exactly one function") and `import re`, but the contract said only "one function" and "no imports". One of three first programs was refused this way in every kind. Helper functions are now allowed (with no imports and the short builtins they can do nothing `choose` cannot); the contract lists every rule the check enforces; the toolbox gains `search(pattern, text)` and `sub(pattern, repl, text)`, both on RE2, so a chooser has the regex reach it reached for, in linear time. A constant pattern given to either must compile under RE2.
2. **No feedback.** A rewrite refused in one round was never explained in the next, so the Engineer sent the same pattern RE2 cannot compile in rounds 3 and 4 (correspondence), and the same broken field map twice (legislation). Every request after the first now lists last round's refusals and any chooser that raised (a chooser error costs its field only, so it is easy to miss).
3. **Programs never replaced.** A program refused at round 0 was gone for good. A kind holding fewer than three programs is now asked for new ones in the same repair request, written from the example documents; a new program is kept when it runs and is right on at least one value of the repair documents, which no agent sees.
4. **Fields nobody tried.** Easy fields such as reference numbers, cc lines and grade levels were tried by no program. The Engineer's prompt now asks the three programs between them to try every field a pattern can find, and each repair names the fields no program tries.
5. **A broken field map refused a whole program, and general words counted as memorized answers.** A field map naming patterns the program never defines now keeps its known names (as D31 does for patterns that do not compile). A label value is the kind's vocabulary, not one document's answer, when it is the label of three or more training documents or its words are in the text of three or more of them: on legal filing's 100 documents this frees 15 of 561 values ('Supreme Court', 'U.S. Department of Justice'), on correspondence 7 of 449.

A program right on no value of the repair documents is dropped at the end, since it would only cost time on the 10M. The four finished kinds were reset with the reason on record, and loop 2 restarted (`runs/logs/loop2_run3.log`); the worst case stays 57.6 credits, because refills ride in the repair request. Tests: helper functions and the RE2 helpers in a chooser, refusals reaching the next request, a missing program written and added, undefined names dropped from a field map, the vocabulary rule, the final drop.

## D33 (Dec 17): session C's code, the pass's data plane, and what changed from D29

**Written and tested here (no VM, no credits):** `refinery/passrun.py` (the pass's data plane, 5 tests on a fake host serving two parquet files), `vm/production.py` (session C's steps, 8 tests on its plain-code parts), `vm/train_tagger.py topup`, and `vm/readers.fit_with_reader` (session B's refit, moved out of `step_dev` so session C uses the same code; session B's tests still pass).

**The pass's data plane (`refinery/passrun.py`):** the coordinator holds what the host counts (one resolve per file an hour, through `data.HubReader` and its governor) and saves each file's footer to disk once. Each tier worker process reads its row group itself with one ranged GET on the signed link it is given, decodes it with the footer from disk, and runs the tier (`tier200.batch_rows`, flattened to the lake's tier schema). Only the full shards (the 10M's and the 500 outside, about 5% of the row groups) send their rows back, so the 5.2 TB of text never passes between processes. A file's tier table is written whole when its last row group comes back; an expired link is replaced without spending an attempt (at most 3 times); a row group that fails twice is recorded in `failures.jsonl` and its file still completes; a stopped run skips written files and shards. A worker's error loses its links (`scrub`), and a task never prints its link.

**What changed from D29, and why:**
1. **One process holds the reader's queue for both of its 0.6 hours.** The cut is set for the reader's whole 1.2 hours, so hard documents that clear it wait in memory (at most 20,000; past that the worse half is dropped). During the pass the reader takes a batch only while no shard waits for the tagger; when the tier is done it drains the queue with the card to itself. The best hard documents the pass saw are read without reading the 10M a second time (D29's step 7 would have re-read up to 10,000 shards, about 125 GB).
2. **The exam reads and the page reader's candidates come from the pass too.** Every gold and spare-pool document's job is kept as its exam shard passes, and read after the queue. The damaged scans with the highest expected gain (OCR'd, not cut off, first page under 1.5) are kept with their crawl location for `pages`.
3. **Both versions are refitted in session C.** Session B's kind classifier (512 MB) stays on its VM, so version 1 cannot be rebuilt exactly. The development documents are tagged once with session C's classifier and tagger, then each version's programs run, and each version gets its fit, its fit with the reader (from session B's development answers, no new reads) and its gains. The gate then compares programs on equal terms, and times each version's plain-code part on the same machine.
4. **The text reader gets no top-up.** `train_lora.py` cannot continue from an adapter; adding that, exporting again, training and reading the development set again would cost about 13 minutes of a session near the 12-hour stop. The tagger's top-up (one epoch at a tenth of the learning rates, kept only when its choices-half score holds and it stays fast enough) costs about two minutes. The reader keeps session B's adapter, merged again (`production.py reader`).
5. **The classifier comparison reads session B's report** (its accuracy on the same choices half), since its model is not sent up.

**The driver (`scripts/session_a.py --session C`), written and tested:** its plan (setup, kindclf, topup, reader, devpass, fit, gate, pass, pages), its inputs (`stage_c`: session B's artifacts and files, loop 3's two artifacts, session B's results, the picked tagger and the reader's adapter, and the 500 outside shards drawn by `pools.outside_full`), a start refused until every input is home and while fewer than 6.5 hours are left, its deadline from the hours left under the 12-hour stop, a completeness check (all 579 tier files and every full shard the pass reported), and an incremental copy home every round (`big_copy`: files written since the last round's start, by the VM's own clock, never a `*.tmp`). The trial's hard documents for the cut are written by session B's `route` step on the VM (`runs/reader/trial_hard.jsonl`), not on this PC. **The pass's rehearsal** (`vm/rehearse.py pass`, planned after the gate): the real tier workers on the first two files, once clean, once stopped hard after 150 row groups and resumed; it passes only when every tier table is identical, and its report gives the reading speed and the host's counted requests before the full pass starts.

## D34 (Dec 17): the registries keep only person authors, as the sealed rule says

- **Found by the endpoint checks** (facts log, "The four registries of exam 1"): GovInfo lists Congress as a corporate author (`<name type="corporate">`, role author), and ERIC adds "And Others" after its named authors. The parsers had kept both, so every such record would have carried an author no pipeline could match, and authors would have been scored wrong for reasons that are not ours.
- **The sealed text decides it:** "authors are the record's person authors" (notes/hypotheses.md, exam 1). `refinery/registries.py` was written after the seal to carry out that text, so it is changed and the seal is not:
  - GovInfo keeps names of type personal (or with no type) whose role is author;
  - a group (a collaboration or consortium) and ERIC's placeholders ("And Others", "et al.") are dropped from every registry;
  - MODS name parts typed family and given become "Family, Given", which the matching rules read surname first.
- **Tests:** the fakes now hold a corporate GovInfo author, typed name parts, an arXiv collaboration and ERIC's placeholder (`tests/test_registries.py`).

## Loop 2's programs, read before session B

- `notes/program_review.md` holds the reviewer's reading of every program, done before any program went to the VM. Nothing harmful. The faults are weak or overfit patterns and a few values normalized wrongly, all stopped by the guard or weighed by the vote. No program was changed.

## D35 (Dec 17): session B's first run stopped at the tagger's pick, and the tagger's gate is derived again

- **What ran** (spot A6000, from about 09:05 UTC): setup 61 s, kindclf 11 s, `gate_cpu200 --real` 90 s, `profile_split` 29 s, `tagger_prepare` 48 s, then the three encoders (Ettin-17M 81 s, Ettin-32M 108 s, MiniLM 153 s). `tagger_pick` exited 2: no encoder met 700,000 tokens a second.
- **What the encoders measured** (choices half, best of 4 epochs: field F1, kind accuracy, real tokens a second with tokenizing): Ettin-17M 0.199, 0.637, 0.50 million. Ettin-32M 0.318, 0.667, 0.33 million. MiniLM 0.290, 0.681, 0.28 million. Every encoder's field F1 was still rising at its fourth epoch.
- **The kind classifier** (fastText, on the development labels): accuracy 0.585, macro-F1 0.563, kappa 0.551. `prepare`: 8,000 training windows and 750 for the choices half.
- **The VM was deleted outside our code** soon after (a spot reclaim, most likely), so the weights were lost and only the small copies came home (`runs/session_b/runs/`). The GPU ledger got its delete at the provider's billed time: 0.2711 USD for Dec 17 from 06:00 UTC at 0.40672 USD an hour, 0.667 hours. Running hours are 1.553 of 12.
- **Why session A's gate passed and this one failed:** session A timed bf16 weights on tokens made beforehand (Ettin-17M 1.32 million a second). Session B timed the trial's real path: tokenizing each batch, turning Python lists into tensors, two copies off the card per window. The trial runs that path, so session B's number is the one that counts.
- **The fix, in `vm/train_tagger.py`:**
  1. `infer` tokenizes the next batch in a second thread while the card runs this one, takes the tokens as arrays and copies each batch's answers off the card once. The batches and the model calls are the same, so the answers are the same (D37 checks it). The first version stays as `infer_reference`.
  2. The gate comes from D29's pass instead of the plan's 2.0 hours: 10.5 million windows (the 10M and the 500 outside shards) of 458 real tokens, in the 5.1 card hours the pass leaves after the reader's 0.6, with a margin of 1.5: 390,000 tokens a second.
  3. Eight epochs instead of four, the epoch kept still the choices half's best.
  4. The speed is timed on calls of 1,024 windows (a shard's worth, as the trial calls it), after a warm-up, the windows reused in turn.
- **Tests:** the gate's value from its parts, and the pick under the new gate.

## D36 (Dec 17): the 200M tier with the real programs is 7 times slower than with the stand-in

- **Measured** (`gate_cpu200 --real`, 112 trial shards, 28 processes): 901.7 worker CPU seconds for 112,000 documents, so 8.05 ms per document per vCPU (10.44 by wall clock), against the gate's 1.2. The stand-in program at the full pattern budget measured 1.14 in session A2. Each of the 18 kinds has a program.
- **What it means for session C:** the pass gives the tier about 19 workers for about 5.7 hours, about 108 vCPU hours. At 8.05 ms the 206.9M need about 463, so the tier must come down to about 1.9 ms per document per vCPU to read every file in the pass.
- **Two changes with the same output:**
  1. `core_only`: the tier stores the core fields only, so each kind's program is cut to its core fields and the patterns they use, with the same chooser. Each core field gets the value the whole program gives it.
  2. The tail is read only when the head left a field empty, because the head's value wins anyway.
- **Tests:** the cut program gives the same values, and the tail is not read once the head is complete.
- **Still to find:** where the rest of the time goes (D37's profile). If the tier cannot get under about 1.9, the plan's fallback applies in order: fewer patterns, then an even share of every file of at least 100M documents. The goal stays all 206.9M.

## D37 (Dec 17): session B again, with a profile of the tier and a guard on the tagger's new path

- **The tier's profile** (`vm/profile_cpu.py tier --shards 8`, right after `gate_cpu200`): one process, the real classifier and programs, 8 trial shards. The parts are timed apart (texts into Python, Arrow's counts, preparing the heads, classifying, the programs), the programs kind by kind (milliseconds per document, hits, how often the tail is read), then `tier200.batch_rows` itself as it is and under cProfile, with the functions and the files by their own time (a chooser is a file of its own).
- **No profile can stop the chain.** The chain stops at the first failed step, so a profile that fails writes its error to its JSON and exits cleanly.
- **The tagger's new infer is checked before it is used.** After training, `train` runs both versions on the choices half. If they differ, or the new one fails, the report records it, and the speed measure, the trial and session C's top-up use `infer_reference`. The epoch scores during training use `infer_reference`, so training never depends on the new code.
- **Session B starts again from its first step** on a new VM (its chain state lived on the deleted one): the kind classifier and the three encoders are trained again, and `profile_split` runs again (30 seconds).

## D38 (Dec 17): the programs match each region's bytes once, and the helpers fail fast, with the same output

- **Found reading the RE2 wrapper** (google-re2 1.1.20261208, the version both machines pin): for a `str`, every `search` and `finditer` encodes the whole text to UTF-8 again, and every match is decoded back to characters in Python. A program ran up to 16 patterns per region, so the same 3,500 characters were encoded up to 16 times, and each of up to 50 hits a pattern paid for its decoding.
- **The change (`refinery/programs.py`):** `Compiled.run` encodes the region once and gives the bytes to the prefilter and to every pattern. In an ASCII region a byte is a character, so the wrapper's bytes path is used as it is. In any other region the loop steps past an empty match by one character itself, as the str path does, and turns byte offsets into character offsets from one table per region. A match that does not start and end on a character (only a byte pattern such as `\C` can do that) sends its pattern back to the str path. The code that ran before stays as `Compiled.run_reference`.
- **The helpers (`refinery/toolbox.py`):** `parse_date` returns at once when its text holds no digit (every date form needs one), and `squash` and `to_number` use patterns compiled once.
- **Checked equal, value for value:** `tests/test_programs_bytes.py` (ASCII and non-ASCII text, 2, 3 and 4 byte characters, patterns that match the empty string, groups that do not take part, the candidate cap, regions inside a text, and all 67 programs, whole and cut to the core fields, on the 20 saved documents); 8,241 runs of the 67 programs on 50 building documents drawn at random (38 with non-ASCII text), no difference; the three helpers old and new on 8,017 strings (cut from 200 building documents, plus edge cases such as full-width and Arabic-Indic digits), no difference.
- **Measured on the VM, not here:** `profile_cpu.py tier` times the programs both ways on the same documents, and `gate_cpu200 --real` gives the tier's speed with D36 and D38 together.

## Session B's second run (Dec 17)

- **The first start** (10:40 UTC) stopped on a DNS failure on this PC while it polled for stock; nothing had been rented. The stock wait now rides out network errors and never rents a second VM when a create's answer is lost, and the wait for a new VM looks again after one (`tests/test_gpu_network.py`).
- **The second start** found no spot A6000 for about 15 minutes and took an on-demand one (0.50 USD an hour against 0.41 spot) at about 11:03 UTC. The plan's rule was 6 hours of waiting for spot. The difference is about 0.25 USD over the session, and an on-demand card cannot be reclaimed mid-run as the first run's VM was.

## D39 (Dec 17): the tier's prefilter becomes RE2's literal filter, and one pattern too dear for the tier is left out

- **Session B's measures, with D36 and D38** (the second run): `gate_cpu200 --real` 3.96 ms per document per vCPU (8.05 before, a copy of this result is kept as `gate_cpu200_real_set8.json`). `profile_cpu.py tier` (one process, 8,000 trial documents): the tier 2.36 ms per document, of which the programs 1.82; under cProfile, 63% of the time was the RE2 Set's match (0.93 ms a call): D18's prefilter cost more than the searches it saved.
- **Benchmarks on session B's VM** while its GPU trained (one process, 2,618 staged building documents with a program; `vm/bench_prefilter.py`, `bench_patterns.py`, `bench_tier.py`, results in `runs/session_b/runs/gates/`). Every variant gave the same values (hash `f7e4e4c111bdef68`):

| Programs per document | ms |
|---|---|
| the RE2 Set, RE2's default 8 MB per pattern (as run) | 2.06 |
| no prefilter, 256 MB | 1.21 |
| RE2's literal filter (FilteredRE2), 8 MB | **0.91** |
| the literal filter, 64 MB | 1.26 |
| the literal filter, 256 MB | 1.12 |

  A larger RE2 budget only helps when the same documents are read twice; in a real pass each document makes new automaton states, so it buys nothing.
- **The literal filter is exact.** It skips a pattern only when the words the pattern requires are all missing, and a pattern that requires no word is always searched. On this PC, over 8,241 regions of 50 building documents and all 67 programs, it never left out a pattern that matches (it skipped 60% of the searches). Tests compare every real program with and without it on the saved documents.
- **One pattern is left out of the tier.** With the filter, policy documents still cost 6.8 ms each: `address_block` (a case-insensitive name of 2 to 30 characters before a five-digit code) requires no word, so it always runs, and RE2's automaton makes new states on almost every character. The plan's first fallback for a slow tier is fewer patterns, so a rule now decides it: a pattern dearer than 2 ms per document of its kind (`tier200.TIER_PATTERN_MS`, about three times the tier's whole budget per document) is left out of the tier's program; the field keeps its other patterns and the 10M keeps every pattern. Session C measures the costs on its own VM, with the chosen version's programs and its own classifier (`production.py tiercost`, after the gate), and the pass and its rehearsal read the list. `gate_cpu200 --real` applies the same rule, measured on its first 8 shards.
- **What is lost:** for policy documents, the place candidates of that one pattern (the program's place F1 on its repair documents was 0.108). Nothing else changes.
- **The tagger (D35) on the VM:** the faster infer gave the same tags, offsets and chances on all three encoders (largest difference 0.0). Ettin-32M was picked: field F1 0.435 on the choices half after 8 epochs (0.318 at 4 before), 446,451 real tokens a second against the 390,000 gate. Ettin-17M 0.340 and 633,055; MiniLM 0.412 and 336,712 (too slow).

## D40 (Dec 17): the lake's counters widened, and a writer that fails stops the trial

- **Found in session B's trial** (second run): the lake writer thread died on `ArrowInvalid: Value 32768 too large to fit in C integer type`. A document had more than 32,767 table cells, and `cells.col`, `cells.table`, `tables.table`, `tables.n_cols`, `sections.section`, `fields.page` and the vote counters were 16-bit. The writer's death left the shard loop waiting on a full queue until the step's time limit.
- **The change (`refinery/lake.py`):** those columns are 32-bit (`n_agree` and `n_values` stay 16-bit, since a vote has at most a few hundred candidates); `tests/test_lake.py` stores counts past 32,767. The writer catches its own failure, and the loop's `put` raises it at its next shard, so a dead writer stops the run within seconds (`vm/trial.py run_shards`).
- **The 40 shards written in the old format** were moved aside on the VM (`runs/lake/v1_int16_partial`, never read again) and the trial resumed from the start of its list.

## D41 (Dec 17): the trial's main process does no per-document work, and the readers run beside the trial

- **Found in session B:** the trial ran at about 11 shards a minute with the VM's CPUs about 96% idle and the card at 0% most of the time. The trial's main process sat at about 106% CPU: one interpreter lock shared by the window picking (1.7 seconds a shard, rehearsal), the tag decoding, sending each document to the pool, unpickling every lake row the pool sent back, and building Arrow tables from those rows in the writer. The rehearsal's own timing showed it: 5.8 seconds of the pool's wall time per shard while the pool's processes waited. Session C sends 10.5 million documents through the same code, about 14.6 hours at that pace.
- **The change, same answers:**
  - the windows are picked in a small process pool (`lines.pick_args`, 6 processes);
  - the tagger hands back its tags as numpy rows (`train_tagger.infer(raw=True)`), and each worker turns them into exactly the lists `infer` gave before and decodes them (`trial.spans_of`);
  - each worker task runs 16 documents and hands back one Arrow table per lake table (`trial._chunk`); `run_docs` concatenates them, and `lake.write_table` takes an Arrow table whose schema must be the lake's own;
  - a failed document is tried once more in its worker (it was tried again in the main process, where the release was not loaded);
  - callers that read a job's spans afterwards get them filled in by `run_docs` (session C's reader queue), and callers that read them before (`readers.revote`) keep the old path (`raw` off).
- **Checked here** (`tests/test_trial.py`): raw jobs decoded in the workers give the same rows, votes and spans as the old path; Arrow tables write the same lake shard as rows (dictionaries from many chunks included); a table with another schema is refused; no job gives empty tables; the window pool picks the same windows. `production.hard_of` reads Arrow tables (its chances come back as the lake's 32-bit floats, so a chance lying exactly on a routing bin's edge could land in the next bin; nothing else changes).
- **The readers beside the trial:** the trial uses the card a sixth of the time, so the reader steps that do not need it (the 4B baseline, the reader's data, its tuning, its development read) run beside it in `vm/side_readers.sh`, started over SSH at 12:13 UTC. The chain's plan waits for them (`vm/side_wait.py`) before the routing step, which starts a reader server of its own; two servers never share the card. Their outputs are the chain steps' own. `B_SIDE` in `scripts/session_a.py` turns this off for a fresh VM.
- **Session B's trial was stopped at 317 shards** (12:28 UTC) and resumed with this code at 12:30; finished shards are skipped. Right after, it ran at about 16 shards a minute with the reader's tuning sharing the card (the card at 99%).

## D42 (Dec 17): release v1 accepts no core value

- **Release v1** (fitted in session B on the development pass): every core field's threshold test started at 121 values and failed its first test. The bar was 0.9607 (the promise of 0.90 over the readers' own label precision, whose lower bound is 0.9368: 255 of 265 reviewed agreeing labels right). Trusted absence failed too, for every field. So v1 leaves every core field unresolved and its straight-through rate is zero; every trial document counts as hard.
- **Why, from the development votes** (the second half): the vote's best value agrees with the labels on 0.482 of titles (0.883 among the 60 most confident, 0.81 among the 121), 0.555 of dates (0.85 among the 60), 0.337 of issuers, 0.226 of places, 0.204 of identifiers and 0.170 of author lists. The tagger's values agree on 0.38 to 0.57 by field, the programs' on 0.03 to 0.48. No cut of the chances reaches 0.96 on any field.
- **What can change it:** the text reader's values (session B fits `release_v1_reader` with them), version 2's repaired programs (loop 3), and session C's tagger top-up on the new labels. Session C's gate keeps whichever version passes; a field that still accepts nothing sends its documents to the readers by expected gain, which is the plan's design for this case.

## D43 (Dec 17): session C's programs read a capped head and tail, its pools follow measured work, and its pass keeps a deadline

- **Measured on session B's VM** (`vm/gates.py`, 28 processes on 28 trial shards, while the exam pass and CUAD ran beside; `vm/side_gates.sh`):
  - **the 200M tier** (D36, D38 and D39 with `address_block` of policy documents left out): **1.27 ms per document per vCPU** (8.05 this morning, 3.96 with the RE2 Set);
  - **the 10M's plain-code part** with release v1: **34.9 ms** reading the whole text (as the trial ran), **21.0** with a 20,000-character head and a 3,500 tail, **15.5** with a 10,000 head and a 3,500 tail.
  - Single process (`profile_cpu.py pipeline`, 1,000 random building documents): 33 ms per document, median 2.5; the longest quarter (17,257 to 725,428 characters) 120 ms, programs 95 of it; the slowest tenth of the documents takes 83% of the time; RE2's own matching 63% of the time.
- **What the cap costs** (session B's development votes, 1,500 documents): beyond a 10,000-character head (and outside the last 3,500), 21 of the 1,270 program values that match their label (1.7%; 13 with a 20,000 head), and 56 of 4,670 found label quotes (1.2%). The readers labelled from the first 6,000 tokens and the last page, so values deeper in a long document were never labelled and cannot be counted here.
- **The change:** `pipeline.PROGRAM_CHARS = (10_000, 3_500)` in session C's worker processes (`production.PROGRAM_CAP`, through `trial._init`): a text longer than both reads its head, then its tail only for the fields the head left empty (the tier's rule, D36). A shorter text (70% of the development documents are under 15,000 characters) is read whole as before. Session C's development pass uses the same cap, so its records, calibration and thresholds are fitted on what the pass will do. The plan named this fallback for the 10M's CPU gate ("programs on the opening and end only").
- **The pass's pools follow the work** (`production.worker_split`): the tiercost step also times the capped plain-code part and the window picking (one process, 800 building documents), and the pass shares the vCPUs left after 3 (its own process and the reader's server) in proportion to each part's work: about 206.9M documents times the tier's cost, 10.5M times the plain-code part's, and 10.5M times the windows'. Session B's numbers give about 12 tier, 12 plain-code and 1 window processes; the CPU work comes to about 123 vCPU-hours, under the about 5 hours the network takes to read 2.48 TB at 0.13 GB a second (D18: the machine's 1 Gbit network).
- **The deadline:** the driver writes session C's deadline (its VM's create time plus its hours) into the pass and page commands. The files with an exam shard or an outside shard are read first, the others in a seeded random order; 45 minutes before the deadline the pass opens no new file and lets the open ones finish. A pass cut this way holds every exam file and an even share of the rest. The text reader reads the gold and spare-pool documents during the pass, ahead of the hard documents and outside their budget; its turns after the pass end 25 minutes before the deadline, and the page reader fetches nothing in the last 10. Before, the exam reads waited for the end of a pass that the deadline could cut.
- **Session C's hours stay fixed:** `c_hours` left a live session C VM's own hours in the running total, so a driver started again mid-session (a watch or a resume) would have found a deadline about half as far; it now counts the hours used before C's VM.
- **Also for session C:** the full stage is busy only while it holds the card, so the reader can take turns while the pool works; reader turns are 16 documents (64 before) so a waiting shard's tagging waits less; a killed rehearsal's leftover worker processes are ended with it (`rehearse.run_killed`).
- **Expected coverage:** about 7.0 hours for session C; setup and the steps before the pass about 1.3, the pass about 4.9 before its stop, so about 90 to 95% of the files, every exam file included. The tier covers what the pass reads; the report gives the exact count.
- **Follow-up (13:30 UTC):** the reader's routing in session B read no document. The routing gains count a field gained only when it ends accepted and right (`route.gains`), so with nothing accepted every gain is zero; `reader_route` selected nothing and `reader_pages` had no candidate. This is the sealed H7's own definition ("a field fixed: not right without the reader, right and accepted with it"), so the routing keeps it. Why the bar is so hard to reach: with the 99.2% level each field's test needs, 121 of 121 agreeing values give a lower bound of about 0.961, just at the bar of 0.9607, so a single disagreement among the most confident values fails it. Most disagreements in the top block are free-text boundaries under the sealed rules (a subtitle kept or left out of a title). Nothing is changed for session C: the bar and the rules stay as planned, and version 2 and the tagger's top-up are the levers. If session C's fit accepts nothing, H3 and H7 are reported as not met with the reason, the exams score every stored value, and the risk-coverage curve shows how precision falls with coverage.

## D44 (Dec 17): the calibration also reads which sources won and the tagger's own chance

- **Change:** four more features in each field's calibration (`threshold.FEATURES`): whether the winning group holds the tagger, a program, or both, and the tagger's chance for the winning value (0 when the tagger is not in that group). `calibrate` and `pipeline` pass the field's candidates. A model fitted on the five older features reads only those, so release v1 still loads and scores the same.
- **Why:** on session B's development votes (the choices half only, 2-fold cross-validation, no second-half value read), agreement among each field's 60 most confident values rose for authors from 0.417 to 0.617, issuer 0.683 to 0.767, identifier 0.333 to 0.467, place 0.567 to 0.667 and date 0.95 to 0.967; title stayed at 0.90. Without the tagger's chance the gains were smaller.
- **Limit:** it sorts the evidence better and adds none. No field reaches the bar (0.9607) on version 1's votes even with it, so D42 still holds for v1. Session C refits both versions with these features.
- **Tests:** the features on a hand-made vote (the tagger's chance for the winning value only), and a five-feature model reading a nine-feature row.

## D45 (Dec 17): the readers' routing falls back to the best value when no value can be accepted

- **Found:** session B's route step read no document. Release v1 accepts nothing (D42), so no development value ended accepted and right with the reader or without it, every gain in the table was 0, and `route.select` leaves out documents with no gain. Session C would have spent none of the readers' two 0.6-hour budgets.
- **Change:** a field that ends accepted and right in no development value, with the reader or without, is measured by how much more often the vote's best value is right with the reader's candidates than without them. A field that can be accepted keeps the plan's measure (accepted and right). Each field's table says which (`measure`). `calibrate.outcomes` now gives both (`right` and `best`), and `vm/readers.fit_with_reader` passes both, so session C's refit for either version uses it.
- **Why this measure:** the plan's step 9 ranks hard documents by right fields gained, and the exams score every stored value, with the risk-coverage curve ranking unresolved values by their chance (D43's follow-up). A right best value is worth a reader's time even when no threshold accepts it. Lowest-first, H7's comparison, is unchanged.
- **H7 is unchanged:** its sealed definition (a field fixed: not right without the reader, right and accepted with it) is graded as written in Stage 3. If version 2 accepts nothing either, H7 cannot be met, and the notebook says why.
- **Tests:** route (the fallback, accepted values first where they exist, no read without a gain of either kind) and calibrate (`best` whatever the status, both measures in the routing rows).
- **Checked on session B's development data** (1,500 documents, the reader's answers home, a few seconds of CPU here, `tools/check_routing_gains.py`): with D44's features the refit still accepts nothing, so every field takes the best-value measure. The reader's candidates make the vote's value right (agreeing with the labels) on the choices half for title 353 to 458 of 750, authors 82 to 194, date 248 to 354, issuer 179 to 350, identifier 49 to 99 and place 79 to 201. The gains are largest for fields not found or with low chances (title 0.28 at chances under 0.25, issuer 0.26, authors 0.37 at 0.25 to 0.5) and slightly negative at chances of 0.9 and above, which `route.field_gain` floors at zero.

## D46 (Dec 17): session C's release gate compares best values when neither version accepts a core value

- **Found while checking D45's path:** `gate_decision` counted a win only as more core values accepted and right, and a version as precise only when it had accepted values on the choices half. With nothing accepted (D42), version 2 could never win, so loop 3's repaired programs would never ship, however much better their values were.
- **Change:** when neither version ends a core value accepted and right on the development documents, the gate compares the core values whose best value is right (`best_right`, from D45's `best`), and a version that accepts nothing keeps the precision promise by accepting nothing. Once either version accepts values, the plan's measure decides again. The speed condition (80% of version 1's) is unchanged, and so is the rule that accepted values which cannot be checked on the choices half fail it. `gate.json` records which measure decided.
- **Why it is fair:** the development documents are apart from the hard documents that loop 3 repaired on, so the comparison is held out for version 2, as the plan's gate is.
- **Tests:** the gate on both measures, a tie, a slow version 2, and values accepted outside the choices half.

## D47 (Dec 17): session C keeps every exam document's text and brings it home

- **Found before session C:** nothing in session C wrote the exam documents' texts. The plan says they come home in session C with their outputs, and Stage 3 needs them for the gold labels, the judge, the question test and H6's title-in-text rule. The 1,700 new documents of exam 7 sit in the 100 outside shards, which go to the tier only, so their rows never reached the coordinator at all.
- **Change:** `vm/production.py exam_keep` lists every exam document by shard: the 3,400 judged (the 400 gold first), the 500 question documents, the 3,000 spare pool, the 1,700 new documents and the registry documents (10,543 in all, from session A's lists). The pass writes it to `runs/pass/exam_keep.json` and gives it to every tier worker. A worker that reads a row group holding listed documents returns their whole rows, whatever the task (tier or full), and the coordinator writes them to `runs/pass/exam_texts/<shard>.parquet` (written again, the same, if a stopped run reads the shard again). The exam files are read first (D43), so these come early. The driver copies `exam_texts` and `exam_keep.json` home with the other large outputs, and session C is complete only when every listed document's text is home.
- **The kept rows' other columns:** a kept row also carries the columns the pass never decodes (`passrun.KEEP_EXTRA`: the address, the id, the crawl, the token count, the language and the duplicate counts), decoded from the same bytes for kept documents only, because exam 1 needs the address and the weak-spot slices the rest.
- **Tests:** the pass keeps listed rows from a tier-only shard and from an exam shard, with the full shards still going to the card; `exam_keep` takes every exam list and no building list; the driver's completeness check counts the texts against the list.

## D48 (Dec 17): 30 credits moved from kind_labels to release

- Loop 3's labels on the 5,000 hard documents cost more than the plan's share (their packs hold about 19 documents, not 25), and its repairs need up to 25.2 more (18 kinds, 2 rounds, one 3.7-Max and one 27B request each). The kind labels are done at 92.6 of 150, so 30 of their slack moves to 'release' (120 to 150). The sub-caps still add to 980 and the cap stays 1,000. The running labels process keeps the caps it started with.

## D49 (Dec 17): stored author lists are decoded before they are compared

- **Found before loop 3's tickets:** the lake keeps authors as a JSON list in text (`lake.field_row`), and loop 3 compared that text with the labels directly. The sealed rules read a string of names by splitting on ';', 'and' and '&', so `["John Smith", "Jane Doe"]` became one name and a right author list counted as wrong.
- **Change:** `lake.decode_value(field, value)` turns a stored author list back into its list; `loop3.compare` uses it, and Stage 3's scoring will read every stored value through it. `refinery/matching.py` is sealed and unchanged. Only values read back from the lake were affected: the readers, the votes and the calibration work on lists throughout.
- **Tests:** two names stored as text match the label's two names; one name does not; a title starting with a bracket and a broken list come back as stored.

## D50 (Dec 17): loop 3's tickets, read

- **The step's bug:** the nine groups for the kind itself ('kind', wrong) failed: the Failure Analyst's prompt read Reader A's kind, a name, as if it were a field's label. `loop3.analyse` now shows the classifier's kind and Reader A's kind; the nine jobs were reset and run again (1.8 credits). Tickets v2: all 56 groups of 17,351 failures on the 5,000 hard documents: threshold 30, program gap 11, new layout 10, new sub-kind 4, wrong label 1.
- **What the reviewer read in them:** the tickets cite their documents and name real causes: titles split over lines or under a letterhead, authors in bylines and title pages, places in address blocks and affiliations, issuers in footers and copyright lines, dates in citation blocks. The repairs act on the 21 program-gap and new-layout tickets of the 7 kinds with programs; 'other' has none to repair (the tagger carries its core fields).
- **The kind itself fails most:** 'other' 378, newsletter 243, policy document 135, technical manual 130, correspondence 107 and press release 88 documents labelled as another kind by Reader A. Session C's `kindclf` step retrains the classifier with these 5,000 labels, the plan's answer to them.
- **The four new sub-kinds are not kinds:** each is a group the classifier put in the wrong kind ("non-newsletter organizational documents", "non-correspondence miscellany"), so none is adopted. They are recorded in `programs_v2` and change nothing downstream, as the plan allows only a split of an existing kind.

## D51 (Dec 17): the Tester runs loop 3's repair sets in batches of 160

- **Found:** loop 3's repairs kept nothing (`programs_v2` v1, "repaired []"). Every log line said a program "does not run (TooBigForThisPC: the Tester runs at most 160 documents at a time)": the repair sets add a kind's hard documents to its pool (research article alone has 727 hard documents), so version 1's programs and every repair went unmeasured, and no repair could show a gain. Loop 2 never met this because its sets held 130 documents.
- **Change:** `loop2.run_program` runs the Tester in batches of at most 160 documents and joins the results in order, so the rule of at most 160 documents at a time on this PC still holds. The seven repair jobs were reset and run again; their first requests come from the cache.
- **Refusals that were right:** the logs also show the Engineer's legitimate refusals (patterns that do not compile under RE2, an import or a while loop in a chooser, programs over the compiled-size budget, and pasted organization names caught as memorized labels). Those stay refused.

## D52 (Dec 17): loop 3's result, and the repaired flag

- **The flag:** `scripts/loop3.py` counted a kind repaired when any program's version was above 1, which loop 2's versions already were, so all seven read as repaired. `repaired()` now compares the programs with version 1's. `programs_v2` v3 holds the right flags: meeting minutes, news article, promotional flyer, research article and technical manual repaired; newsletter and policy document kept as version 1.
- **Loop 3 in all:** 80.8 of 150 'release' credits (labels 69.6, tickets 8.4, repairs 2.8); the report is `runs/loop3/report.md`, the review of every changed program is in `notes/program_review.md`.

## D53 (Dec 17): the reader's export check runs without session B's held-out data

- **Found in session C:** the `reader` step stopped (exit 1) at `vm/export.py base`: its log-probability check reads two held-out training prompts from `runs/reader/data/held_out.npz`, which session B wrote on its own VM and never sent home or up. The VM waited about 10 minutes while this was fixed.
- **Change:** when the held-out file is absent, the two longest of the first 200 building documents, cut to 1,024 tokens by the model's own tokenizer, stand in; the same two every call, so the base export and the merge are each checked against one fixed set. The check's tolerances are unchanged. The code was sent up with `resume`; the finished steps (setup, kindclf, topup) were skipped.

## D54 (Dec 17): the pools' warm-up maps a helper, not os.getpid

- **Found in session C:** `devpass` stopped at once (TypeError: `os.getpid` takes no argument): each pool was warmed up by mapping `os.getpid` over a range, which passes it the item. The same line warmed the pass's three pools, so the pass would have stopped the same way. Tests never ran these lines: they need the VM's pools.
- **Change:** `vm/production.py _pid(_)` returns the process id and is mapped instead, in all four places; a test maps it over a pool and checks that no `map(os.getpid` is left. Sent up with `resume` (devpass onward).

## D55 (Dec 17): the pass waited on the 10M stage's window picking; the next shard is now prepared during the tagging, and the pools follow the pass's own costs

- **Found in session C, 10 to 15 minutes into the pass (15:38 to 15:43 UTC):** the pass read about 0.072 GB a second (about 6,400 documents a second), so the 206.9M would take about 9 hours against about 5.8 hours left. It was neither the network nor the tier:
  - the coordinator's main thread sat in `FullStage.submit`, waiting for room in the full stage's backlog (4 shards), so the tier workers had no new row groups: over 90 seconds they used 7.6 of their 14 vCPUs, the plain-code pool 5.0 of 9, the window pool 0.8 of 2, the coordinator 1.3, so about half the VM's 28 cores were idle;
  - the full stage ran about 18 shards a minute (0.29 a second), and the pass's reading followed it through the backlog (row groups 4.5 to 7.4 a second, the full shards about 4 to 5% of them);
  - a profile of the full stage's thread (py-spy, 20 seconds): 48% waiting for the window picking (`Models.jobs`, 2 window workers), 35% tagging on the card, 9% the kind classifier, 5% the lake and the reader's queue, never waiting for the plain-code pool. The card was busy about a third of the time.
- **Costs the pass measured with its pools at work** (CPU per document): the tier 1.03 ms, plus 0.27 s of fetch a row group; the plain-code part 17.4 ms; the window picking 2.7 ms. The tiercost step's one-process costs (0.62, 8.45, 1.85) had sized the pools 14, 9 and 2. The VM has 28 cores, one thread each (`lscpu`), unlike session A2's.
- **Changes (same output, tested):**
  - `trial.Models.prep` makes a shard's kinds and windows; `Models.jobs` takes its result (`prepped`) and makes the same calls in the same order. The full stage gets a second thread that prepares the next shard while the card tags the current one (`PREP_AHEAD` 2), so the window picking leaves the card's path.
  - The pool sizes come from the pass's own costs (`PASS_COSTS`), with the tier's workers raised by a quarter for their wait on the network (`TIER_IO`) and at least 4 window workers: 15 tier, 11 plain-code, 4 window. The full stage keeps 4 shards in the plain-code pool (was 3). A shard's bookkeeping runs as soon as its pool part is done.
  - A put that gives up once the stage has failed, so neither the pass nor `close` can wait on a dead thread.
- **The restart:** finished tier files, finished full shards (the lake's markers), the kept exam rows and the votes stay; the open files' partial tier work is read again. Things held only in memory are lost for the shards already done: their hard documents in the reader's queue and their page candidates (a few percent of the 10M, and both keep the best by gain from the rest), and their gold and spare-pool reader jobs, which the pass now makes again after it ends from the kept rows (`FullStage.add_exam_jobs`, counted as `exam_jobs_rebuilt`). Each earlier run's last progress is kept as `progress_run<n>.json` and listed in the pass report.
- **What it should give:** the full stage's thread then spends about 1.5 seconds a shard (tagging and bookkeeping; the kinds and windows are made beside it), so about 0.5 to 0.6 shards a second, and the reading about 10 to 11 row groups a second, close to the network's cap (D18: about 0.12 to 0.13 GB a second). Measured after the restart.

## D56 (Dec 17): the plan's even-share fallback for the cheap tier, sized live to the network; the card's thread freed from the interpreter lock

- **Run 2 of the pass (with D55, 15:58 to 16:13 UTC):** 5,852 row groups, 301 full shards, 68.2 GB in 797 s. After warm-up it read 0.088 GB a second and the full stage ran 0.37 shards a second, against the 0.29 of run 1.
  - The main thread now waited for the tier's fetches, not for the full stage: the network was near its cap (the VM's receive counter showed 107 MB a second, D18 measured 0.12 to 0.14 GB a second at best).
  - The full stage's card thread was busy 96% of the time, about 2.5 s a shard in the tagger, against about 1.2 s in run 1: the new preparing thread's Python work (the kind classifier's text preparation) held the interpreter lock, and the card thread waited for it after every GPU call.
- **What could not fit:** 2.4 TB left at about 0.09 to 0.10 GB a second needs 6.7 to 7.4 hours, and the pass has about 5 hours before it opens no new file (21:29 UTC). At 0.37 shards a second, the 9,800 full shards left need 7.4 hours. Reading whole files in order would have stopped with about a quarter of the files unread, their 10M shards with them.
- **Changes:**
  - **The plan's fallback, an even share of every file, for the cheap tier only.** Each file still to open reads every 10M (and outside-full) shard, with its tier rows, plus a seeded share of its other row groups (`passrun.Pass(tier_share=...)`, a CRC of the seed, file and row group). The share is worked out at each file's opening so that the bytes left fit the seconds left at the network's rate (`production.tier_share`, `NET_BYTES_S` 0.095 GB a second, at least `TIER_SHARE_MIN` 0.5). `runs/pass/tier_share.json` on the VM can fix the share or change the rate while the pass runs (`share_dial`). Each tier file gets a `tier/NNN.json` with its share, row groups and rows read of the file's, for weighted estimates. The 200M's coverage is then known per file, the same rule in every file, never a cut at the end.
  - **The card's thread gets the interpreter back:** the switch interval drops from 5 ms to 1 ms in the pass's process (`SWITCH_S`), and the kinds are made in the window pool with the pass's classifier (`trial.prep_args`, the same model file, loaded before the pool forked; `kindclf.predict` gives the same answer for one text as in a batch).
  - **More fetches at once:** the tier's workers are raised for their wait on the network (`TIER_IO` 1.8, so 22), memory allowing (a tier worker holds about 0.75 GB, 24.7 GB were free).
- **The copies at each stop** are `atkill_run1.json` and `atkill_run2.json`; each run's last progress also becomes `progress_run<n>.json` at the next restart (`production.earlier_runs` reads only numbered runs).

## D57 (Dec 17): the card's batches are tokenized in the window workers

- **Run 3 of the pass (with D56, 16:21 to 16:29 UTC):** 2,312 row groups, 164 full shards (0.44 a second), 27.6 GB in 375 s; the first files read a share of 0.737 (`tier/001.json`: 307 of 405 row groups). The read fell to about 0.063 GB a second, so the full stage, not the network, set the pace again.
- **What held the full stage:** a profile of the interpreter lock (py-spy `--gil`, 20 s) found the tagger's tokenizing thread holding it 43% of the time (`BatchEncoding.convert_to_tensors` alone a fifth: lists of 256 windows by up to 512 tokens and their offsets turned into arrays in Python), the pools' result threads 15%, the card thread 12%. The card thread waited for the next batch's tokens a quarter of its time, and the GPU was busy 44% of the time.
- **Change (the same arrays, checked at run time):** each window worker also tokenizes its own window with the tagger's tokenizer (`train_tagger.encode_one`, a fast tokenizer encodes each text on its own), and the card's thread only pads them into the same batches (`pad_np`: right padding to the longest, the pad id, a zero mask, (0, 0) offsets, int64). On the first batch of the process, `pre_ok` compares the padded arrays with `encode_np`'s (values and types); if anything differs, `encode_np` is used for the rest of the run. The outcome is in the pass report (`pre_tokens`). A test checks the padding against a batch call on a stand-in tokenizer, and the fallback.
- **The copy at the stop** is `atkill_run3.json`.

## D58 (Dec 17): the full stage's bookkeeping in its own thread, and pools sized for the 10M to finish

- **Run 4 of the pass (with D57, 16:35 to 16:44 UTC):** 3,886 row groups, 244 full shards, 47.3 GB in 509 s. Once warm it read 0.100 GB a second (the network's practical cap) and the full stage ran 0.48 shards a second. The coordinator's own CPU fell from about 1.7 cores to 0.86. The token check passed (no batch tokenizing was seen in the profile).
- **What still held the 10M:** the main thread waited on the full stage's backlog 56% of the time. The card thread spent about 49% of its time waiting for the GPU, 15% on bookkeeping (lake writes, the reader's queue), 10% waiting on the plain-code pool, and the GPU was busy 51% of the time. The plain-code pool used 9.3 of its 11 workers (19.4 CPU seconds a shard).
- **The arithmetic:** about 9,460 full shards were left with 4.8 hours to the cut-off, so 0.55 shards a second are needed; at 0.48, about 88% of the 10.5M would have been done.
- **Changes:**
  - A third thread does each shard's bookkeeping in shard order once its pool part is done (`FullStage._book_loop`), so the card thread only tags. At most `in_flight` shards wait for it, which holds the card thread back when the pool is full.
  - 6 shards in the plain-code pool (`FULL_IN_FLIGHT`), at least 13 plain-code workers (`PIPE_MIN`) and 5 window workers (`WINDOW_MIN`; they now make kinds and tokens too): 22 tier, 13 plain-code, 5 window. Memory allowed it (16.8 GB available with run 4's 37 workers).
  - A failure in the bookkeeping stops the pass at its next submit, and `close` returns (tested).
- **The copy at the stop** is `atkill_run4.json`.

## D59 (Dec 18): session C's pass finished on a second VM (C2), and the exams beside it

- **Why:** the pass stopped for the night on Dec 17 and the first VM was deleted (6.31 of 12 running hours used, so 5.34 hours remain under the stop with the copy grace and margin).
- **C2** (`scripts/session_a.py start --session C2`): session C's step results go up with its inputs (every json of `runs/production`, the retrained kind classifier and the development votes, not the per-shard votes), so the chain runs only setup, the reader's merge (not copied home), the pass and the page reader. `runs/home/pass_done.json` lists the 1,143 10M shards and 48 tier files session C finished (their lake documents and tier files are home), and the pass skips them; session C's kept exam rows go up, so their reader jobs are made again after the pass (D55). Results come home to `runs/session_c2/`; the exams read both homes.
- **The exams start during the pass,** against the plan's "only after session C": the release gate chose version 2 at session C's start, so no gold label or registry answer can shape it any more. Exam documents' texts arrive home as the pass reads the exam files first.

## D60 (Dec 18): an exam prelude, and the exam and outside shards always read

- **Found while starting C2:** with "the exam files first", the exam documents' texts would have come home over about three hours, because the files holding an exam or outside shard are about half of all files. And with D56's share, an outside shard (exam 7's new documents) that is not a 10M shard could be left out of the tier, losing its documents for exam 7.
- **Changes:** the pass now starts with a prelude over a partial plan, only the 300 exam and 100 outside shards (`passrun.Pass(partial=True)`): their documents are kept, their tier rows go to `runs/pass/prelude_tier/` (the main tier files stay the main pass's), and the full stage takes the exam shards not finished yet. Its report is `runs/pass/prelude.json`, and a rerun skips it. In the main pass the exam and outside shards are always read with their tier rows, whatever the share (`always`). About 4.8 GB, under a minute of reading; the exam shards' full stage about ten minutes.

## D61 (Dec 18): the exam drivers, as built for Stage 3

- **Both homes:** `refinery/examdata.py` reads session C's home, then C2's (a shard C2 read again replaces C's rows), and C2's reader overlay last; the tier's exam rows come from the prelude's files (D60), the tier's value of a field being the span it points at (its date and identifier as normalized).
- **Exam 2, the gold labels** (`scripts/exam_gold.py`): Qwen3.7-Max (packs of 6, through the readers' own tool, quote checks and re-asks) and Claude Sonnet 5.5 (packs of 6 through the Batch API, the same fields and statuses as structured output, its system the readers' instructions with the tool line reworded) each give every gold document's kind and core fields, reading its first 8,000 tokens and last page (`readers.view(..., head_tokens=8000)`; the default 6,000 keeps every cached request unchanged). A document is labelled once, so a rerun asks only for texts that came home since. The 240 spread over the kinds come from Claude Haiku's kind for each of the 3,000 spare documents, one kind at a time in a seeded order, the 18 kinds with a schema only ("other" has no kind fields), and they wait until all 3,000 are sorted. Disagreements under the sealed rules (`matching.agree`) and a seeded 10% of the agreements go to the reviewer as evidence windows (`tools/adjudicate.py`'s sheets); those verdicts and the agreements make the gold.
- **Exams 6 and 7, the judge** (`scripts/exam_judge.py`): Claude Haiku 5.5 through the Batch API, one document a request, the same view as the gold. For each core field it first copies the words that state it and gives the document's own value, then rules on our value: right, wrong, invented, missed or absent. Sides: the 10M's record (v2, overlay included; judged again where the overlay changed it) and the tier's record on the 3,400 random exam documents, and the tier's on the 1,700 new ones.
- **Exam 4, the question test** (`scripts/exam_questions.py`): code keeps a written question only when its quote is in the text and its answer is at most 8 words, and sets where the quote sits from its place. An answer is right when, folded to its words, it equals the writer's answer, or their similarity is 0.8 or more, or the writer's words appear in it in order and it is at most twice as long. The record is every field we keep, whatever its status; the tables are each stored table's text from its place (at most 3,000 characters a table, 12,000 with the record).

## D62 (Dec 18): the gold set's adjudication, and Claude money moved to the judge

- **The reviewer reads every disagreement,** as the plan says (`tools/gold_verdicts.py add`, `runs/exams/gold/verdicts.jsonl`); the gold takes the reviewer's verdict wherever there is one. A seeded sample of 100 items (60 disagreements, 40 agreements) measures each labeller against the reviewer.
- **Claude Opus 5.5 as a second, neutral reader** (`exam_gold.py adjudicate`): 10 items a request, the labellers' values in a seeded order, the verdicts first, second, other, not_stated, cannot_tell. Its batch was stopped by the 'gold' sub-cap's guard after 70 requests (700 of the 1,029 disagreements, 1.87 USD). The answers were kept in the cache, so a rerun with `--limit 700` wrote them at no cost; the orders are now drawn over every item, so a partial run keeps them. The other 329 disagreements have the reviewer's verdict only. How often the second reader agrees is reported, never used to change a verdict.
- **Sub-caps:** probe 0.5 to 0.1 (nothing spent) and gold 8.0 to 7.7 (7.67 spent, nothing left to send), so the judge goes from 3.5 to 4.2 for the 10M side (about 1.3 USD by the 3,400 tier records' cost). The total stays 12.0.

## D63 (Dec 18): Session C2's pass killed for memory, and the question test's missing answers

- **The pass was killed by the kernel at 04:14 UTC** (out of memory, 56 GB; the main process held 11.4 GB). The 40 pool workers lived on as orphans; their process group was stopped, then the chain resumed at 04:29 UTC on the same VM (`resume`, about 15 minutes lost). Each tier worker had about 1.2 GB of private pages after 50 minutes: the workers are forked from the parent's heap, and the collector's walks over inherited objects copy those pages.
- **Fixes:** `gc.freeze()` before the pools are forked (`vm/production.py`); the coordinator sends no new read while the machine has less than 8 GB available, and counts each wait as `memory_waits` (`passrun.available_gb`, `MIN_AVAILABLE_GB`); the reader's queue holds at most 12,000 hard documents instead of 20,000. The pass and production tests pass.
- **The question test:** the first answering round (`questions_answer.log`) left 3,873 of the 4 x 3,883 answers missing (record 133, tables 1,008, bm25 917, full 1,815). Every request returned, but Qwen3.8-27B wrote its answers out as text first and ran out of tokens before the tool call. A second round asks only the missing questions, at most 20 a request, with 120 tokens a question plus 1,500, and ends the message with "Call record_answers directly, with no text before it." (245 requests, about 49 credits). The first round's answers are kept.

## D64 (Dec 18): the copy home in six SSH streams

- **Found at 04:42 UTC:** the watcher's copy of the pass's new files ran at 0.5 MB/s, one tar stream over SSH, while the pass writes about 1.1 MB/s (1.79 MB per full 10M shard at 0.58 shards a second, plus tier files). At that rate the copy falls behind by hours and the watcher would delete the VM at the hard stop with lake shards still on it. The VM was not the cause: gzip used 2.5% of a core and the machine had idle CPU.
- **Measured from the laptop** (random bytes over SSH, while the old copy ran): one new stream 1.48 MB/s, four 2.56 MB/s in all, eight 3.21 MB/s in all.
- **Change (`scripts/session_a.py`):** each round lists the new files on the VM (`find -newermt`, *.tmp left out, every name once, a closing marker so a broken listing raises instead of reading as no files), deals them by size into `COPY_STREAMS = 6` groups and copies each group in its own SSH stream (`tar czf - -T -`). A stream whose connection breaks (ssh exit 255) or whose archive is cut short raises once every stream has ended, and `copy_since.json` moves on only after every stream succeeded. Three new tests; the driver's tests pass.
- **Restarted at about 04:52 UTC:** the old watcher and its copy stopped (its round's partial file discarded, nothing marked copied), the new watcher started (`runs/logs/session_c2_watch3.log`). Its first round lists 6,798 files, 1.42 GB.

**D62, settled (Dec 18, about 05:15 UTC):** the reviewer read every one of the 1,029 disagreements (sheets todo_000 to todo_019) plus the 100-item sample, 1,069 verdicts in `runs/exams/gold/verdicts.jsonl`, so the gold takes the reviewer's verdict on every disagreement and the second reader's adjudications serve only as a check. `exam_gold.py settle` wrote `gold.json`: 840 documents, 4,811 values where the two labellers agreed and 1,069 from the review. On the 1,017 disagreements with a decided truth, Sonnet 5.5 was right 599 times and Qwen3.7-Max 363. The 40 agreements checked were all right. Opus 5.5 asked again, as a second reader with the same evidence windows, agrees with the reviewer on 454 of the 652 items it could decide (0.696; it could not tell on 42): authors 0.803, date 0.742, issuer 0.729, place 0.711, kind 0.647, title 0.642, identifier 0.615. Most differences are conventions, not misreadings (a doc-type label kept or dropped, a series name taken as the title, an affiliation or venue taken as the place, a ticker or ISBN taken as the identifier). Conventions added while reading the last sheets: a page of separate notices from different issuers (a gazette page, a bid-notice page) gives null for every field; a document whose own dates contradict each other gets SKIP; a newspaper's or a funeral home's death notice differs (news article against other); a press release's own address wins over its dateline.

## D65 (Dec 18): the question test graded, and 200 grades checked

- **Graded** (`exam_questions.py grade`, `runs/exams/questions/grades.json`): 3,883 questions on 500 documents. Share answered right: the record alone 0.055, the record with its tables 0.136, the same number of the document's own characters picked by BM25 for each question 0.579, the full text 0.857. On the 321 questions whose answer sits in a table, the record with its tables answers 0.866 (the full text 0.938). The record with its tables answers 0.159 of what the full text answers (shard-then-document bootstrap 0.133 to 0.185, design effect 1.64). **H4 is not met:** the difference against BM25 is -0.443 (95% interval -0.473 to -0.413, one-sided low -0.469).
- **The check of 200 grades, by the same reviewer** (`check_sheet.md`, `check_verdicts.json`): the code's verdict matches the reviewer's on 178. It marked 21 right answers wrong (extra words or units, "No" for "no charge", one date written two ways) and one wrong answer right ("170 μm" against "100 μm"). In the sample the code's right answers per condition against the reviewer's: record 1 against 4 of 42, tables 7 against 8 of 57, BM25 23 against 30 of 51, full text 40 against 49 of 50. The code is strict, most of all on the text conditions, so H4's gap would only widen with the reviewer's grades. The sealed grading rule stays the reported one.

## D66 (Dec 18): the seal's first amendment, two parsers changed in form only

- **Found by the scorecard:** `tools/check_seal.py check` reported `refinery/toolbox.py::parse_date` and `::to_number` changed since the seal. D38 (Dec 17, about 10:50 UTC) had made `parse_date` return at once on text with no digit and `to_number` use a pattern compiled once, after the seal (06:53 UTC) and before any exam document was run or graded.
- **Checked:** `tools/check_parser_amendment.py` runs every comparison the exams make with the sealed version (kept in `backups/programs_before_d38/toolbox.py`, its hashes equal to the seal's) and the current one side by side. Exam 2 (2,280 scored documents over four systems), exams 6 and 7 (8,498 judged documents), CUAD (102) and the registries (1,792 answered records): `parse_date` 9,674 calls on 3,173 distinct strings, no difference; no exam calls `to_number`. The patterns and tables both read are the same.
- **Recorded:** amendment 1 at the end of `notes/hypotheses.md`, and new seal lines for the two functions and that file (the old lines kept, `backups/hypotheses.sha256.before_amendment1`). The seal holds. The check runs again on the final scores.

## D67 (Dec 18): dated corrections found while the notebook recomputed earlier numbers

- **The review set's counts (D20):** the saved verdicts (`runs/review/verdicts.jsonl`) give 32 skipped, 430 not stated and 438 values over the 900 items, where D20 printed 31 skipped and 431 not stated: one item D20 counted as not stated is a skip in the file. Recomputed from the file, the readers in packs are right on 0.901 (27B), 0.881 (Flash-Next) and 0.869 (Plus) of the core values, against D20's 0.900, 0.880 and 0.869. No decision rested on the difference (the gate was read on the check set, D22).
- **Session C's kind classifier:** session C and C2 used the classifier retrained in session C (accuracy 0.611; `production/kindclf.json` says `"use": "new"` in both homes), not session B's 0.583 as a status note of Dec 17 said. That note is corrected; this log never said otherwise.
- **The tagger's field F1:** D35's 0.435 is session B's 0.4347 rounded; session C measured the same tagger at 0.4341 before its top-up (0.4262 after), which this log gives as 0.434 and 0.426. Not an error, recorded so the notebook's four decimals read the same as the notes.

## D68 (Dec 18): the scorecard gains H1's time side and an exploratory H7, and the pass is counted once

- **H1's time side** (`exam_score.h1_time`): the production sessions' card seconds (every billed hour of C and C2, create to delete) over the documents of the full stage (`runs/pass_summary.json`), against the 4B's 0.381 GPU seconds a document from session B. The all-in figure counts every card hour of the project. H1's verdict is now met only when both its F1 ratio and its time hold; its F1 ratio is already not met (0.604).
- **H7, exploratory** (`exam_score.h7_explore`): the sealed test needs a field to end "right and accepted", and nothing is accepted (D42). The exploratory version counts a field as fixed when the pass's stored value is not right on the gold and the text reader's value, kept by the readers' own checks, is right, on the gold documents the reader read after the pass (`exam_reader_answers.jsonl`). Routing is compared two ways: by a share of the documents (the sealed wording, "10% of documents", each rule's first documents in route's own order), and by the same share of the hard documents' summed reader cost (route's own unit). A dry run with the 4B's answers standing in for the reader showed why both are needed: by cost, the gain rule routes three times as many short documents. Neither is a verdict on the sealed H7.
- **`scripts/pass_summary.py`:** the lake (later home wins) and the tier files counted once, inside Arrow, so the notebook reads one small file. The prelude's exam and outside rows that the main pass read again count once, and those in files the main pass never opened count as read.
- **A stale test:** `tests/test_probe_models.py` pinned the Claude probe sub-cap at 0.5; D62 made it 0.1 (backup in `backups/`).

## D69 (Dec 18): spans cut inside a word, measured, and the card's H6 key

- **The finding:** stored titles, issuers and places sometimes start or end inside a word ("SERVATION", "PARTMENT OF ENERGY", "ined Notice of Fil"). `tagger.decode` starts a span at the first word piece tagged B or I and ends it at the last one, with no growth to the word's edges. A quick count on 40 gold documents found 12 of 101 such values cut inside a word.
- **No stored value changes:** the 10M's texts are on no machine now, so the pass cannot be redone. `exam_score.widen_explore` (exploratory) grows every stored title, issuer, place and identifier whose value is its own span to whole words, using the exam texts, and scores it again under the sealed rules. On the 400 random gold documents 96 values grew (title 29, issuer 39, place 17, identifier 11), and core F1 moved from 0.4197 to 0.4342 (paired one-sided 95% interval 0.0082 to 0.0216). On H6's 1,476 registry documents 101 titles grew and the share right moved from 0.7066 to 0.7080. The fix belongs in `tagger.decode` for a next pass; H1, H2 and H6 stay as sealed.
- **The card's H6 key:** `step_card` read `h6.verdict`, but `registries.json` keeps the verdict per source (`h6.pooled.verdict`), so the card would have printed "pending" for H6 after the scoring. Fixed (backup in `backups/`).

## D70 (Dec 18): the vote loses to the tagger alone when every source is weak (finding, no stored value changed)

- **What section 49 measures:** on the 400 random gold documents the tagger alone scores core F1 0.488 and the vote of every source 0.420. Of the 126 disagreements the vote gave to a program, 104 were won at support 0.
- **Why, in `refinery/vote.py`:** a source's weight is its development log-odds floored at zero, so every source right less than half the time for a kind and field gets weight 0, and the ranking between weak sources is lost. `vote()` then breaks the tie by group size and takes the first group, and the programs' candidates come before the tagger's, so a program's value wins.
- **For a next pass:** rank tied groups by their sources' reliability before the floor (the tagger is right more often than the programs on most fields), or keep the tagger's value when no group has support. The calibrated chance already marks these values (median 0.076 where only programs gave one), and nothing is accepted, so the review queue would see them as weak; the exam scores count them as stored values. H1, H2 and H3 stay as sealed.

## D71 (Dec 18): the memory guard stopped the pass for good, and the tier fill on CPU machines

- **What happened:** from 06:44 UTC session C2's pass read nothing. D63's guard waits while less than 8 GB is free, and 6 GB was free with nothing in flight: the memory was the pass's own idle workers' (49 GB in use, load average 0.00), so nothing could free it and the loop slept without end, without writing its progress either. Found at 07:15 UTC by asking the VM (the copied progress had not moved since 06:42).
- **Fix:** `passrun.MIN_IN_FLIGHT = 4` reads always run whatever the guard says (a test with 0.5 GB free now finishes). The pass's process group and its reader server's were stopped, the one changed file sent, and the chain restarted at 07:17:55 UTC; it skips the finished steps, and the pass resumes from the lake and the tier files written (run 3, with run 1 and 2's progress kept). About 33 minutes of reading were lost.
- **The tier fill (Dec 18: cover the 200M as cheaply as possible):** the cheap tier needs no card, so the row groups the pass leaves unread (the files never opened, and the even share's left-out row groups, D56) are read by CPU-only machines (8 vCPUs and 8 GB, 0.60 USD an hour each) with the pass's own reader, workers and tier programs (`vm/tierfill.py`, `scripts/tier_fill.py`, `vm/setup_cpu.sh`, the same package versions as C and C2's venv-work). The plan is made from the tier files at home after the pass's last file, so no row group is read twice (`pass_summary.py` refuses an overlap), and the fill's files are counted apart from the pass's. Their ledger is `runs/tier_fill/ledger.jsonl`, outside the 12 card hours.

- **Result (10:21 UTC):** the 4 machines read 112,505,166 documents in 550 files, 112,536 of the plan's 112,537 row groups. Row group 108 of file 63 (`000_00063/0108`, 1,000 documents) failed twice on machine 2 before its restart, so its tier file is empty, and it is the only row group of FinePDFs never read. The tier holds 206,916,202 of 206,917,202 documents: 94,411,036 read by the pass (D74) and 112,505,166 by the fill. Each of the 4 crashed once with a broken process pool (a worker killed for memory, 7 workers on 8 GB) and was restarted with 5 workers, skipping its finished files, machine 0 over SSH and the others by a keep-alive loop. 3 more machines hung in BUILD and were deleted when the provider allowed it, one after about 90 minutes. 7 machines, 12.87 machine hours from create to delete, 7.72 USD at most (5.86 for the 4 that ran), outside the 12 card hours; the provider lists none of ours after the fill.

## D72 (Dec 18): session C2 wrote no exam reads (a bug, found after the pass)

- **What the record says:** `pass.json` has `exam_reads: 0` and `exam_jobs_rebuilt: 3400`, and `exam_reader_answers.jsonl` is empty. The text reader read 10,672 hard documents (1,078.6 card seconds) and the overlay voted them again (`revoted`: 10,672 documents in 1,069 shards).
- **Why:** a restarted pass skips the shards an earlier run finished, so `FullStage.add_exam_jobs` makes their exam jobs again from the kept rows (D55). It put them in `exam_jobs` but not in the reader queue's exam lane, so the drain after the pass read only hard documents, until `deadline - DRAIN_TAIL_S`; the exam jobs left over were then skipped by the same time check. The exam reads the first two runs made during the pass were held in memory until the step's end, and both runs died (D63, D71). `seconds.exam_reads` (1,069) counted the drain's time, not exam reads.
- **Fix (for a next run):** a rebuilt job goes into the exam lane like a job made during the pass, and the exam seconds count only the reads (`tests/test_production.py`). Reading the 3,400 now would have meant holding the card past its watcher near the 12-hour stop, for an exploratory analysis only, so it was not done.
- **What it changes:** H7's exploratory version has no reader answers on the gold documents, and section 49 can show only the routed documents' overlay. H7 stays not testable as sealed (D42).

## D73 (Dec 18): the page reader kept no value

- **What the record says:** `production/pages.json`: 300 damaged scans offered, 292 original pages fetched and rendered, 8 PDFs that PDFium could not open, 105 seconds, and 0 values kept (`pages.jsonl` empty). The page server answered every request with HTTP 200 (`logs/serve_pages.log`).
- **What is not known:** why `readers.page_values` kept nothing from 292 answers. The step saves only the kept values, not the model's answers, so the cause cannot be read now; session B's page step had no candidate, so this path met real answers for the first time in C2. The likeliest place is the parse of the 4B's answer, not the fetch or the rendering.
- **For a next run:** keep every page answer beside `pages.json`, and test `page_values` on a handful of real answers before the step runs at scale. The notebook reports the page reader as having kept nothing.

## D74 (Dec 18): the summary counted 2,000 prelude rows twice, and a faster kind count

- **What showed it:** after the fill, `scripts/pass_summary.py` counted 206,918,202 rows read, 1,000 more than the dataset holds, so "never read" came out at -1,000.
- **Why:** a prelude tier file was left out only when the main pass had read every one of its row groups again. File 151's prelude held 3 shards and the main pass read 2 of them again, so the whole file counted and 2,000 rows counted twice (the pass's 94,413,036 is 94,411,036; the fill was never affected).
- **Fix:** such a file now counts only the row groups the main pass did not read (`count_tier(path, drop=...)`, its bytes in proportion), and the summary refuses a total above the dataset's rows. The kinds are counted with Arrow's value_counts, the same counts about 100 times faster than a Python list over 207 million rows (backups in `backups/pass_summary.py.before_*`).
