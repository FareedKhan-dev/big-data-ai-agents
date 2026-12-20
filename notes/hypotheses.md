# Sealed predictions and exam rules (pdf-refinery)

Written Dec 17 2026, before session B runs version 1 on any exam document and before any exam is graded. Its sha256, and the sha256 of every file it rests on, are in `notes/hypotheses.sha256`; `tools/check_seal.py` checks them when the scores are printed. A change after sealing is an amendment appended at the end with its date and reason, never an edit, and the seal file records each version.

## The predictions

Every interval below is bootstrapped by shard, then by document within the drawn shards (10,000 resamples, seed 0), because the exam documents come about 11 to a shard from 300 random shards (the plan, "The metrics"). Each verdict is one of three:
- **met:** the decisive bound clears the threshold in the predicted direction;
- **not met:** the opposite bound clears it, so the data rule the prediction out;
- **unresolved:** neither.

Core-field F1 is micro F1 over the six core fields under the matching rules (`refinery/matching.outcome`): precision is right / (right + wrong + invented), recall is right / (right + wrong + missed). A field the gold could not see (outside its view of the first 8,000 tokens and the last page) is set aside as unscorable and counted; "not stated" is scored only where the gold saw the whole document.

| # | Prediction | Sample | Test, and what decides |
|---|---|---|---|
| H1 | Our core-field F1 on the 400 random gold documents is at least 95% of Qwen3.5-4B's, at under 1/100 of its GPU time per document in production. The all-in figure, every GPU hour of the project counted, is printed beside it. | the 400 random gold documents: our production output (version 2) against the 4B, which reads each one's first 14,000 characters (about 4,000 tokens) with the text reader's own prompt (`vm/readers.py baseline`) | the ratio of the two F1s, paired by document; met when the lower end of its two-sided 95% interval is at least 0.95 and the production GPU seconds per document are under 1/100 of the 4B's measured seconds per document |
| H2 | Version 2 beats version 1 on core-field F1 on the gold set. | the 640 gold documents | the paired difference v2 minus v1; met when its one-sided 95% lower bound is above 0 |
| H3 | Accepted core values are right at least 90% of the time on the random gold set. | the accepted core values of version 2 on the 400 random gold documents (about 1,700) | the share of accepted values that are right; met when the lower end of its two-sided 95% interval is at least 0.90 |
| H4 | The record and its tables answer more questions than the same number of characters of the document's own text, picked by BM25 for each question. | the 500 question documents (about 4,000 questions) | the paired difference in the share answered, by question; met when its one-sided 95% lower bound is above 0 |
| H5 | Scored by the same judge, the 200M tier's core-field accuracy on new documents is at most 5 points below its accuracy on the 10M. | 1,700 outside documents against the 3,400 random 10M exam documents, with 200 new gold documents checking that the judge errs alike on both sides | the drop (10M accuracy minus new-document accuracy); met when its one-sided 95% upper bound is at most 5 points |
| H6 | Where the official title is in the text at all, our title matches it (similarity 0.9 or more) on at least 85% of documents. | the registry documents whose official title is in their text (rule below) | the share matching; met when the lower end of its two-sided 95% interval is at least 0.85, pooled over the registries; each registry's own share and interval are reported beside it |
| H7 | Where the text reader runs on every gold document, routing by expected gain fixes more fields than lowest-confidence-first at a budget of 10% of documents. | the gold documents, read in full by the text reader in Stage 3; budgets of 5% and 25% reported beside | the paired difference in fields fixed (a field fixed: not right without the reader, right and accepted with it); met when its one-sided 95% lower bound is above 0 |

**Powers, estimated at planning and printed again at grading:** H1's ratio interval is about plus or minus 3%, so the point ratio must reach about 0.98; H2 can show a gain of about 1 to 2 points; H3 needs a point precision of about 0.92; H4 a gain of about 1.5 to 2 points; H5 a drop of about 3 points; H6 a point of about 0.88 with 450 documents and about 0.91 with 120; H7 routes only 64 documents at 10%, so a small gap will stay unresolved. Each interval prints its design effect.

## The matching rules

The rules are `refinery/matching.py`, whose docstring states them field by field; its sha256 is sealed. Kind fields are compared by the type their schema gives (number within 0.5%, money exact with its currency, enums exact, text by similarity of 0.8 or more).

## Exam 1: the registries

A registry document was drawn by its host (arXiv, GovInfo, ERIC) or by a DOI on its first page (Crossref), in session A (`refinery/docs.registry_source`). Each is looked up once, only after session C ends, from this PC, with the generic User-Agent `dataset-plan-check/1.0` and no email address. A document the registry does not answer is counted as unanswered, never dropped in silence.

- **The record's identifier:** arXiv, the id in the document's address (its version dropped); GovInfo, the package id in its address; ERIC, the ED or EJ number in its address; Crossref, the first DOI on the document's first page.
- **What each record gives, as our fields:** title is the record's title (arXiv entry title, Crossref `title[0]`, GovInfo MODS `titleInfo/title`, ERIC `title`); authors are the record's person authors (arXiv authors, Crossref `author` given and family, GovInfo MODS names with the role author, ERIC `author`); date is the record's issue date (Crossref `issued`, GovInfo `dateIssued`, ERIC `publicationdateyear`, arXiv the first version's date or the latest version's date, either one).
- **How they are compared:** title right at similarity 0.9 or more (`matching`); authors right only at a set F1 of 1.0; date compared on the year, with month and day reported apart where both sides give them. Kind is only a sanity check here (arXiv documents should come out as research articles), because these documents were picked by their website.
- **"The official title is in the text at all" (H6):** the official title, folded as `matching.norm_title` folds it, is a substring of the document's text folded the same way, with a hyphen at a line break joined first.

## Exam 3: CUAD's 102 test contracts

The mapping from CUAD's categories to our fields is `refinery/cuad.py` (its docstring states it), and its answers are `data/cuad/gold.json`; both sha256 are sealed. In short: title is the Document Name; date is the Agreement Date, or the Effective Date where no Agreement Date is labelled, read by `cuad.gold_date`, and not stated where neither is; issuer is right when it names one of the Parties, a span counting as a name only when it holds a capitalized word that is not an article or a role word, or a company suffix after a word; governing law is scored only against a kind field whose name holds "govern" or "jurisdiction", and only if some final kind's schema has one; authors, identifier and place are not scored. The pipeline reads the contracts' texts only; the labels never leave this PC.

## What is not a prediction

The whole-10M accuracy (exam 6, prediction-powered inference), the question test's other conditions, the weak-spot slices (exam 8), the code checks (exam 5), the straight-through rate and the cost figures are reported with their intervals, not judged against a sealed threshold.

## Amendment 1 (Dec 18 2026, 05:30 UTC): two sealed parsers changed in form, with the same output

`refinery/toolbox.py::parse_date` and `refinery/toolbox.py::to_number` changed on Dec 17 at about 10:50 UTC (D38), after this file was sealed and before session B ran version 1 on any exam document or any exam was graded: `parse_date` returns at once on text with no digit (every date form it reads needs one), and `to_number` uses its pattern compiled once. The sealed sources are kept in `backups/programs_before_d38/toolbox.py`, and their hashes equal the first seal's. `tools/check_parser_amendment.py` ran every comparison the exams make with both versions side by side (exam 2's 2,280 scored documents over four systems, the 8,498 judged documents of exams 6 and 7, CUAD's 102 contracts and the 1,792 answered registry records): `parse_date` was called 9,674 times on 3,173 distinct strings and gave the same answer every time, and no exam's comparison calls `to_number`. The patterns and tables the two functions read are the same in both files. The rules are unchanged in effect, and the seal file gets new lines for the two functions and for this file. The check runs again on the final scores.
