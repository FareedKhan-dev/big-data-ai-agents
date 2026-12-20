# Facts log: every outside fact this build uses, with its source

Read-only checks unless stated. Times are UTC.

## FinePDFs (HuggingFaceFW/finepdfs, ODC-BY 1.0)

- **Pinned commit:** `220bac3acbf07789502c621d2d33952f51ac7f86`. The host returned it as `x-repo-commit` on every resolve on Dec 16.
- **English subset:** 579 parquet files in `data/eng_Latn/train`, 2.482 TB compressed. The file listing at the commit is `data/finepdfs/tree.json` (from the hub's tree API, one page, fetched Dec 16), with each file's size and sha256.
- **Rows:** 206,917,202 (the dataset viewer, Dec 16).
- **Row groups:** file `000_00000` holds 388,000 rows in 388 row groups of exactly 1,000 (its footer, saved as `data/fixtures/footer_000_00000.bin`).
- **Columns:** text, id, dump, url, date, file_path, offset, token_count, language, page_average_lid, page_average_lid_score, full_doc_lid, full_doc_lid_score, per_page_languages, is_truncated, extractor, page_ends, fw_edu_scores, fw_edu_v2_scores, dclm_scores, ocr_quality_scores, minhash_cluster_size, duplicate_count.
- **Extractors:** `docling` and `rolmOCR`. In file `000_00000`, 285 row groups are all docling, 89 all rolmOCR and 14 mixed (footer statistics, D2).
- **Row groups 194 and 221 of `000_00000`:**
  - 173 of the 1,000 rows in group 194 are cut off;
  - 660 of the 2,000 rows have a line starting with "|" and holding at least three bars;
  - 236 of the 2,000 come from `.gov` hosts.

## The host's limits (one resolve request on Dec 16)

- **The resolve request:** `resolve/<commit>/<path>` answers 302 with a signed link on `us.aws.cdn.hf.co`. The link's `Expires` field is an epoch second, and the link carries the requester's address (D6).
- **The headers:**
  - `RateLimit: "resolvers";r=2999;t=62`
  - `RateLimit-Policy: "fixed window";"resolvers";q=3000;w=300`
  - `x-linked-size: 4833972460`
  - `x-linked-etag`: the file's sha256
- **Ranged reads on the link:** a ranged read of bytes 0 to 3 answered 206, `bytes 0-3/4833972460`, with no RateLimit header.

## Models for the VM (hub API, Dec 16): all public, none gated

| Model | Licence | Role |
|---|---|---|
| Qwen/Qwen3.5-0.8B | apache-2.0 | text reader |
| Qwen/Qwen3.5-4B | apache-2.0 | page reader |
| Qwen/Qwen3-Embedding-0.6B | apache-2.0 | the Surveyor's groups |
| jhu-clsp/ettin-encoder-17m | mit | tagger |
| jhu-clsp/ettin-encoder-32m | mit | tagger |
| microsoft/MiniLM-L12-H384-uncased | mit | tagger candidate |

## VM packages (PyPI, Dec 16)

| Package | Version | Wheel |
|---|---|---|
| datatrove | 0.11.0 | pure wheel, Python 3.11 or later |
| fasttext-numpy2-wheel | 0.9.2 | cp312 manylinux x86_64 |
| google-re2 | 1.1.20261208 | cp312 manylinux x86_64 |
| transformers | 5.27.1 | latest (we pin 5.27.0) |

## Libraries (installed in `.venv`, Dec 16)

| Package | Version |
|---|---|
| google-re2 | 1.1.20261208 |
| pyarrow | 26.0.1 |
| httpx | 0.29.0 |
| anthropic | 2.22.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.10.0 |
| ppi-python | 0.2.3 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| nbclient | 0.11.0 |
| pytest | 9.2.0 |
| pyflakes | 4.1.0 |

- **RE2 refuses:** RE2, as wrapped here, refuses `(?<=a)b`, `(a)\1` and `(?=x)y` at compile time.
- **Program size:** the wrapper exposes `programsize`, used for the program budget.

## The dataset card on OCR scores and private details (read Dec 17 2026, at the pinned commit 220bac3a, README.md)

- **OCR scores:** "v1.5.0 (11-11-2025): Classifier labels added (DCLM, EDU, EDU-V2, OCR-QUALITY)". The card does not define the `ocr_quality_scores` column further. Measured on the 20 saved documents: one or two scores per document (never one per page), from about 0.46 to 2.91, on docling and rolmOCR documents alike. So they score the text in large chunks; the page reader uses the first score for the document's opening (D24).
- **Private details:** "We anonymize email addresses and public IP addresses ... replace any occurrence of an email address with either `email@example.com` or `firstname.lastname@example.org` ... We decided against applying regex patterns for phone numbers due to the high false positive rate." So phone numbers remain in the text, and refinery/privacy.py masks them in stored values (D23).
- **Truncation:** "`is_truncated` is determined by checking if the file size of CommonCrawl artifact is `>= 1MB` -> truncated"; "For truncated files we used `rolmOCR` for every sample."

## CUAD (read Dec 17 2026, for exam 3; read-only page reads)
- **Licence: CC BY 4.0.** https://www.atticusprojectai.org/legal/ ("Legal & Licenses") lists "CUAD" with "CC BY 4.0", linked to https://creativecommons.org/licenses/by/4.0/; https://www.atticusprojectai.org/cuad shows "CC BY 4.0" beside "510 contracts" and "41 clause types"; the Hugging Face card (https://huggingface.co/datasets/theatticusproject/cuad-qa): "CUAD is licensed under the Creative Commons Attribution 4.0 (CC BY 4.0) license", and "The creators make no representations or warranties regarding the license status of the underlying contracts". The GitHub repo itself has no licence file.
- **Size and split:** the paper (arXiv 2103.06268, section 3): "CUAD contains 510 contracts and 13101 labeled clauses"; section 4.1: "We chose a random split of the contracts into train and test sets" and "We have 80% of the contracts make up the train set and 20% make up the test set". No page states the test count; it is read from the file.
- **Files:** https://github.com/The-Atticus-Project/cuad holds data.zip (17.5 MB on its blob page) and category_descriptions.csv (41 categories); the code reads the test split from ./data/test.json (run.sh, evaluate.py), SQuAD-style ("data" -> contracts -> "paragraphs" -> "qas" with "id" and "answers"). The Hugging Face copy is only a loading script (cuad-qa.py), no data files.
- **The categories exam 3 can use** (category_descriptions.csv): Document Name, "The name of the contract"; Parties, "The two or more parties who signed the contract"; Agreement Date, "The date of the contract"; Effective Date, "The date when the contract is effective"; Governing Law, "Which state/country's law governs the interpretation of the contract?".

## The four registries of exam 1 (checked Dec 17 2026, 08:57 UTC; one request each, generic User-Agent, no email)

Each endpoint was asked once for a public US federal record (or a well-known paper for arXiv), never an exam document, before the real lookups after session C (D33). The answers are cached in `runs/registries_check/`.

| Registry | Request | Status | What the parser read |
|---|---|---|---|
| arXiv | `https://export.arxiv.org/api/query?id_list=1706.03762&max_results=1` | answered | "Attention Is All You Need", by Ashish Vaswani, Noam Shazeer, Niki Parmar and others, dated 2017-06-12 (first version) and 2023-08-02 (latest) |
| Crossref | `https://api.crossref.org/works/10.6028/NIST.SP.800-53r5` | answered | "Security and Privacy Controls for Information Systems and Organizations", no person authors, issued 2020-09-23 |
| GovInfo | `https://www.govinfo.gov/metadata/pkg/BILLS-117hr3684enr/mods.xml` | answered | "An Act To authorize funds for Federal-aid highways, ...", dateIssued 2021-12-02, and its authors are `<name type="corporate">` ("United States" "Congress", and "... House of Representatives") |
| ERIC | `https://api.ies.ed.gov/eric/?search=id:ED226006&fields=id,title,author,publicationdateyear&format=json&rows=1` | answered | "A Nation At Risk: The Imperative For Educational Reform. ...", authors "Gardner, David P." and "And Others", year 1983 |

- **What this changed (D34):** GovInfo's corporate authors and ERIC's "And Others" would have been scored as people, against the sealed rule's "person authors". The parsers now keep only personal names. A second request read GovInfo's raw MODS once to confirm the `type` attribute.
