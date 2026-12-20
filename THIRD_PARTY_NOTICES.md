# Third-party notices

## Shipped in this repository

- **CUAD** (The Atticus Project, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). `data/cuad/gold.json` holds the
  lawyers' answers for the 102 test contracts, mapped to this project's fields by the rule in `refinery/cuad.py`. The
  contracts themselves are not shipped. Source: <https://www.atticusprojectai.org/cuad>.
- **FinePDFs** (Hugging Face, [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/)). `data/finepdfs/tree.json` is its
  file listing at commit `220bac3a`. The records in `runs/` hold document ids, lengths and measurements from it, and the
  text of one US federal document, the House bill H.R. 8019 of 2020, which is in the public domain.
  Source: <https://huggingface.co/datasets/HuggingFaceFW/finepdfs>.

Product names and logos in the figures belong to their owners and are used only to name the tools.

## Used, not shipped

| What | License | How it is used |
|---|---|---|
| FinePDFs documents | ODC-BY 1.0 | the input. `scripts/fetch_fixtures.py` fetches 20 of them for the tests |
| Qwen3.5-0.8B, Qwen3.5-4B, Qwen3-Embedding-0.6B | Apache-2.0 | the text reader, the page reader and baseline, the sampling of documents |
| Ettin encoders, 17M and 32M | MIT | the tagger |
| MiniLM-L12-H384-uncased | MIT | a tagger candidate that was not picked |
| RE2 and its Python package | BSD-3-Clause | every extraction pattern |
| fastText | MIT | the kind classifier |
| vLLM | Apache-2.0 | serves the readers on the rented GPU |
| ppi-python | MIT | a test compares our estimator with it |
| Crossref, arXiv, GovInfo and ERIC | each service's own terms | official titles, dates and authors for exam 1 |
| Common Crawl | its terms of use | the original PDFs of 300 badly read pages |

The models behind the agents and the judge (Qwen and Claude) were reached over paid APIs under their providers' terms.
