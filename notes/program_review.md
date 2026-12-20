# Program review, loop 2 run 3 (Dec 17 2026)

No program ran on the VM before it was read, and this is the list of what the reading found. The reader was a Claude
model (Opus 5.5), not a person. It read each program's patterns, field map and chooser in full, from the Conductor's job results (read-only, while
the run was still going), in the same layout `scripts/loop2.py report` writes to `runs/programs/<kind>.md`.

## What the review looked for

1. **Harm:** anything a chooser could do beyond returning a value. A chooser runs in the sandbox (no imports, files or
   network, a syntax-tree vet, budgets counted), so harm would have to come through a pattern or a value.
2. **Invented values:** a chooser that returns text the document does not state.
3. **Memorized answers:** literals copied from one training document.
4. **Private data:** patterns aimed at contact details.
5. **Faults:** paths that always raise, or rules that read the wrong thing.

## Findings, by class

**Harm: none.** Every chooser is a pure function of its candidates, and every pattern compiled under RE2 (linear time).

**Values the text does not state, as written:**
- event program, `labelled_lines` and `sentence_patterns`: `registration_fee` puts '$' in front of an amount whose
  currency is a word or a code ("20 pounds", "20 EUR" become "$20").
- educational worksheet, `labelled_lines`: `identifier` returns "Edition #" plus the number, where the text says
  "edition 123".
- promotional flyer, `labelled_lines`: `price_or_fee` rounds the amount ("$20.00" becomes "$20.0").
- news article: `dateline_location` changes the case of the word it read.

  None of these reaches the tables unchecked. The guard stores a value only where the text at its place, or within 400
  characters of it, states it, and the matching rules decide money with its currency. The vote weighs each program per kind and field by its accuracy
  on the development documents, so a program that gets the currency wrong gets little weight on that field.

**Overfitting to one training document** (harmless, rare to fire on new documents):
- press release, `layout_positions`: the title skip list holds 'oxley holdings' and 'applied materials increases'.
- product catalog: 'Upholstered in a pastel shade of', 'Feather down pillows', 'Spring down cushion', 'manufactured
  from sheet and tube stainless steel'.
- promotional flyer: 'Deakin University', 'zapplication', 'goo.gl', 'ANY expecting or current parent',
  'self-represented litigants'.
- financial report: 'TPS Report'. legislation: 'Panchayati Raj Rules'. policy document: 'MOU between the Parties'.
- registration form: a 'SAR ' currency read from the words before an amount. technical manual: 'encrypt the data on'.
  seo scrape: the misspelled '(egith)' after an edition number.

  The memorization check passed them under the D32 vocabulary rule: none is a training label of one document.

**Private data:** patterns that read addresses or names next to a phone line:
- event program `phone_addr` (place);
- meeting agenda `addr_line` (location, place);
- news article `street_address` (the city only);
- press release `phone_after` (media contact name, authors).

  The mask (`refinery/privacy.py`) replaces emails, phone numbers, street addresses and identity numbers in every
  stored value, so none can be stored. Names are allowed by the schema contract (D27).

**Faults:**
- legal filing, `label_lines`: for 'signed_date' and 'dated_this', `date` unpacks the five words of "23rd day of July,
  2007" into three names. It raises on those candidates every time, and the runner records the error and moves on, so
  it costs that field only.
- Several choosers fall through to `cands[0]` for any field they do not handle (newsletter, event program). That
  returns a value for fields whose patterns were never meant for them, at the vote's weight.
- seo scrape, `header_title`: `edition_version` always adds 'th' ("1th", "2th"). The other two programs pick the right
  ending.

## Decision

No program is removed or edited. Every finding is either stopped downstream (the guard, the mask, the matching rules)
or weighed by the vote on development documents. The programs stay as the agents wrote them, so every score in the
notebook measures the agents' work, not the reviewer's.

## Kinds read

correspondence (3 programs), educational worksheet (2), event program (2), financial report (3), legal filing (2),
legislation (3), meeting agenda (3), meeting minutes (3), news article (3), newsletter (1), policy document (3),
press release (3), product catalog (3), promotional flyer (3), registration form (3), technical manual (3), seo scrape
(3), research article (3). 49 programs in all, read before session B, at 51.6 of the 95 'programs' credits.

- research article: `funding` in `labelled_lines` joins a grant label, its number and the parties after "between" into
  one value. The guard reads each part near its place. Keywords reach 0.96 F1 on the repair documents, the best single
  field of any kind.

## Loop 3's repairs (programs_v2 v3, read Dec 17, 15:10 UTC)

Five kinds changed, each kept change measured on its held-out repair set (the kind's 30 sealed-for-repair pool documents plus its held hard documents), with the Tester in batches of 160 (D51):

| Kind | Program | Held-out score before, after | What changed |
|---|---|---|---|
| research article | header_layout v5 to v7 | 0.047, 0.131 | a month-and-year date line; a stricter title line and a longer stop list; affiliations kept only with an institution word |
| technical manual | layout_top v1 to v3 | 0.085, 0.105 | a title joined over the header's following lines (stopping at a date, version or section word); issuers without organization words skipped; a dd.mm.yyyy date |
| news article | labelled_lines v3 to v4, sentence_patterns v3 to v4, structural_markers v2 to v4 | 0.112, 0.143; 0.067, 0.088; 0.154, 0.185 | bylines limited to a name on its own line; author values with common words or over 40 characters dropped; a "Published on / Source:" issuer line; dates skipped after "born", "died" or "founded" |
| meeting minutes | label_lines v1 to v3, header_layout v2 to v3 | 0.073, 0.078; 0.077, 0.083 | "was absent" and "now present" narratives; a signature with a role; a title built from the minutes line and the body's name |
| promotional flyer | layout_top v1 to v4 | 0.081, 0.084 | title candidates that start with "email", "dear", "re:" and the like skipped; issuer names ending in Hospital, Center, Office, Association or Academy |

- **Nothing harmful:** RE2 patterns only, choosers within the Tester's syntax rules (helper functions, no imports, no loops but over candidates), nothing reaching outside the text.
- **Overfit but harmless:** research article's stop list holds phrases from particular training documents ("purse-seine", "the rfmos may", "advanced phwr", "egu general assembly"), and technical manual skips an issuer containing one product name. Each only removes a candidate that starts with or contains that phrase, so on unseen documents they rarely fire and never add a value. The memorization check (literals of 12 or more characters equal to a label) does not cover stop phrases, and these are not labels.
- **Left unchanged:** newsletter and policy document (no repair gained), and the 11 kinds without a repairable ticket. Session C's gate decides between version 1 and version 2 on the development set (D46).
