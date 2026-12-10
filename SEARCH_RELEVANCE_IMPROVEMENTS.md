# Search Relevance and Evidence Review

**Validation date:** 2026-12-10  
**Corpus:** `data/raw/ag_news_10000.csv` (10,000 documents)  
**Workflow:** existing five-node LangGraph pipeline; local Ollama Llama 3.2 and Nomic embeddings

## Root causes

1. Query Understanding exposed the LLM's intent label directly. The same analytical form could therefore be reported as `investigation`, `informational`, or another model guess. Its output also lacked an explicit, stable representation of topic scope and requested evidence.
2. The stock-market alias group included bare `share(s)` and `stock`. These terms also occur in company buybacks, ownership, and product market-share stories. Because the best synonym score could dominate the lexical component, such stories received high hybrid scores.
3. Semantic-only candidates could pass with high cosine similarity even when no lexical or domain-specific evidence supported the match.
4. Content Analysis could label a topical or domain-mismatched article DIRECT/PARTIAL. The previous broad-scope guard did not cover sport, market-performance, or request-aspect mismatches.
5. Answer Generation asked for exact-source claims but did not strongly encourage evidence from more than one eligible article. Some AG News article text also contains literal backslash sequences such as `as\a`; those could make Ollama's otherwise source-grounded JSON unparsable.
6. The AG News CSV has no publication-date field. Its contents cannot establish that an article is the “latest” development.

## Changes made

- Added deterministic query context and intent normalization for informational, analytical, comparative, and investigative requests. The model's intent remains visible as `model_intent`; the stable `intent` is derived from wording. Query context now carries topic, domain, requested information, explicit concepts, and constraints while preserving the original query.
- Removed ambiguous standalone `share(s)` and `stock` aliases. Stock-market synonym expansion now uses market-related phrases and `stocks`.
- Added conservative article evidence gates for sport, competition scope, requested preparation evidence, equity-market movement with an economic factor, and AI/robotics concepts with development evidence. The gates do not produce fabricated scores or alter the existing lexical/semantic weights.
- Semantic similarity can still add candidates, but cannot establish relevance alone. A semantic-only result now needs a validated contextual signal; otherwise lexical support is required.
- Added post-classification checks so Content Analysis cannot upgrade a mismatched article. When an article is only narrower evidence for a global query, its evidence ceiling is PARTIAL.
- Tightened Content Analysis instructions and surfaced query context in the search page.
- Answer Generation now requests multiple distinct eligible sources when they support separate facts. If the model provides a valid claim but omits other classified evidence, the answer can include additional verbatim excerpts from eligible articles, with their exact IDs and evidence labels.
- Added a narrow JSON repair for invalid backslash escape sequences only. Parsed claims still have to pass the existing allowed-ID, DIRECT/PARTIAL, and exact-source-substring checks.
- Kept all five agents, the LangGraph graph, dashboard sections, original CSVs, and semantic embedding implementation/cache. No dataset or relevance judgment was modified.

## Retrieval comparisons

All scores below are the actual hybrid scores at the dashboard threshold `0.10`. Article texts are reproduced from the active corpus. The existing scoring equation and weights were not changed; eligibility checks determine whether a candidate can be evidence for the request.

### Sports: “How are football teams preparing for international tournaments?”

| Before | Score | After | Score |
|---|---:|---|---:|
| `DOC_00036` — Atlanta Braves preparing for postseason | 0.265035 | `DOC_08638` — England and Germany tune-up games before World Cup qualifiers | 0.145806 |
| `DOC_00150` — NCAA Division I basketball tournament appearances | 0.236335 | — | — |
| `DOC_02939` — American college football coaching appointment | 0.222079 | — | — |
| `DOC_05195` — American college football game | 0.215408 | — | — |
| `DOC_09249` — Czech player quits international football | 0.199221 | — | — |

After filtering, the retrieved article text is:

> **DOC_08638 (0.145806):** England, Germany Win Cup Qualifying Preps (AP) AP - Looking to rebound after poor showings in Euro 2004, England and Germany won tuneup games Wednesday in preparation for qualifiers for the 2006 World Cup.

Content Analysis labeled it PARTIAL because it describes tune-up games for qualifiers, not a complete account of how teams prepare for the international tournaments themselves. The live answer quoted the supported sentence and cited `[DOC_08638]`, then stated that the evidence was partial. It did not use the baseball, basketball, or American-football stories.

### Business: “How are global stock markets responding to economic uncertainty?”

The measured pre-change top five included:

| Before | Score | Why it was a poor match |
|---|---:|---|
| `DOC_09877` — Stocks End Up as Oil Hits Record Over $52 | 0.420620 | Market movement; potentially partial evidence |
| `DOC_00843` — American Stock Exchange officials face civil charges | 0.418228 | Exchange enforcement story, not market response |
| `DOC_03068` — Blue Chip Stocks Fall, Techs Rise | 0.399802 | Company-specific earnings/takeover factors |
| `DOC_02685` — Nokia market share | 0.389203 | Mobile product market share, not equity-market share prices |
| `DOC_08963` — Stocks Open Lower; Intel and oil stocks down | 0.385112 | Market movement, but not by itself evidence about global uncertainty |

The live post-change top five were:

| After | Score | Content Analysis |
|---|---:|---|
| `DOC_09877` — U.S. stocks advance as crude-oil prices rise | 0.420620 | PARTIAL |
| `DOC_03457` — U.S. stocks and bonds rise; oil and dollar fall | 0.333745 | PARTIAL |
| `DOC_06548` — Stocks open lower as oil prices and 3M weigh | 0.316667 | IRRELEVANT |
| `DOC_01752` — Stocks little changed after consumer-confidence drop | 0.311774 | PARTIAL |
| `DOC_06087` — Stocks open higher amid oil-price movement | 0.306549 | PARTIAL |

The exchange-official, Nokia market-share, and HP buyback articles no longer appear in the ranked results. Content Analysis excluded the 3M earnings and other stories that did not sufficiently address the query. The live workflow completed without fallback and generated validated claims from five distinct partial sources:

- `DOC_06087`: stocks opened higher while oil-producer stocks benefited from higher crude prices.
- `DOC_03977`: stock futures pointed higher as crude prices eased.
- Additional verbatim partial evidence from `DOC_09877`, `DOC_03457`, and `DOC_01752`.

The answer explicitly stated that these are partial, U.S.-centered reports and do not establish a global market response. Every generated claim passed exact-source and citation validation. The six remaining partial sources were not all included because Answer Generation is capped at five distinct source IDs.

### Technology: “What are the latest developments in artificial intelligence and robotics?”

Before the incidental “ML” acronym filter, the ranking included `DOC_07196` (score `0.107500`), an essay on legacy web applications that mentions “ML” in a programming-language list. After the filter, only one article passed the requested topic and evidence gates:

> **DOC_07646 (0.197707):** Super search Accoona.com launched in US and China. The article describes Accoona as an artificial-intelligence search technology company and reports its launch.

Content Analysis classified it PARTIAL: it provides an AI-related launch, but no robotics evidence. The answer cited `[DOC_07646]` and retained the PARTIAL label. Since the CSV has no publication date, the system cannot verify that this 2004-era AG News item is actually the latest development; it is explicitly limited as partial evidence.

### World: “International political and economic developments”

The corrected live workflow no longer treats “international” as an international sports-competition constraint. It retrieved political/economic coverage, then Content Analysis retained one DIRECT and four PARTIAL articles:

- `DOC_05609` — proposed international tax scheme at a 55-nation conference: DIRECT.
- `DOC_05625` — court decision about government land seizures for economic development: PARTIAL.
- `DOC_05058` — India–EU strategic partnership: PARTIAL.
- `DOC_03774` — Japan–China political tensions amid economic partnership: PARTIAL.
- `DOC_08625` — Russia–Turkey political and economic relations: PARTIAL.

The generated answer used these exact source statements and document IDs, and stated that the collection is partial rather than a complete account of international developments.

## Evaluation and limitations

- **Precision@5 / Recall@5 for the new example queries:** not reported because no complete, content-verified relevance judgments exist for those exact queries. Existing incomplete judgments were not used as if they were complete.
- **Existing complete “soccer” judgment pool:** the stored pre-change `retrieval_quality.csv` row has Hybrid Precision@5 `0.0000` and Recall@5 `0.0000`. A read-only after-change run retrieved `DOC_09721`, `DOC_09026`, `DOC_04326`, `DOC_06524`, `DOC_00943`; against the unchanged judged IDs `DOC_01002` and `DOC_06536`, after-change Precision@5 and Recall@5 also measured `0.0000`. This is no measured gain on the existing judgment set; the judgments were not edited. The output CSV was not overwritten.
- Threshold and hybrid weights were left unchanged. The review therefore demonstrates improved topical filtering on the supplied examples, but it does not establish a general Precision@5/Recall@5 increase.
- The deterministic evidence cues are intentionally conservative and may miss paraphrased evidence, team-specific names, or less common market indicators. The five-agent Content Analysis remains the broader evidence assessor, with deterministic checks preventing known domain/aspect mismatches from being upgraded.
- AG News is a fixed historical sample without publication timestamps. Current/latest queries cannot be fully satisfied from this corpus; the system marks such evidence PARTIAL instead of asserting recency.
- Live Ollama latency varies. The measured full-workflow agent-duration sums were approximately 58.1 seconds for sports, 37.7 seconds for technology, 157.8 seconds for stock markets, and 140.2 seconds for world affairs. Stock market and world affairs had the longest Content Analysis and answer-generation calls. There is no comparable pre-change wall-clock baseline, so these figures are current timings, not a measured performance regression.

## Validation log

- Full suite: `python -m unittest discover -s tests -v` — **44 tests passed**. The suite includes the original 23 tests, new sports/business/technology/world-context and citation regressions, and dashboard rendering for all six sections.
- Live Ollama workflow: all five agents executed for the sports, technology, stock-market, and world-affairs queries. Query understanding, retrieval, ranking, analysis, and answer-generation statuses completed without workflow errors in the final verified stock and technology runs; the earlier stock attempt exposed malformed JSON from a literal source backslash, which was repaired and revalidated. The final stock run completed with status `completed`, not fallback.
- Cache and stability: `search_engine/semantic_search.py` and the persistent embedding cache were not modified. Existing semantic-cache reuse, invalid-cache rejection, and resumable-batch tests passed.
- Dataset and judgments: `data/raw/ag_news_200.csv`, `data/raw/ag_news_10000.csv`, `evaluation/relevance_judgments.py`, and `evaluation/retrieval_quality.csv` were not modified.
- No Git commit or push was made.
