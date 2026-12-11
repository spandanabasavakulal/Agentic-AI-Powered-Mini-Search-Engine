# Agentic AI-Powered Mini Search Engine

### An Intelligent Multi-Agent News Retrieval, Ranking, and Evidence-Grounded Answer Generation System

<p align="center">
  <strong>Information Retrieval · Agentic AI · Natural Language Processing · Semantic Search</strong>
</p>

---

## 1. Project Overview

The **Agentic AI-Powered Mini Search Engine** is an intelligent news retrieval and analysis application. It retrieves relevant news articles, ranks search results, analyzes supporting evidence, and generates answers grounded in the retrieved documents.

The system combines traditional Information Retrieval (IR) techniques with AI-based language and embedding models. Its retrieval pipeline includes an inverted index, TF-IDF, semantic embeddings, and hybrid ranking. A five-agent workflow, orchestrated using LangGraph, coordinates query understanding, retrieval, ranking, evidence analysis, and answer generation.

The application uses a balanced sample of **10,000 records** from the AG News dataset, covering four categories:

- World
- Sports
- Business
- Sci/Tech

The application supports two inference providers:

- **Ollama** for local model inference.
- **Google Gemini** for API-based inference, including Streamlit Community Cloud deployment.

The selected provider is controlled by `LLM_PROVIDER`. The same application codebase supports both configurations.

## 2. Live Deployment

**Application:** [Agentic AI-Powered Mini Search Engine](https://agentic-ai-powered-mini-search-engine-fpshwyktg8erij83yzb78h.streamlit.app/)

The application is hosted on **Streamlit Community Cloud**. Cloud inference requires the Gemini provider and a valid API key configured in the app's Streamlit Secrets. A deployment URL being available does not by itself guarantee that every model-backed feature is currently operational; live inference depends on valid credentials, model availability, and API quotas.

## 3. Problem Statement

Traditional keyword-based search engines primarily depend on matching words in a user's query with words in documents. This can create several challenges:

1. **Vocabulary mismatch:** Relevant articles may express an idea using different words from those in the query.
2. **Limited semantic understanding:** Keyword matching alone may not capture the meaning or context of a query.
3. **Ranking limitations:** Documents containing query terms are not necessarily the most relevant results.
4. **Unsupported answers:** A language model may generate statements that are not supported by retrieved documents.
5. **Limited evidence transparency:** Users may not be able to identify which source documents support an answer.

This project addresses these challenges by combining lexical retrieval, semantic retrieval, hybrid ranking, evidence classification, and citation validation in a coordinated multi-agent workflow.

## 4. Project Objectives

- Build a news search engine using a 10,000-record AG News corpus.
- Implement an inverted index for keyword retrieval.
- Implement TF-IDF-based document scoring.
- Support semantic retrieval using dense document and query embeddings.
- Combine lexical and semantic signals through hybrid ranking.
- Build five specialized agents orchestrated with LangGraph.
- Analyze retrieved articles and classify their evidence.
- Generate answers grounded in retrieved article content.
- Validate generated claims against cited source documents.
- Provide an interactive Streamlit dashboard.
- Evaluate retrieval quality and system performance using measurable metrics.

## 5. Key Features

### 5.1 Natural-Language News Search
Accepts user queries and processes them through the multi-agent workflow.

### 5.2 Multiple Retrieval Methods
Supports:
- Inverted-index keyword retrieval
- TF-IDF retrieval
- Semantic retrieval
- Hybrid ranking

### 5.3 Five-Agent Workflow
Uses five specialized agents for query understanding, document retrieval, ranking, content analysis, and answer generation.

### 5.4 Evidence Classification
Retrieved articles can be classified as:
- `DIRECT`
- `PARTIAL`
- `IRRELEVANT`
- Unclassified

### 5.5 Evidence-Grounded Answer Generation
The answer-generation stage attaches citations to factual claims. The validation logic checks cited document identifiers and whether a claim matches a sentence in an eligible source article. Invalid or unsupported model output can fall back to source excerpts.

### 5.6 Semantic Embedding Cache
The application supports persistent embedding caching and cache validation using model and document information. Cache availability and persistence depend on the runtime environment; local cache files are not committed to Git.

### 5.7 Interactive Dashboard
The Streamlit application provides six main sections:
1. AI News Search
2. Dataset Analysis
3. Search Analytics
4. Retrieval Evaluation
5. Agent Monitoring
6. Dataset Explorer

### 5.8 Human Relevance Annotation
The evaluation interface supports manual review of candidate articles, relevance grading, reviewer notes, and annotation progress tracking.

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| LangGraph | Multi-agent workflow orchestration |
| Ollama | Local model serving |
| Llama 3.2 | Local chat model |
| Nomic Embed Text | Local semantic embedding model |
| Google Gemini API | Cloud/API-based chat and embedding inference |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical computation |
| Scikit-learn | TF-IDF and similarity calculations |
| NLTK | Natural language processing utilities |
| Plotly | Dashboard visualizations |

### Provider configuration

Set `LLM_PROVIDER` to select the inference provider:

| Environment | `LLM_PROVIDER` | Credentials |
|---|---|---|
| Local Ollama | `ollama` | No Gemini key required |
| Gemini API / Streamlit Cloud | `gemini` | `GEMINI_API_KEY` required |

The provider implementation routes model-backed chat and embedding requests through the selected provider. In Gemini mode, the application should not need to call a local Ollama endpoint.

## 7. Dataset Description

### AG News

The application uses a balanced 10,000-record sample from the [AG News dataset on Hugging Face](https://huggingface.co/datasets/fancyzhx/ag_news).

| Category | Records |
|---|---:|
| World | 2,500 |
| Sports | 2,500 |
| Business | 2,500 |
| Sci/Tech | 2,500 |
| **Total** | **10,000** |

The application reads:

```text
data/raw/ag_news_10000.csv
```

The CSV contains:

| Column | Description |
|---|---|
| `document_id` | Unique document identifier |
| `text` | News article text |
| `category` | News category |
| `label` | Original numerical category label |

The original 200-record dataset is also preserved in the repository but is not the dataset used by the application. The application reads the 10,000-record CSV directly.

## 8. System Architecture

The system follows a sequential multi-agent architecture. LangGraph maintains shared workflow state between the agents.

```mermaid
flowchart TD
    A[User Query] --> B[Streamlit Interface]
    B --> C[LangGraph Workflow]
    C --> D[1. Query Understanding Agent]
    D --> E[2. Document Retrieval Agent]
    E --> F[3. Ranking Agent]
    F --> G[4. Content Analysis Agent]
    G --> H[5. Answer Generation Agent]
    H --> I[Citation Validation]
    I --> J[Final Answer with Sources]
    J --> B

    E --> K[Inverted Index]
    F --> L[TF-IDF Retrieval]
    F --> M[Semantic Retrieval]

    N[Selected Inference Provider] --> D
    N --> G
    N --> H
    N --> M
    O[Ollama or Gemini] --- N
```

### Workflow

1. The user submits a natural-language query through Streamlit.
2. The Query Understanding Agent identifies the query intent, topic, and relevant terms.
3. The Document Retrieval Agent retrieves candidate articles using the inverted index.
4. The Ranking Agent calculates relevance scores using available lexical and semantic signals.
5. The Content Analysis Agent evaluates whether retrieved articles support the query.
6. The Answer Generation Agent prepares an answer using the analyzed evidence.
7. Citation validation checks the generated claims against eligible source articles.
8. The application displays the answer, citations, ranked articles, and agent diagnostics.

## 9. Five-Agent Architecture

### Agent 1: Query Understanding Agent

**Purpose:** Interpret the user's query before retrieval.

Responsibilities:
- Process the natural-language query.
- Identify query intent and topic.
- Extract relevant keywords.
- Identify controlled synonyms and aliases.
- Prepare structured query information for later stages.

### Agent 2: Document Retrieval Agent

**Purpose:** Retrieve candidate news articles.

Responsibilities:
- Process the original query and prepared terms.
- Search the inverted index.
- Identify matching document IDs.
- Support OR and AND keyword matching.
- Pass candidate documents to the Ranking Agent.

Keyword retrieval is deterministic and does not require an LLM call.

### Agent 3: Ranking Agent

**Purpose:** Score and rank candidate articles.

Responsibilities:
- Calculate original-query TF-IDF scores.
- Calculate controlled-synonym TF-IDF scores.
- Incorporate semantic similarity when available.
- Combine available relevance signals.
- Apply the configured relevance threshold.
- Remove duplicate document IDs.
- Return ranked articles and their scores.

A displayed ranking score is a ranking value; it should not be interpreted as a probability.

### Agent 4: Content Analysis Agent

**Purpose:** Assess whether retrieved articles provide evidence relevant to the query.

Responsibilities:
- Examine ranked article content.
- Identify relevant evidence.
- Classify articles as `DIRECT`, `PARTIAL`, `IRRELEVANT`, or unclassified.
- Preserve source text for evidence inspection.
- Pass eligible evidence to the Answer Generation Agent.

### Agent 5: Answer Generation Agent

**Purpose:** Generate an answer supported by retrieved evidence.

Responsibilities:
- Process the query and analyzed evidence.
- Generate structured answer claims.
- Attach citations to claims.
- Validate cited document identifiers.
- Check whether claims match sentences in cited articles.
- Reject invalid or unsupported claims.
- Use source excerpts as a fallback when validation fails.

The validation rules require an accepted factual claim to cite an eligible document classified as `DIRECT` or `PARTIAL` and to match a sentence in that article.

## 10. Information Retrieval Methodology

The search engine combines lexical and semantic retrieval methods.

### 10.1 Inverted Index

An inverted index maps normalized terms to the documents that contain them.

Example:

```text
Query: artificial intelligence

artificial     -> DOC_00125, DOC_00421
intelligence   -> DOC_00125, DOC_00812
```

This structure identifies candidate documents without scanning every article for every query term.

Supported matching modes:
- **OR:** Retrieves documents containing at least one query term.
- **AND:** Retrieves documents containing all query terms.

### 10.2 TF-IDF Retrieval

TF-IDF stands for Term Frequency–Inverse Document Frequency. It estimates the importance of a term in a document relative to the document collection.

The system compares query and document vectors using cosine similarity:

\[
\operatorname{cosine\ similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

A higher cosine similarity indicates greater similarity between the vectors. It is not, by itself, a calibrated probability of relevance.

### 10.3 Semantic Retrieval

Semantic retrieval represents queries and documents as dense numerical vectors. It can retrieve articles whose wording differs from the wording of the query but whose meaning is related.

The local Ollama configuration uses:

```text
nomic-embed-text:latest
```

The documented Ollama embedding endpoint is:

```text
/api/embed
```

The local embedding workflow uses:
- `search_document:` for article text.
- `search_query:` for search queries.

The embedding dimension is configured as 768 in the current implementation. The Gemini provider uses its configured embedding model and requests 768 dimensions, as implemented by the provider client.

### 10.4 Hybrid Retrieval

Hybrid ranking combines available lexical and semantic signals, including:
- Original-query lexical relevance.
- Controlled-synonym TF-IDF relevance.
- Semantic similarity, when enabled and available.
- Concept coverage.

Original-query matching is treated as the primary lexical signal, while controlled synonym scores are discounted. The configured relevance threshold determines which candidates are retained.

If semantic scoring is unavailable, the application can fall back to lexical ranking and report the relevant diagnostic.

## 11. Semantic Embedding Cache

Generating embeddings for the complete 10,000-article corpus can require significant time and API resources.

The semantic indexing implementation supports:
- Batch embedding generation.
- Resumable checkpoints.
- Cache fingerprint validation.
- Detection of changes in model information and document content.
- Reuse of previously generated embeddings when a valid cache is available.

The cache is stored under:

```text
data/cache/
```

Generated cache files are excluded from Git. Cache persistence on a hosted platform depends on that platform's filesystem and storage behavior; do not assume a local cache is automatically available in a cloud deployment.

**Gemini usage note:** The first semantic indexing run may submit embedding requests for the corpus. This can consume substantial API quota and take time. For an initial cloud smoke test, use lexical retrieval first if the application allows semantic retrieval to be disabled.

Gemini embedding calls are batched (up to 100 texts per request) and paced at 90 requests per minute by default, below a 100 RPM quota. Override the pacing with `GEMINI_EMBEDDING_RPM` if your account has a different limit. Document vectors are stored in `data/cache/` with a provider/model/content fingerprint and reused across sessions and reruns when that runtime storage remains available. Transient 429 responses receive at most two exponential-backoff retries; `RESOURCE_EXHAUSTED` opens a process-level circuit breaker and semantic ranking falls back to TF-IDF until the app process restarts.

## 12. Streamlit Dashboard

The application contains six main sections.

### 12.1 AI News Search
- Enter natural-language queries.
- Execute the multi-agent workflow.
- View ranked articles and relevance scores.
- Inspect evidence classifications.
- Read generated answers and citations.

### 12.2 Dataset Analysis
- View total document count.
- Explore category distribution and proportions.
- Inspect article-length statistics.
- Explore word-frequency information.

### 12.3 Search Analytics
- View keyword and TF-IDF benchmark measurements.
- Inspect current-session workflow timings.

### 12.4 Retrieval Evaluation
- View retrieval metrics where complete relevance judgments are available.
- Review candidate documents.
- Assign relevance grades.
- Add reviewer notes.
- Track annotation progress.

Metrics include Precision@5, Recall@5, F1@5, and nDCG@5.

### 12.5 Agent Monitoring
- Inspect agent execution status.
- View agent execution times.
- Review workflow errors.
- Inspect safe input/output diagnostics.

### 12.6 Dataset Explorer
- Browse the news dataset.
- Search article content.
- Filter by category.
- Inspect individual articles, document IDs, and text.

## 13. Project Directory Structure

The following is a high-level view of the main project modules. Some supporting files may differ as the project evolves.

```text
Agentic AI-Powered Mini Search Engine/
├── agents/
│   ├── query_understanding_agent.py
│   ├── document_retrieval_agent.py
│   ├── ranking_agent.py
│   ├── content_analysis_agent.py
│   ├── answer_generation_agent.py
│   ├── ollama_client.py
│   └── provider_config.py
├── dashboard/
│   ├── sections.py
│   └── annotation.py
├── data/
│   ├── raw/
│   │   ├── ag_news_200.csv
│   │   └── ag_news_10000.csv
│   └── cache/
├── evaluation/
│   ├── benchmark/
│   ├── annotation_workflow.py
│   ├── benchmark_metrics.py
│   ├── retrieval_metrics.py
│   └── other evaluation modules
├── search_engine/
│   └── semantic_search.py
├── workflow/
│   └── LangGraph workflow modules
├── tests/
│   └── automated test modules
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 14. Installation and Setup

### Prerequisites

- A Python version compatible with the packages in `requirements.txt`.
- Git.
- Ollama, if using local inference.
- A Gemini API key, if using Gemini inference.
- Visual Studio Code (recommended).

### Step 1: Clone the repository

```powershell
git clone https://github.com/spandanabasavakulal/Agentic-AI-Powered-Mini-Search-Engine.git
cd "Agentic AI-Powered Mini Search Engine"
```

If the repository's cloned directory has a different name, change into that directory instead.

### Step 2: Create a virtual environment

```powershell
python -m venv .venv
```

### Step 3: Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Choose an inference provider

#### Option A: Local Ollama

Install Ollama, then download the required models:

```powershell
ollama pull llama3.2:latest
ollama pull nomic-embed-text:latest
```

Set the provider for the current PowerShell session:

```powershell
$env:LLM_PROVIDER = "ollama"
```

Verify that Ollama is available:

```powershell
Invoke-RestMethod -Uri "http://localhost:11434/api/tags"
```

Keep Ollama running while using model-backed functionality locally.

#### Option B: Google Gemini

Create an API key in [Google AI Studio](https://aistudio.google.com/).

For local PowerShell development, set the variables in the current session:

```powershell
$env:LLM_PROVIDER = "gemini"
$env:GEMINI_API_KEY = "your-secret-key"
```

Do not commit API keys to Git or place them in source files.

For Streamlit Community Cloud, open the app's **Settings → Secrets** and add:

```toml
LLM_PROVIDER = "gemini"
GEMINI_API_KEY = "your-secret-key"
```

Use the actual key only in the secret manager. Never publish it in the repository, README, screenshots, or chat messages.

The implementation supports optional model overrides through `GEMINI_MODEL` and `GEMINI_EMBEDDING_MODEL`. Check `agents/provider_config.py` for the exact defaults in the version you deploy.

Gemini model access, free-tier availability, quotas, and rate limits depend on the account, model, and region and can change. Consult the official [Gemini API rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) and [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) documentation.

### Step 6: Run the application

From the project root:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## 15. Testing and Validation

Run the automated test suite from the project root:

```powershell
python -m pytest -q
```

**Latest test result reported for this project:** 72 tests passed, with 18 subtests passed.

The provider-support tests use mocked Gemini calls. Passing the automated suite verifies the tested code paths; it does not prove that a live Gemini API request, cloud deployment, or full-corpus embedding run will succeed. Those require separate runtime checks with valid credentials and available quota.

Other evaluation commands documented in the project include:

```powershell
python -m evaluation.compare_search
python -m evaluation.retrieval_metrics
python -m evaluation.threshold_sweep
python -m evaluation.inspect_retrieval --threshold 0.12
```

Run a command only if the corresponding module exists in your checked-out repository.

## 16. Experimental Results

### 16.1 Retrieval Quality Evaluation

The expanded benchmark was prepared with 20 queries across the four news categories. It contains 506 unique query-document candidate records generated using keyword, TF-IDF, semantic, and hybrid retrieval.

Human relevance grades are:
- `0` — Irrelevant
- `1` — Partially relevant
- `2` — Highly relevant

At the time of the documented evaluation, only one query had a complete human-verified relevance-judgment pool. The following results therefore describe that earlier complete soccer evaluation pool only; they are not an aggregate comparison across the 20-query benchmark.

| Retrieval method | Precision@5 | Recall@5 | F1@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Keyword | 0.2000 | 0.5000 | 0.2857 | 0.3066 |
| TF-IDF | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Semantic-only | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Hybrid | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

These values must not be interpreted as a general ranking of retrieval methods. The remaining benchmark queries require complete human relevance judgments before aggregate comparisons can be reported.

### 16.2 Search Performance

Previously measured average latency over five benchmark queries:

| Retrieval method | Average latency |
|---|---:|
| Keyword search | 1.24 ms |
| TF-IDF search | 12.83 ms |

### 16.3 Semantic Search Performance

Previously measured on the validation machine:

| Measurement | Result |
|---|---:|
| Full semantic index build | Approximately 1,188 seconds |
| Embedding cache load and first query | Approximately 2.4 seconds |
| New query embedding | Approximately 2.2 seconds |
| Repeated query embedding in the same process | Approximately 0.10 seconds |
| Warm hybrid ranking query | 2.64 seconds |

These measurements depend on the hardware, provider, network, cache state, and model configuration. They should not be treated as expected cloud performance.

### 16.4 Complete Workflow Performance

The previously measured complete five-agent workflow took **120.43 seconds** in the local validation environment, including local LLM inference and multi-agent processing.

### 16.5 Memory Usage

Previously measured on the validation machine:

| Component | Memory usage |
|---|---:|
| 10K DataFrame | 2.71 MiB |
| Float32 embedding matrix | 29.3 MiB |
| Sparse TF-IDF matrix | 2.48 MiB |
| Python process peak working set | 398 MiB |

These are environment-specific measurements.

### 16.6 Human Relevance Annotation Progress

The recorded annotation status at the time of the evaluation was:

| Measurement | Result |
|---|---:|
| Benchmark queries prepared | 20 |
| Candidate query-document records | 506 |
| Fully judged queries | 1 |
| Remaining queries | 19 |
| Completed relevance judgments | 21 |

Update these figures when additional human judgments are completed.

## 17. Relevance Judgment Validation

The evaluation process preserves the original relevance judgments and records uncertain mappings separately.

The documented review found:
- Eight defensible mappings to five-digit document IDs.
- Nineteen unresolved judgments.
- Candidate matches and text-similarity values retained in a crosswalk for review.
- Uncertain matches excluded from evaluation metrics.

The crosswalk is discovery evidence, not verified ground truth. Only complete relevance pools are included in the reported retrieval metrics.

## 18. Limitations

1. **Limited relevance ground truth:** The documented evaluation has only one complete query-level relevance pool.
2. **Retrieval generalization:** The current evaluation is insufficient to establish which retrieval method performs best across all query types.
3. **Evidence classification:** Model-generated classifications may contain errors and require broader human validation.
4. **Workflow latency:** The measured local five-agent workflow took approximately 120 seconds.
5. **Cold semantic indexing:** The local validation run required approximately 19.8 minutes to generate embeddings for 10,000 documents.
6. **Fixed dataset:** The application uses a fixed AG News sample rather than crawling live news websites.
7. **API constraints:** Gemini usage is subject to model availability, rate limits, quotas, and network connectivity.
8. **Hosted cache persistence:** Generated local cache files may not persist across hosted application restarts unless persistent storage is configured.

These limitations are documented to distinguish measured behavior from assumptions and future work.

## 19. Future Enhancements

- Complete and independently validate the remaining relevance judgments.
- Expand retrieval evaluation to more query types.
- Optimize model inference and workflow latency.
- Improve semantic indexing and query embedding performance.
- Explore a dedicated vector database or vector index.
- Add load and concurrency testing.
- Introduce a reproducible dependency lock file.
- Add continuous integration testing.
- Expand the dataset beyond the current AG News sample.
- Evaluate evidence-classification accuracy using human-reviewed labels.

These are proposed enhancements, not claims about currently implemented functionality.

## 20. Applications

The techniques demonstrated in this project may be applied to:
- News article retrieval.
- Research document search.
- Knowledge-base search.
- Document analysis systems.
- Evidence-grounded question answering.
- AI-powered information retrieval applications.

The current implementation is specifically designed and evaluated using the AG News dataset.

## 21. Learning Outcomes

This project demonstrates practical implementation of:
- Information Retrieval systems.
- Inverted-index construction.
- TF-IDF vectorization.
- Cosine similarity.
- Semantic embeddings.
- Hybrid retrieval and ranking.
- Multi-agent AI architecture.
- LangGraph orchestration.
- Local and API-based LLM integration.
- Evidence classification.
- Citation validation.
- Streamlit application development.
- Retrieval evaluation and performance measurement.

## 22. Conclusion

The **Agentic AI-Powered Mini Search Engine** demonstrates how traditional Information Retrieval techniques can be combined with semantic search, language models, and multi-agent orchestration.

By integrating keyword retrieval, TF-IDF, semantic embeddings, hybrid ranking, evidence analysis, and citation validation, the system provides an experimental platform for intelligent news retrieval and evidence-grounded question answering.

The project emphasizes evaluation transparency: retrieval-quality claims are limited to the available content-verified ground truth, and known performance and deployment limitations are documented.

## 23. Project Information

- **Project:** Agentic AI-Powered Mini Search Engine
- **Domain:** Artificial Intelligence and Machine Learning
- **Core areas:** Information Retrieval, NLP, Semantic Search, Agentic AI
- **Implementation:** Python, Streamlit, LangGraph, Ollama, and Google Gemini API
- **Dataset:** AG News
- **GitHub repository:** [Agentic AI-Powered Mini Search Engine](https://github.com/spandanabasavakulal/Agentic-AI-Powered-Mini-Search-Engine)
- **Live application:** [Streamlit Community Cloud](https://agentic-ai-powered-mini-search-engine-fpshwyktg8erij83yzb78h.streamlit.app/)

---

*This README describes the documented implementation and previously reported experimental results. Provider-specific behavior, test results, deployment status, and evaluation progress should be updated whenever the implementation changes.*
