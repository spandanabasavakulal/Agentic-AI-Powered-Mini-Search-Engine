# Agentic AI-Powered Mini Search Engine

### An Intelligent Multi-Agent News Retrieval, Ranking and Evidence-Grounded Answer Generation System

<p align="center">
  <strong>AI-Powered Information Retrieval | Agentic AI | Natural Language Processing | Semantic Search</strong>
</p>

---

## 1. Project Overview

The **Agentic AI-Powered Mini Search Engine** is an intelligent news retrieval and analysis application designed to retrieve relevant news articles, rank search results, analyze supporting evidence, and generate answers grounded in the retrieved documents.

The system uses a combination of traditional Information Retrieval (IR) techniques and modern AI technologies. Instead of depending on keyword matching alone, it integrates an inverted index, TF-IDF, semantic embeddings, hybrid ranking, and a multi-agent architecture orchestrated using LangGraph.

The application operates on a balanced dataset containing 10,000 news records from the AG News dataset, covering four categories:

- World
- Sports
- Business
- Sci/Tech

Five specialized agents collaborate to process a user's query, retrieve relevant articles, evaluate evidence, and generate source-grounded answers.

The application supports local Ollama inference and Google Gemini inference through one provider setting. Ollama remains the default for local development; Streamlit Community Cloud can use Gemini through Streamlit Secrets.

## Dual LLM provider configuration

Set `LLM_PROVIDER` to `ollama` (default) or `gemini`. Chat and semantic embedding requests use that same provider, so Gemini mode never calls a local Ollama endpoint. All five agents continue to use the existing shared chat-client interface.

### Local Ollama

Install and start Ollama, then pull `llama3.2:latest` and `nomic-embed-text:latest` as described below. The default configuration requires no API credentials. To be explicit, set `LLM_PROVIDER=ollama` in your environment.

### Gemini locally or on Streamlit Community Cloud

Install dependencies from `requirements.txt`, create a Gemini API key in Google AI Studio, and configure these Streamlit Cloud app secrets under **Settings → Secrets**:

```toml
GEMINI_API_KEY = "your-secret-key"
LLM_PROVIDER = "gemini"
```

The same values may be set as environment variables for local Gemini development. Optional model overrides are `GEMINI_MODEL` (default `gemini-3.5-flash-lite`) and `GEMINI_EMBEDDING_MODEL` (default `gemini-embedding-001`). The embedding client requests 768 dimensions for both retrieval queries and documents. The first semantic search must embed the 10,000-document corpus; that work is batched and checkpointed, but it can consume substantial API quota and take time. Turn off semantic retrieval in the sidebar to use lexical retrieval only.

Deploy by connecting this repository in Streamlit Community Cloud, setting `app.py` as the main file, and adding the secrets above. The selected provider is shown in the sidebar. Missing Gemini credentials are reported in the UI and agent calls use the existing safe fallback behavior.

Gemini free-tier availability, model access, per-minute request/token limits, and daily quotas vary by model, account, and region and can change. Check the current [Gemini API rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) and [pricing and free-tier details](https://ai.google.dev/gemini-api/docs/pricing) before indexing the full corpus or deploying for multiple users. Rate limits and API errors are surfaced through the existing agent and semantic fallback diagnostics.

## 🚀 Live Deployment

**Try the application here:**

[Agentic AI-Powered Mini Search Engine](https://agentic-ai-powered-mini-search-engine-fpshwyktg8erij83yzb78h.streamlit.app/)

The project is deployed using **Streamlit Community Cloud**.

### Access the Application
Click the live deployment link above to explore the AI-powered mini search engine, interact with its five agents, and explore the dashboard.

## 2. Problem Statement

Traditional keyword-based search engines primarily depend on matching words in a user's query with words present in documents.

This creates several challenges:

1. **Vocabulary mismatch:** A relevant article may not contain the exact words used in the search query.
2. **Limited semantic understanding:** Keyword matching does not fully capture the meaning or context of a query.
3. **Ranking limitations:** Matching documents are not necessarily ranked according to their actual relevance.
4. **Unsupported answers:** Language models can generate statements that are not sufficiently supported by retrieved documents.
5. **Lack of evidence transparency:** Users may not know which articles support a generated answer.

This project addresses these challenges by combining lexical retrieval, semantic retrieval, intelligent ranking, evidence classification, and citation validation within a coordinated multi-agent workflow.

## 3. Project Objectives

The primary objectives are:

- Develop a news search engine using a 10,000-record AG News corpus.
- Implement an inverted index for efficient keyword retrieval.
- Implement TF-IDF-based document ranking.
- Integrate semantic search using locally generated document embeddings.
- Develop a hybrid retrieval and ranking mechanism.
- Build five specialized AI agents using LangGraph.
- Analyze retrieved articles and classify their evidence.
- Generate answers grounded in retrieved article content.
- Validate generated claims against cited source documents.
- Develop an interactive Streamlit dashboard.
- Evaluate retrieval quality and system performance using measurable metrics.

## 4. Key Features

### 4.1 Intelligent News Search
Accepts natural-language queries and processes them through the five-agent workflow.

### 4.2 Multiple Retrieval Techniques
Supports:
- Inverted-index keyword retrieval
- TF-IDF retrieval
- Semantic retrieval
- Hybrid ranking

### 4.3 Multi-Agent Architecture
Uses five specialized agents, each responsible for a different stage of the search and answer-generation process.

### 4.4 Semantic Search
Uses Nomic Embed Text through Ollama to generate 768-dimensional document embeddings.

### 4.5 Evidence Classification
Classifies retrieved articles into:
- DIRECT
- PARTIAL
- IRRELEVANT
- Unclassified

### 4.6 Grounded Answer Generation
Generated factual claims must match exact sentences from eligible cited articles. Invalid or unsupported model output falls back to source excerpts.

### 4.7 Persistent Semantic Cache
Stores document embeddings locally and validates the cache using a fingerprint containing model information and document content.

### 4.8 Interactive Dashboard
Provides six sections for search, dataset exploration, analytics, evaluation, and agent monitoring.

### 4.9 Human Relevance Annotation
Provides an interactive interface for manually evaluating retrieved articles.

- Review candidate articles query by query.
- Assign relevance grades:
  - 0 – Irrelevant
  - 1 – Partially relevant
  - 2 – Highly relevant
- Add reviewer notes.
- Save annotations persistently.
- Track annotation progress across benchmark queries.

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| LangGraph | Multi-agent workflow orchestration |
| Ollama | Local model serving and REST API |
| Llama 3.2 | Query understanding, content analysis and answer generation |
| Nomic Embed Text | Semantic embedding generation |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical computation |
| Scikit-learn | TF-IDF and similarity calculations |
| NLTK | Natural language processing utilities |
| Plotly | Dashboard visualizations |

### Why these technologies?

**Python:** Provides the primary implementation environment and access to the required AI/ML libraries.

**Streamlit:** Enables development of an interactive application without requiring a separate frontend framework.

**LangGraph:** Coordinates the five agents through a shared workflow state.

**Ollama:** Makes it possible to run language and embedding models locally.

**Scikit-learn:** Provides the TF-IDF vectorization and similarity functionality used in retrieval.

## 6. Dataset Description

### AG News Dataset

The project uses a balanced 10,000-record sample from the AG News dataset.

Dataset source:

https://huggingface.co/datasets/fancyzhx/ag_news

### Dataset distribution

| Category | Number of records |
|---|---:|
| World | 2,500 |
| Sports | 2,500 |
| Business | 2,500 |
| Sci/Tech | 2,500 |
| **Total** | **10,000** |

### Dataset structure

The application reads:

`data/raw/ag_news_10000.csv`

The CSV contains the following columns:

| Column | Description |
|---|---|
| document_id | Unique five-digit document identifier |
| text | News article text |
| category | News category |
| label | Original numerical category label |

### Dataset characteristics

- Total records: 10,000
- Unique document IDs: 10,000
- Categories: 4
- Records per category: 2,500
- Balanced category distribution

The original 200-record dataset is also preserved in the repository but is not used by the application.

The application reads the 10,000-record CSV directly without modifying the original dataset.

## 7. System Architecture

The system follows a sequential multi-agent architecture in which each agent performs a specialized task.

### High-level architecture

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
    I --> J[Final Grounded Answer]
    J --> B

    E --> K[Inverted Index]
    F --> L[TF-IDF Retrieval]
    F --> M[Semantic Retrieval]

    M --> N[Ollama Nomic Embed Text]
    D --> O[Ollama Llama 3.2]
    G --> O
    H --> O
```

### Workflow explanation

1. The user enters a natural-language search query.
2. The Query Understanding Agent identifies the query intent and topic.
3. The Document Retrieval Agent retrieves keyword-based candidate articles.
4. The Ranking Agent calculates retrieval scores and ranks candidate documents.
5. The Content Analysis Agent evaluates the retrieved evidence.
6. The Answer Generation Agent generates a source-grounded response.
7. Citation validation checks whether generated claims match eligible article sentences.
8. The final answer and supporting sources are displayed in Streamlit.

LangGraph maintains shared state between agents, including the query, retrieved document IDs, ranked documents, analysis results, generated answer, errors, and agent telemetry.

## 8. Five-Agent Architecture

### Agent 1: Query Understanding Agent

**Purpose:** Understand the user's search query before retrieval.

Responsibilities:
- Process the natural-language query.
- Identify the query intent and topic.
- Extract relevant keywords.
- Identify controlled synonyms and aliases.
- Prepare structured query information for subsequent agents.

Technology: Ollama Llama 3.2.

The system retains free-form expansion for transparency, while only controlled aliases are passed into retrieval.

### Agent 2: Document Retrieval Agent

**Purpose:** Retrieve candidate news articles from the dataset.

Responsibilities:
- Process the original query.
- Search the inverted index.
- Identify matching document IDs.
- Support OR and AND keyword matching.
- Pass retrieved candidates to the Ranking Agent.

Retrieval is deterministic and does not require an LLM call.

Technology: Python and inverted-index data structures.

### Agent 3: Ranking Agent

**Purpose:** Calculate relevance scores and rank retrieved articles.

Responsibilities:
- Calculate original-query TF-IDF scores.
- Calculate controlled-synonym TF-IDF scores.
- Incorporate semantic similarity scores when available.
- Combine lexical and semantic signals.
- Apply the configured minimum relevance threshold.
- Remove duplicate document IDs.
- Return ranked articles with their scores.

The displayed ranking score is a ranking value, not a probability.

Technology:
- Scikit-learn
- TF-IDF
- Cosine similarity
- Ollama Nomic Embed Text

### Agent 4: Content Analysis Agent

**Purpose:** Evaluate whether retrieved articles support the user's query.

Responsibilities:
- Examine ranked article content.
- Identify relevant evidence.
- Classify articles as DIRECT, PARTIAL, IRRELEVANT, or unclassified.
- Preserve source text for evidence inspection.
- Pass eligible evidence to the Answer Generation Agent.

The application presents source text copied verbatim from eligible articles rather than treating free-form model summaries as article evidence.

Technology: Ollama Llama 3.2.

### Agent 5: Answer Generation Agent

**Purpose:** Generate a final response supported by retrieved evidence.

Responsibilities:
- Process the user's query and analyzed evidence.
- Generate structured answer claims.
- Attach citations to claims.
- Validate document identifiers.
- Check whether each claim matches a sentence in its cited article.
- Reject invalid or unsupported claims.
- Fall back to verbatim source excerpts when validation fails.

Each accepted factual claim must:
1. Cite exactly one eligible document.
2. Refer to a document classified DIRECT or PARTIAL.
3. Match a verbatim sentence in that article.

Technology: Ollama Llama 3.2 and citation-validation logic.

## 9. Information Retrieval Methodology

The project combines lexical and semantic retrieval approaches.

### 9.1 Inverted Index

An inverted index maps normalized terms to the documents containing those terms.

Example:

```text
Query: artificial intelligence

artificial  -> DOC_00125, DOC_00421
intelligence -> DOC_00125, DOC_00812
```

The search engine uses the index to identify candidate documents without scanning every article for every keyword.

Supported matching modes:
- OR matching: retrieves documents containing at least one query term.
- AND matching: retrieves documents containing all query terms.

### 9.2 TF-IDF Retrieval

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It measures the importance of a term in a document relative to the entire document collection.

Term Frequency measures how frequently a term occurs in a document.

Inverse Document Frequency reduces the influence of terms that appear across many documents.

The system uses cosine similarity to compare query and document vectors.

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Higher similarity indicates a closer match in the TF-IDF vector space.

### 9.3 Semantic Retrieval

Keyword-based retrieval can miss articles that express the same idea using different words.

Semantic retrieval addresses this vocabulary mismatch by representing documents and queries as dense numerical vectors.

The project uses:

`nomic-embed-text:latest`

The Ollama embedding endpoint is:

`/api/embed`

The system uses the prefixes:

- `search_document:` for article embeddings.
- `search_query:` for query embeddings.

Each embedding contains 768 dimensions.

Cosine similarity is used to compare query and document embeddings.

### 9.4 Hybrid Retrieval

Hybrid retrieval combines lexical and semantic signals to rank documents.

The implementation considers:
- Original-query lexical relevance.
- Controlled-synonym TF-IDF relevance.
- Semantic similarity.
- Concept coverage.

Original-query matching is the primary lexical signal, while controlled synonym scores are discounted.

The configured relevance threshold determines which ranked candidates are retained.

If semantic scoring is unavailable, the application reports the error and falls back to lexical ranking.

## 10. Semantic Embedding Cache

Generating embeddings for all 10,000 articles is computationally expensive.

To avoid repeatedly generating the same embeddings, the project implements persistent local caching.

### Cache functionality

- Generates embeddings in batches of 256 documents.
- Stores completed batches using resumable checkpoints.
- Validates the cache fingerprint.
- Detects changes in model information and document content.
- Resumes interrupted embedding generation.
- Loads previously generated embeddings for subsequent searches.

The semantic cache is stored under:

`data/cache/`

This directory is excluded from Git.

### Cache validation

The fingerprint incorporates:
- Embedding model tag.
- Document IDs.
- Prefixed article text.

This helps ensure that cached embeddings correspond to the active corpus and embedding model.

## 11. Streamlit Dashboard

The application contains six main sections.

### 11.1 AI News Search

Allows users to:
- Enter natural-language queries.
- Execute the multi-agent workflow.
- View ranked articles.
- Inspect relevance scores.
- View evidence classifications.
- Read generated answers and citations.

### 11.2 Dataset Analysis

Displays:
- Total document count.
- Category distribution.
- Category proportions.
- Article-length statistics.
- Word-frequency information.

Statistics are computed from the loaded dataset.

### 11.3 Search Analytics

Displays:
- Keyword search benchmark measurements.
- TF-IDF benchmark measurements.
- Current-session workflow timings.

### 11.4 Retrieval Evaluation

Displays validated retrieval metrics for complete relevance-judgment pools.

Metrics include:
- Precision@5
- Recall@5
- F1@5
- nDCG@5

The dashboard distinguishes complete evaluation pools from incomplete relevance judgments.

The retrieval evaluation section also supports human relevance annotation.

Users can review candidate documents, assign relevance grades,
add notes, and monitor annotation progress across queries.

### 11.5 Agent Monitoring

Displays:
- Agent execution status.
- Agent execution times.
- Workflow errors.
- Safe input and output diagnostics.

This helps inspect how the five agents cooperate during a search.

### 11.6 Dataset Explorer

Allows users to:
- Browse the news dataset.
- Search article content.
- Filter articles by category.
- Inspect individual articles.
- Examine document IDs and article text.

## 12. Project Directory Structure

```text
Agentic AI-Powered Mini Search Engine/
│
├── agents/
│   ├── query_understanding_agent.py
│   ├── document_retrieval_agent.py
│   ├── ranking_agent.py
│   ├── content_analysis_agent.py
│   ├── answer_generation_agent.py
│   └── ollama_client.py
│
├── dashboard/
│   ├── sections.py
│   └── annotation.py
│
├── data/
│   ├── raw/
│   │   ├── ag_news_200.csv
│   │   └── ag_news_10000.csv
│   │
│   └── cache/
│       └── Generated semantic cache files
│
├── evaluation/
│   ├── benchmark/
│   │   ├── ANNOTATION_GUIDE.md
│   │   ├── query_benchmark.csv
│   │   └── human_relevance_annotations.csv
│   │
│   ├── annotation_workflow.py
│   ├── benchmark_metrics.py
│   ├── build_retrieval_benchmark.py
│   ├── evaluate_retrieval_benchmark.py
│   ├── relevance_judgments.py
│   ├── relevance_judgments_legacy.py
│   ├── relevance_judgment_crosswalk.csv
│   ├── judgment_validation.py
│   ├── retrieval_metrics.py
│   ├── threshold_sweep.py
│   ├── compare_search.py
│   └── inspect_retrieval.py
│
├── search_engine/
│   ├── semantic_search.py
│   └── Search and ranking modules
│
├── workflow/
│   └── LangGraph workflow modules
│
├── tests/
│   ├── test_dashboard.py
│   ├── test_annotation_workflow.py
│   ├── test_retrieval_evaluation.py
│   └── Other test modules
│
├── app.py
├── download_dataset.py
├── requirements.txt
├── .gitignore
├── PROJECT_AUDIT.md
├── FINAL_TEST_REPORT.md
├── RETRIEVAL_EVALUATION_REPORT.md
└── README.md
```

**Note:** This directory structure highlights the main project files and modules. Generated semantic cache files and temporary benchmark run outputs are excluded from version control.


## 13. Installation and Setup

### Prerequisites

Install the following:

- Python 3.14 or a compatible Python version.
- Git.
- Ollama.
- Visual Studio Code (recommended).

### Step 1: Clone the repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd "Agentic AI-Powered Mini Search Engine"
```

Replace the placeholder with your actual GitHub repository URL.

### Step 2: Create a virtual environment

```powershell
py -3.14 -m venv .venv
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

### Step 5: Install Ollama models

Download the required models:

```powershell
ollama pull llama3.2:latest
ollama pull nomic-embed-text:latest
```

Verify the models:

```powershell
ollama list
```

### Step 6: Verify Ollama

Check the local API:

```powershell
Invoke-RestMethod -Uri "http://localhost:11434/api/tags"
```

Keep Ollama running while using model-backed functionality.

### Step 7: Run the application

From the project root:

```powershell
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## 14. Testing and Validation

| Automated tests | 58 passed |
| Human relevance annotation workflow | Implemented |
| Retrieval benchmark | 20 queries prepared |
| Annotation progress | 1 of 20 queries fully judged |

### Run automated tests

```powershell
python -B -m unittest discover -v
```

### Run retrieval benchmarks

```powershell
python -m evaluation.compare_search
```

### Run retrieval metrics

```powershell
python -m evaluation.retrieval_metrics
```

### Run threshold evaluation

```powershell
python -m evaluation.threshold_sweep
```

### Generate retrieval examples

```powershell
python -m evaluation.inspect_retrieval --threshold 0.12
```

### Final validation results

The reported final validation included:

| Validation | Result |
|---|---|
| Automated tests | 23 passed |
| Python syntax checks | 30 files passed |
| Dependency consistency (`pip check`) | No broken requirements |
| Streamlit dashboard | Six sections rendered without exceptions |
| Dataset Explorer | 10,000 records displayed |
| Sports category filter | 2,500 records |
| Live Streamlit search | Completed |
| Live LangGraph execution | All five agents completed |
| Workflow errors | None in the reported live run |
| Semantic embedding count | 10,000 |
| Embedding dimensions | 768 |
| Semantic cache | Validated |

These are results from the reported validation environment, not a guarantee that every different machine will produce identical timings.

## 15. Experimental Results

### 15.1 Retrieval Quality Evaluation

The retrieval system was evaluated using content-verified human relevance judgments.

An expanded benchmark was prepared with 20 queries across four news categories:

- World
- Sports
- Business
- Sci/Tech

The benchmark contains 506 unique query-document candidate records generated using four retrieval methods:

- Keyword retrieval
- TF-IDF retrieval
- Semantic retrieval
- Hybrid retrieval

Human relevance grades are assigned using the following scale:

| Grade | Description |
|---|---|
| 0 | Irrelevant |
| 1 | Partially relevant |
| 2 | Highly relevant |

Currently, only one query has a complete human-verified relevance-judgment pool. Therefore, the following results represent the earlier complete soccer evaluation pool, not the expanded benchmark as a whole.

| Retrieval method | Precision@5 | Recall@5 | F1@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Keyword | 0.2000 | 0.5000 | 0.2857 | 0.3066 |
| TF-IDF | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Semantic-only | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Hybrid | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**Interpretation:** These results describe only the complete soccer evaluation pool. They must not be interpreted as a general comparison of retrieval quality across all queries.

The remaining benchmark queries require human relevance judgments before aggregate retrieval metrics can be reported.

### 15.2 Search Performance

Measured average latency:

| Retrieval method | Average latency |
|---|---:|
| Keyword search | 1.24 ms |
| TF-IDF search | 12.83 ms |

These measurements were obtained over five benchmark queries.

### 15.3 Semantic Search Performance

| Measurement | Result |
|---|---:|
| Full semantic index build | Approximately 1,188 seconds |
| Embedding cache load and first query | Approximately 2.4 seconds |
| New query embedding | Approximately 2.2 seconds |
| Repeated query embedding in the same process | Approximately 0.10 seconds |
| Warm hybrid ranking query | 2.64 seconds |

### 15.4 Complete Workflow Performance

The measured complete five-agent workflow execution time was:

**120.43 seconds**

This includes local LLM inference and multi-agent processing.

### 15.5 Memory Usage

| Component | Memory usage |
|---|---:|
| 10K DataFrame | 2.71 MiB |
| Float32 embedding matrix | 29.3 MiB |
| Sparse TF-IDF matrix | 2.48 MiB |
| Python process peak working set | 398 MiB |

The peak working set was measured with the relevant structures loaded.

### 15.6 Human Relevance Annotation Progress

The project includes an interactive human relevance annotation interface.

Current benchmark status:

| Measurement | Result |
|---|---:|
| Benchmark queries prepared | 20 |
| Candidate query-document records | 506 |
| Fully judged queries | 1 |
| Remaining queries | 19 |
| Completed relevance judgments | 21 |

The annotation interface supports:

- Reviewing candidate articles query by query.
- Assigning relevance grades from 0 to 2.
- Adding reviewer notes.
- Saving annotations persistently.
- Tracking annotation progress.

**Evaluation limitation:** The expanded benchmark is prepared, but human annotation is incomplete. Aggregate retrieval performance comparisons should only be reported after the required relevance judgments are completed.

## 16. Relevance Judgment Validation

The original 27 relevance judgments were preserved in:

`evaluation/relevance_judgments_legacy.py`

During content review:
- Eight defensible mappings to five-digit document IDs were identified.
- Nineteen judgments remain unresolved.
- Candidate matches and text-similarity values were retained in the crosswalk for review.
- Uncertain matches were excluded from evaluation metrics.

The crosswalk is discovery evidence, not verified ground truth.

Only complete relevance pools are included in the reported retrieval metrics. Partial query pools are intentionally excluded to avoid misleading evaluation results.

## 17. Limitations

The project has several known limitations.

1. **Limited relevance ground truth:** Only one query currently has a complete content-verified relevance pool.
2. **Retrieval quality generalization:** The current evaluation is insufficient to make broad claims about which retrieval method is best.
3. **LLM classification:** Content Analysis classifications may still contain errors and require broader human validation.
4. **Workflow latency:** A complete live five-agent workflow takes approximately 120 seconds in the tested environment.
5. **Cold semantic indexing:** Initial generation of embeddings for 10,000 documents takes approximately 19.8 minutes on the validation machine.
6. **Fixed dataset:** The project uses a fixed AG News sample rather than crawling live news websites.
7. **Dependency reproducibility:** Requirements specify minimum versions rather than a fully locked dependency set.

These limitations are documented intentionally to maintain transparency in the project's experimental results.

## 18. Future Enhancements

Potential future improvements include:

- Complete and independently validate the remaining relevance judgments.
- Expand retrieval evaluation to multiple query types.
- Optimize LLM inference and overall workflow latency.
- Improve semantic indexing and query embedding performance.
- Explore a dedicated local vector database or vector index.
- Add load and concurrency testing.
- Introduce a reproducible dependency lock file.
- Add continuous integration testing.
- Expand the dataset beyond the current AG News sample.
- Evaluate evidence-classification accuracy using human-reviewed labels.

These are future enhancements, not claims about currently implemented functionality.

## 19. Applications

The concepts and architecture developed in this project can be applied to:

- News article retrieval.
- Research document search.
- Knowledge-base search.
- Document analysis systems.
- Evidence-grounded question answering.
- AI-powered information retrieval applications.

The current implementation is specifically designed and evaluated on the AG News dataset.

## 20. Learning Outcomes

This project demonstrates practical implementation of:

- Information Retrieval systems.
- Inverted-index construction.
- TF-IDF vectorization.
- Cosine similarity.
- Semantic embeddings.
- Hybrid retrieval.
- Multi-agent AI architecture.
- LangGraph orchestration.
- Local LLM integration.
- Evidence classification.
- Citation validation.
- Streamlit application development.
- Retrieval evaluation and performance measurement.

## 21. Conclusion

The Agentic AI-Powered Mini Search Engine demonstrates how traditional Information Retrieval techniques can be combined with locally hosted language models and multi-agent orchestration.

By integrating keyword search, TF-IDF, semantic embeddings, hybrid ranking, content analysis, and citation validation, the system provides an experimental platform for intelligent news retrieval and evidence-grounded question answering.

The project also emphasizes evaluation transparency. Retrieval-quality claims are limited to the available content-verified ground truth, and known performance and validation limitations are documented.

The implementation provides a foundation for further research into agentic information retrieval, semantic search, and reliable AI-generated answers.

---

## 22. Author and Project Information

**Project:** Agentic AI-Powered Mini Search Engine

**Domain:** Artificial Intelligence and Machine Learning

**Core Areas:** Information Retrieval, NLP, Semantic Search, Agentic AI

**Implementation:** Python, Streamlit, LangGraph and Ollama

**Dataset:** AG News

**Repository:** Add your GitHub repository URL here.

---

*This README documents the current implementation and the reported experimental results. Future enhancements are clearly distinguished from completed functionality.*
