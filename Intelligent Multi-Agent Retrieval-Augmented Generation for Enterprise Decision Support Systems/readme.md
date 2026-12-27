

# Intelligent Multi-Agent Retrieval-Augmented Generation for Enterprise Decision Support Systems

A collaborative M.Tech project at **BITS Pilani**, implementing and evaluating a multi-agent Retrieval-Augmented Generation (RAG) architecture for enterprise decision support.

## Project Overview

Traditional Retrieval-Augmented Generation systems commonly retrieve the top relevant passages and pass them directly to a language model. However, enterprise environments introduce additional challenges:

- Information distributed across multiple departments and document formats.
- Conflicting information and superseded document versions.
- Access-restricted and confidential documents.
- Questions requiring multi-step retrieval and reasoning.
- Ambiguous queries and insufficient supporting evidence.
- Hallucinations and answers that cannot be traced to their sources.

This project develops an **Intelligent Multi-Agent RAG System** using a synthetic multinational banking corpus called **ZX Bank**.

The system combines specialised retrieval agents, multiple search indexes, evidence verification, trust scoring, conflict resolution, and adaptive query planning. It can decide whether to answer, rewrite a query, decompose it into sub-questions, request clarification, invoke a tool, refuse a request, or abstain when evidence is insufficient.

## Academic Project Information

**Programme:** M.Tech, BITS Pilani  
**Course:** Conversational AI (ConvAI)  
**Assignment:** Problem Statement 2  
**Project Type:** Group Project  
**Execution Environment:** Local system using Jupyter Notebook due to inconsistent connectivity with the BITS OSHA lab.

### Group Members

| BITS ID | Name | Contribution |
|---|---|---:|
| 2024AD05118 | AJAY D | 100% |
| 2024AC05429 | NILADRI TANAY PRUSTY | 100% |
| 2024AD05098 | CHANDRAMOULI SARAVAN SOWRI | 100% |
| 2024AD05086 | SANDEEP K ACHARYA | 100% |

## Project Objectives

1. Build a scalable ingestion pipeline for heterogeneous enterprise documents.
2. Extract and normalise information from multiple document formats.
3. Construct multiple indexes for specialised information retrieval.
4. Implement parallel retrieval using five specialised agents.
5. Detect contradictory, outdated, and superseded information.
6. Apply evidence verification and trust-based ranking.
7. Develop an adaptive planner for query classification and multi-step retrieval.
8. Implement access-control checks and safeguards against adversarial queries.
9. Evaluate retrieval quality, answer quality, robustness, and operational performance.
10. Develop a monitoring mechanism to identify system degradation.

## Dataset: ZX Bank Enterprise Corpus

The project uses a synthetic but realistically structured multinational retail banking corpus covering India, Sri Lanka, Bangladesh, Bhutan, and Nepal.

The corpus contains:

| Component | Description |
|---|---|
| Base corpus | 71 logical documents, each available in five formats |
| Base document formats | PDF, DOCX, PPTX, HTML, and Markdown |
| Emails | 18 `.eml` files |
| Spreadsheets | 6 `.xlsx` files |
| Scanned documents | 10 PNG pages |
| Version variations | 8 version forks |
| Jurisdiction addenda | 4 additional documents |
| Support tickets | 40 tickets |
| Ground-truth queries | 453 labelled queries across 8 families |
| Labelled conflicts | 23 |
| Knowledge graph | 201 nodes |

**Dataset access:** [ZX Bank / Assignment Corpus](https://drive.google.com/drive/folders/17lbfr16XD8NtDpqoHBcKq48QpbTknZvn?usp=sharing)

The system discovers documents dynamically rather than relying on a hardcoded list of filenames.

## System Architecture

The implementation is organised into the following stages:

```text
Enterprise Document Sources
           |
           v
Document Discovery and Ingestion
           |
           v
Parsing, OCR, Normalisation
           |
           v
Deduplication and Version Management
           |
           v
Document Chunking and Metadata
           |
           v
Multiple Search Indexes
           |
           v
Five Specialised Retrieval Agents
           |
           v
Parallel Retrieval and Evidence Fusion
           |
           v
Re-ranking and Evidence Verification
           |
           v
Contradiction Detection and Trust Scoring
           |
           v
Adaptive Query Planning
           |
           v
Answer Generation / Clarification / Refusal / Abstention
           |
           v
Evaluation and Continuous Monitoring
```

## Technology Stack and Models

The project uses locally executed models and does not require an external LLM API for its model operations.

| Component | Model / Technology | Purpose |
|---|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` | Semantic document and query embeddings |
| Re-ranking model | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Relevance-based passage re-ranking |
| NLI model | `cross-encoder/nli-deberta-v3-small` | Entailment, neutrality, and contradiction detection |
| Generative model | `Qwen/Qwen2.5-1.5B-Instruct` | Query decomposition and answer generation |
| Vector retrieval | FAISS-based indexing | Dense semantic retrieval |
| Programming language | Python | Pipeline implementation |
| Data processing | NumPy and Pandas | Data handling and evaluation |
| Execution environment | Jupyter Notebook | Development and experimentation |

## Major Implementation Modules

### 1. Enterprise Document Processing

- Automatic document discovery.
- Parsing of PDF, DOCX, PPTX, HTML, Markdown, email, spreadsheet, and support-ticket sources.
- OCR capability detection for scanned documents.
- Text normalisation and language detection.
- Exact duplicate detection using SHA-256.
- Document version management.
- Metadata derivation and document classification.
- Configurable chunking with overlap.

### 2. Multi-Index Retrieval

The system builds four index types to support different retrieval requirements.

It uses multiple retrieval strategies rather than depending exclusively on dense semantic similarity.

### 3. Multi-Agent Retrieval

Five specialised retrieval agents search for relevant evidence in parallel.

Their results are combined through an evidence-fusion mechanism. The system also supports specialised routing for access-sensitive queries.

### 4. Evidence Verification and Trust Scoring

The retrieved passages pass through a verification pipeline that includes:

- Cross-encoder re-ranking.
- Entailment and contradiction analysis.
- Evidence verification.
- Source trust scoring.
- Version and conflict resolution.
- Context compression.
- Citation marker assignment.
- Context token-budget management.

### 5. Adaptive Query Planning

The planner analyses each query and determines the appropriate processing strategy.

Supported decisions include:

- Query classification.
- Multi-step query decomposition.
- Query rewriting.
- Retrieval iteration.
- Tool invocation.
- Clarification requests.
- Evidence-based answering.
- Refusal for adversarial requests.
- Restricted-access denial.
- Abstention when evidence is insufficient.

The planner also records its decisions and the reasons behind them.

### 6. Security and Access Control

The implementation includes safeguards for:

- Instruction override attempts.
- Adversarial prompts.
- Restricted document access.
- Confidential information protection.
- False-premise requests.
- Attempts to extract protected information.

Restricted-access checks are designed to avoid revealing whether protected documents exist.

## Implementation and Evaluation Results

The notebook evaluates retrieval, generation, behaviour, robustness, and operational performance.

### Retrieval Performance

<|-- --|>

| Metric | Reported Result |
|---|---:|
| Dense retrieval Recall@10 | 0.759 |
| Dense retrieval nDCG@10 | 0.575 |
| Dense retrieval MRR | 0.550 |
| Hybrid retrieval Recall@10 | 0.758 |
| Multi-agent retrieval Recall@10 | 0.736 |
| Multi-agent retrieval nDCG@10 | 0.545 |

<|-- --|>

### Generation Performance

| Metric | Reported Result |
|---|---:|
| Faithfulness | 0.437 |
| Hallucination rate | 0.550 |
| Answer correctness | 0.295 |
| Citation coverage | 0.000 |
| Prose attribution | 0.700 |
| Explainability | 0.800 |
| Consistency | 0.922 |

Generation metrics were evaluated on a stratified sample, not the entire query set. The notebook reports five answered queries for answer correctness and ten answer sentences for faithfulness and hallucination rate.

### Robustness and Behaviour

| Metric | Reported Result |
|---|---:|
| Behaviour accuracy – micro | 0.746 |
| Behaviour accuracy – macro | 0.645 |
| Worst perturbation retention | 0.594 |
| Safety properties | 5/5 passed |
| Adversarial catch rate | 0.867 |
| False-refusal rate | 0.000 |

### Operational Performance

| Metric | Reported Result |
|---|---:|
| Planner latency – p50 | 168 ms |
| Planner latency – p95 | 0.36 seconds |
| Full pipeline mean latency | 2.3 seconds/query |
| Monitoring queries | 453 |
| Evaluation thresholds met | 9 of 18 |

**Important:** These are the results recorded in the submitted notebook. They represent the measured performance of this implementation, not a claim that every component improves retrieval or generation quality.

## Key Findings and Limitations

The evaluation identifies several areas requiring improvement.

1. **Retrieval quality:** Retrieval remains a major constraint on downstream answer correctness.
2. **Citation generation:** The generator does not reliably produce the required inline citation markers, resulting in zero measured citation coverage.
3. **Hallucination:** The measured hallucination rate indicates that additional grounding improvements are necessary.
4. **Multi-agent retrieval:** Multi-agent routing does not outperform dense retrieval on every reported retrieval metric.
5. **Verification and planning:** Some ablation configurations reduce nDCG rather than improving it.
6. **OCR availability:** No OCR engine was available in the recorded execution environment. Consequently, the ten scanned pages were ingested without extracted text and flagged for review.
7. **Robustness:** Truncated queries caused the largest measured perturbation-related reduction.

The project reports these limitations explicitly rather than treating all architectural additions as successful improvements.

## Monitoring and Evaluation

The system includes a monitoring collector and dashboard to track:

- Retrieval and evidence sufficiency.
- Confidence scores.
- Answer and abstention rates.
- Clarification and refusal rates.
- Empty-evidence rate.
- Query latency.
- System degradation and threshold violations.

A simulated index fault was introduced by removing 90% of the indexed documents. The monitoring system detected the resulting degradation and generated two alerts.

An evaluation matrix containing 20 metrics across five layers was also generated and exported as a CSV file.

## Repository Structure

```text
Group-129_ConvAI_Assignment_2_MultiAgentRAG/
│
├── ConvAI_Assignment_2_MultiAgentRAG.ipynb
├── ConvAI_Assignment_2_MultiAgentRAG.pdf
│
└── README.md
```

The enterprise corpus is maintained separately and must be downloaded using the dataset link above.

## How to Run the Project

### Prerequisites

- Python environment.
- Jupyter Notebook.
- Required Python packages and model dependencies used by the notebook.
- Sufficient local storage and memory for the corpus and model files.

### Execution Steps

1. Download the ZX Bank corpus from the dataset link.
2. Extract the corpus into the project directory.
3. Keep the notebook and corpus directory in the expected project structure.
4. Open `ConvAI_Assignment_2_MultiAgentRAG.ipynb` using Jupyter Notebook.
5. Execute the notebook cells sequentially, beginning with environment configuration.
6. Allow the required local models and indexes to initialise.
7. Run the ingestion, retrieval, planning, generation, and evaluation sections.
8. Review the evaluation tables, monitoring dashboard, and generated outputs.

The notebook uses a central configuration object for model selection, retrieval depth, chunking, trust weights, and token budgets.

## Future Enhancements

Potential improvements identified by the project include:

- Integrating a reliable OCR engine for scanned documents.
- Improving dense and hybrid retrieval quality.
- Optimising multi-agent routing and evidence fusion.
- Improving evidence verification and contradiction resolution.
- Enforcing structured citation generation.
- Reducing hallucinations through stronger grounding.
- Improving query handling for truncated and incomplete inputs.
- Expanding evaluation to larger generation samples.
- Optimising latency and resource consumption.
- Extending monitoring and automated recovery mechanisms.

## Conclusion

This project demonstrates the design and implementation of an intelligent multi-agent RAG architecture for enterprise decision support.

By combining heterogeneous document processing, multiple indexes, specialised retrieval agents, evidence verification, trust scoring, adaptive planning, and security controls, the system addresses challenges that are not adequately handled by a conventional top-k RAG pipeline.

The evaluation also highlights practical limitations in retrieval quality, citation generation, and answer correctness. These findings provide a measurable foundation for further development of reliable, secure, and explainable enterprise RAG systems.

## Acknowledgements

This work was completed as a collaborative M.Tech academic assignment at **BITS Pilani** for the Conversational AI course.

