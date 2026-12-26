# RAGBench-Evaluation-Lab

**A reproducible framework for evaluating Retrieval-Augmented Generation pipelines through controlled retrieval experiments.**

*Author note: Both **MD MAYENAZ RASUL FARAZ** (legal/academic name) and **Syed Faraz Zain** (nickname used in citation metadata) refer to the same author.*

[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg)](https://github.com/farazrasul0-cmd/RAGBench-Evaluation-Lab)
[![Python](https://img.shields.io/badge/python-3.12-3776AB.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## What is RAGBench?

**RAGBench-Evaluation-Lab** is an experimental evaluation framework designed to benchmark Retrieval-Augmented Generation (RAG) pipelines under strictly controlled, parameterizable conditions.

When a RAG pipeline fails, diagnosing whether the failure was caused by chunking boundaries, embedding degradation, lexical mismatch, or LLM hallucination requires isolating intermediate retrieval stages. RAGBench isolates these variables through factorial permutations across chunking geometry, retrieval modalities (dense, sparse, hybrid), and retrieval depth ($K$), backed by paired non-parametric statistical hypothesis testing.

### What Research Questions Does It Study?

This repository investigates retrieval behavior across multilingual and technical domains:
1. **Retrieval Paradigm Trade-offs:** How dense bi-encoder embeddings (`BAAI/bge-m3`), lexical search (BM25 Okapi), and Hybrid Reciprocal Rank Fusion (RRF, $k=60$) trade off retrieval recall against latency.
2. **Cross-Lingual Language Transfer:** Measuring empirical degradation and asymmetric transfer penalties when queries and documents cross language boundaries (English $\leftrightarrow$ Bengali).
3. **Retrieval Sensitivity:** How chunk size, token overlap, and retrieval depth affect downstream answer faithfulness and citation attribution.

### What Did We Build?

```
RAGBench-Evaluation-Lab
├── Research Engine (Backend CLI & Core)
│   ├── ingestion       Deterministic parsing & NFKC normalization
│   ├── chunking        Fixed, sentence, and character-level geometry
│   ├── embeddings      Dense vector providers & Qdrant/SQLite storage
│   ├── retrieval       Dense cosine, BM25 Okapi, and Hybrid RRF (k=60)
│   ├── metrics         Recall@K, MRR@K, NDCG@K, Faithfulness, Citations
│   └── experiments     Factorial sweep runner & paired statistical testing
│
└── Research Workbench (React 19 Interactive UI)
    ├── experiment matrix   Combinatorial sweep configurator & scale estimation
    ├── Pareto analysis     Active control-signature validation for fair comparison
    ├── radar charting      Multi-axial trade-off plots across IR & generation metrics
    └── trace inspection    Claim-level context attribution & citation verification
```

---

## Research Contributions

1. **Controlled Evaluation Invariants:** Eliminates confounding factors by enforcing byte-exact coordinate preservation under Unicode NFKC and immutable configuration hashes.
2. **Systematic Paradigm Comparison:** Evaluates dense semantic retrieval, BM25 Okapi, and Hybrid RRF under identical evaluation corpora.
3. **Multilingual Transfer Evaluation:** Quantifies transfer penalties across $N=25$ matched, non-pseudoreplicated bilingual information units.
4. **Reproducible Experiment Orchestration:** Backed by cryptographic SHA-256 manifests, paired Wilcoxon signed-rank tests, and Holm-Bonferroni correction ($m=4$).
5. **Interactive Exploration Workbench:** Provides active Pareto frontier validation and granular claim attribution inspection.

---

## Experimental Baseline & Corrected RQ3 Findings

In the controlled RQ3 study, RAGBench evaluates cross-lingual transfer between English and Bengali across $N=25$ matched bilingual information units (50 parallel documents, 100 queries, 12 factorial conditions) using `BAAI/bge-m3` (revision `5617a9f61b028005a4858fdac845db406aefb181`, 1024-d, cosine similarity, fixed `cl100k_base` 200/20 chunking, $K=5$, RRF $k=60$).

> **Correction Note (`fix/p0-gold-label-isolation`):** Earlier result artifacts (`data/experiments/g_multilingual_replication_bundle/`, `data/experiments/g_multilingual_results.json`, `data/experiments/rq3_bge_m3_replication_bundle/`, `data/experiments/rq3_bge_m3_results.json`, and `data/experiments/exploratory_minilm/`) are **affected by the P0 gold-label contamination bug** and UTF-8 chunking defect, and should not be used. The table below reports the **corrected** rerun (`data/experiments/rq3_bge_m3_corrected/`) produced by `scripts/run_rq3_multilingual.py` (which invokes the framework's chunker, resolver, BM25, RRF, and statistics modules directly, rather than the full CLI ingestion pipeline) using exact two-sided Wilcoxon signed-rank tests (tied ranks handled exactly) with Holm-Bonferroni correction ($m=4$):

| Hypothesis | Description | Metric | Mean $\bar{\Delta}$ | Cohen's $d_z$ | $p_{\text{Holm}}$ | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **H1** | Dense cross-lingual penalty for EN $\to$ BN | `recall@5` (primary) | **+0.0400** | **+0.29** | `0.50` | **Not Supported** (only 2/25 units differ) |
| **H2** | Dense cross-lingual penalty for BN $\to$ EN | `recall@5` (primary) | **-0.0600** | **-0.36** | `0.50` | **Not Supported** (only 3/25 units differ) |
| **H3** | Hybrid RRF attenuates EN $\to$ BN penalty | `recall@5` (primary) | **-0.8200** | **-2.88** | `4.8e-7` | **Not Supported** (Hybrid exacerbates) |
| **H4** | Hybrid RRF attenuates BN $\to$ EN penalty | `recall@5` (primary) | **-0.7800** | **-1.90** | `2.9e-6` | **Not Supported** (Hybrid exacerbates) |
| **H1 (post hoc)** | Dense cross-lingual ranking penalty EN $\to$ BN | `doc_mrr@5` | **+0.5267** | **+8.45** | `2.4e-7` | **Supported** |
| **H2 (post hoc)** | Dense cross-lingual ranking penalty BN $\to$ EN | `doc_mrr@5` | **+0.3400** | **+0.75** | `0.0032` | **Supported** |

To reproduce the corrected RQ3 run and unit tests locally:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e "backend[dev]" sentence-transformers
pytest -q -m "not slow" backend/tests/unit
python scripts/run_rq3_multilingual.py
```

Cryptographic digests for the corrected bundle are listed in `data/experiments/rq3_bge_m3_corrected/hashes.json`.

---

## Quickstart & Reproduction

### Installation

```bash
# 1. Clone repository
git clone https://github.com/farazrasul0-cmd/RAGBench-Evaluation-Lab.git
cd RAGBench-Evaluation-Lab

# 2. Setup backend environment
python3.12 -m venv backend/.venv
source backend/.venv/bin/activate       # On Windows: .\backend\.venv\Scripts\Activate.ps1
pip install -e "backend[dev]"

# 3. Setup frontend dependencies
cd frontend && npm install && cd ..
```

### Running with Docker Compose

```bash
docker compose up -d
```
* Research Workbench UI: [http://localhost:3000](http://localhost:3000)
* REST API Documentation: [http://localhost:8000/api/v1/docs](http://localhost:8000/api/v1/docs)

### Generating Academic Reports

Generate publication-ready LaTeX tables, whitepaper manuscripts, and Markdown summaries directly from empirical artifacts:

```bash
ragbench report generate --output-dir reports/
```

For detailed replication steps and environment requirements, see [`docs/REPRODUCIBILITY.md`](./docs/REPRODUCIBILITY.md).

---

## Documentation

* **[`docs/REPRODUCIBILITY.md`](./docs/REPRODUCIBILITY.md):** Complete guide to reproducing benchmarks and verification checks.
* **[`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md):** Formal metric formulations, component contracts, and Pareto control signatures.
* **[`docs/ARTIFACT_HASHES.md`](./docs/ARTIFACT_HASHES.md):** SHA-256 cryptographic manifest for empirical datasets and reference databases.
* **[`CHANGELOG.md`](./CHANGELOG.md):** Version history and release notes.

---

## Citation

If you use RAGBench in your research, please cite:

```bibtex
@software{zain2026ragbench,
  author = {Zain, Syed Faraz},
  title = {{RAGBench-Evaluation-Lab: A Parameterizable Scientific Benchmarking Platform for RAG Pipelines}},
  url = {https://github.com/farazrasul0-cmd/RAGBench-Evaluation-Lab},
  version = {1.0.0},
  year = {2026}
}
```

See [`CITATION.cff`](./CITATION.cff) for machine-readable citation metadata.

---

## License

This project is licensed under the MIT License — see the [`LICENSE`](./LICENSE) file for details.
