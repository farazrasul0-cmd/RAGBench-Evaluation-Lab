"""Reproducible RQ3 Multilingual Cross-Lingual Retrieval Runner (Corrected Gold Labels).

Executes all 12 factorial conditions (3 retrievers x 4 language directions) over the
25 matched bilingual information units using pinned BAAI/bge-m3 (IS_MOCK=False),
BM25Okapi, and Hybrid RRF (k=60), K=5, FixedTokenChunker (cl100k_base, 200/20),
and GroundTruthChunkResolver with exact filename-stem + span-overlap matching.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.engine.analysis.statistics import holm_bonferroni
from app.engine.analysis.transfer import LanguageTransferAnalyzer, student_t_two_tailed_p
from app.engine.benchmark.resolver import GroundTruthChunkResolver
from app.engine.chunkers.fixed_token import FixedTokenChunker
from app.engine.metrics.ir import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from app.engine.retrievers.bm25 import BM25Retriever
from app.engine.retrievers.hybrid import reciprocal_rank_fusion
from app.schemas.benchmark import BenchmarkQuery, BenchmarkQuerySet, GroundTruthPassage
from app.schemas.chunk import DocumentChunk
from app.schemas.document import RawDocument

MODEL_ID = "BAAI/bge-m3"
MODEL_REV = "5617a9f61b028005a4858fdac845db406aefb181"
CHUNK_SIZE = 200
CHUNK_OVERLAP = 20
TOP_K = 5
RRF_K = 60

BENCHMARK_DIR = REPO_ROOT / "data" / "benchmarks" / "multilingual_bengali_english"
OUT_DIR = REPO_ROOT / "data" / "experiments" / "rq3_bge_m3_corrected"

MODALITIES: dict[str, str] = {
    "EN-EN": "eval_qa_en_en.jsonl",
    "BN-BN": "eval_qa_bn_bn.jsonl",
    "EN-BN": "eval_qa_en_bn.jsonl",
    "BN-EN": "eval_qa_bn_en.jsonl",
}
STRATEGIES = ["dense", "bm25", "hybrid"]


def exact_wilcoxon_tied_p(diffs: list[float]) -> tuple[int, float, float]:
    """Exact two-sided Wilcoxon signed-rank p-value handling tied ranks via DP."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n_nz = len(nz)
    if n_nz == 0:
        return 0, 0.0, 1.0
    nz_arr = np.asarray(nz, dtype=float)
    ranks = rankdata(np.abs(nz_arr), method="average")
    w_pos = float(np.sum(ranks[nz_arr > 0]))
    w_neg = float(np.sum(ranks[nz_arr < 0]))
    w_stat = min(w_pos, w_neg)
    units = np.round(2.0 * ranks).astype(int)
    target_low = int(round(2.0 * w_stat))
    total_sum = int(np.sum(units))
    dp: dict[int, int] = {0: 1}
    for u in units:
        ndp: dict[int, int] = defaultdict(int)
        for s, cnt in dp.items():
            ndp[s] += cnt
            ndp[s + int(u)] += cnt
        dp = ndp
    tail = sum(cnt for s, cnt in dp.items() if s <= target_low or s >= total_sum - target_low)
    p_exact = min(1.0, tail / float(2**n_nz))
    return n_nz, w_stat, p_exact


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def load_model() -> Any:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_ID, revision=MODEL_REV, device="cpu")
        return model
    except Exception as exc:
        print(f"ERROR: Could not load/download {MODEL_ID}@{MODEL_REV}: {exc}", file=sys.stderr)
        sys.exit(2)


def build_corpus() -> tuple[dict[str, str], list[DocumentChunk], dict[str, str]]:
    chunker = FixedTokenChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    assert chunker._tokenizer is not None, "tiktoken cl100k_base tokenizer is required"

    corpus_texts: dict[str, str] = {}
    chunks: list[DocumentChunk] = []
    chunk_to_doc: dict[str, str] = {}

    with open(BENCHMARK_DIR / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            doc_id = item["doc_id"]
            content = item["content"]
            corpus_texts[doc_id] = content

            runtime_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc_id))
            raw_doc = RawDocument.create(
                filename=f"{doc_id}.txt",
                content=content,
                doc_id=runtime_uuid,
                metadata={"filename": f"{doc_id}.txt"},
            )
            for c in chunker.chunk(raw_doc):
                assert "\ufffd" not in c.content, f"U+FFFD found in {doc_id}"
                assert content[c.start_char : c.end_char] == c.content, f"Offset mismatch in {doc_id}"
                chunks.append(c)
                chunk_to_doc[c.chunk_id] = doc_id

    return corpus_texts, chunks, chunk_to_doc


def load_and_resolve_modality(
    modality: str,
    filename: str,
    corpus_texts: dict[str, str],
    chunks: list[DocumentChunk],
    chunk_to_doc: dict[str, str],
) -> tuple[list[BenchmarkQuery], list[Any]]:
    b_queries: list[BenchmarkQuery] = []
    with open(BENCHMARK_DIR / filename, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            passages: list[GroundTruthPassage] = []
            for p in item["ground_truth_passages"]:
                doc_id = p["doc_id"]
                sc = p["start_char"]
                ec = p["end_char"]
                snippet = p["text_snippet"]
                assert snippet in corpus_texts[doc_id][sc:ec], (
                    f"{modality} {item['query_id']}: snippet not in span"
                )
                passages.append(
                    GroundTruthPassage(
                        doc_id=doc_id,
                        text_snippet=snippet,
                        start_char=sc,
                        end_char=ec,
                    )
                )
            b_queries.append(
                BenchmarkQuery(
                    query_id=item["query_id"],
                    query=item["query"],
                    ground_truth_answer=item["ground_truth_answer"],
                    ground_truth_passages=passages,
                    domain=item.get("domain", "general"),
                    language=item.get("language", "en"),
                    metadata={"information_unit_id": item["information_unit_id"]},
                )
            )

    b_set = BenchmarkQuerySet(name=f"rq3_{modality}", version=1, queries=b_queries)
    resolved = GroundTruthChunkResolver.resolve_benchmark(b_set, chunks=chunks)
    for bq, eq in zip(b_queries, resolved, strict=True):
        expected_doc = bq.ground_truth_passages[0].doc_id
        actual_docs = {chunk_to_doc[cid] for cid in eq.ground_truth_chunks}
        assert actual_docs == {expected_doc}, (
            f"{modality} {eq.query_id}: expected {expected_doc}, got {actual_docs}"
        )
    return b_queries, resolved


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_path = OUT_DIR / "rq3_bge_m3_corrected.db"
    if db_path.exists():
        db_path.unlink()

    print("1. Loading pinned BAAI/bge-m3 model...")
    model = load_model()

    print("2. Building corpus chunks (cl100k_base 200/20)...")
    corpus_texts, chunks, chunk_to_doc = build_corpus()
    print(f"   Corpus: {len(corpus_texts)} docs, {len(chunks)} chunks")

    print("3. Resolving all 4 modalities...")
    resolved_by_mod: dict[str, tuple[list[BenchmarkQuery], list[Any]]] = {}
    for mod, fn in MODALITIES.items():
        resolved_by_mod[mod] = load_and_resolve_modality(
            mod, fn, corpus_texts, chunks, chunk_to_doc
        )
        print(f"   {mod}: 25/25 queries resolved cleanly")

    print("4. Encoding corpus chunks & indexing BM25...")
    chunk_texts = [c.content for c in chunks]
    chunk_vecs = model.encode(chunk_texts, normalize_embeddings=True, show_progress_bar=False)
    chunk_vecs = np.asarray(chunk_vecs, dtype=np.float32)
    assert chunk_vecs.shape[1] == 1024

    bm25 = BM25Retriever(chunks)

    # Encode queries per modality
    query_vecs_by_mod: dict[str, np.ndarray] = {}
    for mod, (_, eqs) in resolved_by_mod.items():
        q_vecs = model.encode(
            [eq.query_text for eq in eqs], normalize_embeddings=True, show_progress_bar=False
        )
        query_vecs_by_mod[mod] = np.asarray(q_vecs, dtype=np.float32)

    print("5. Executing all 12 conditions...")
    # scores[strategy][modality][metric][unit_id] = float
    scores: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    run_ids: dict[str, str] = {}
    traces: list[dict[str, Any]] = []
    latencies: dict[str, list[float]] = defaultdict(list)

    for mod, (bqs, eqs) in resolved_by_mod.items():
        q_vecs = query_vecs_by_mod[mod]
        for strat in STRATEGIES:
            cond_key = f"{strat}_{mod}"
            run_ids[cond_key] = str(uuid.uuid4())
            for idx, (bq, eq) in enumerate(zip(bqs, eqs, strict=True)):
                unit_id = bq.metadata["information_unit_id"]
                gold_doc = bq.ground_truth_passages[0].doc_id
                gold_chunks = eq.ground_truth_chunks

                t0 = time.perf_counter()
                if strat == "dense":
                    sims = chunk_vecs @ q_vecs[idx]
                    top_idx = np.argsort(-sims)[:TOP_K]
                    retrieved = [(chunks[i], float(sims[i])) for i in top_idx]
                elif strat == "bm25":
                    retrieved = bm25.retrieve(eq.query_text, top_k=TOP_K)
                else:
                    cand_k = max(TOP_K * 2, 20)
                    sims = chunk_vecs @ q_vecs[idx]
                    top_idx = np.argsort(-sims)[:cand_k]
                    dense_cand = [(chunks[i], float(sims[i])) for i in top_idx]
                    bm25_cand = bm25.retrieve(eq.query_text, top_k=cand_k)
                    retrieved = reciprocal_rank_fusion([dense_cand, bm25_cand], k=RRF_K, top_k=TOP_K)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies[cond_key].append(elapsed_ms)

                ret_chunk_ids = [c.chunk_id for c, _ in retrieved]
                ret_docs = [chunk_to_doc[cid] for cid in ret_chunk_ids]

                r5 = recall_at_k(ret_chunk_ids, gold_chunks, TOP_K)
                p5 = precision_at_k(ret_chunk_ids, gold_chunks, TOP_K)
                mrr5 = reciprocal_rank_at_k(ret_chunk_ids, gold_chunks, TOP_K)
                ndcg5 = ndcg_at_k(ret_chunk_ids, gold_chunks, TOP_K)
                doc_r5 = 1.0 if gold_doc in ret_docs else 0.0
                doc_mrr5 = next(
                    (1.0 / rank for rank, d in enumerate(ret_docs, start=1) if d == gold_doc),
                    0.0,
                )

                scores[strat][mod]["recall@5"][unit_id] = r5
                scores[strat][mod]["precision@5"][unit_id] = p5
                scores[strat][mod]["mrr@5"][unit_id] = mrr5
                scores[strat][mod]["ndcg@5"][unit_id] = ndcg5
                scores[strat][mod]["doc_recall@5"][unit_id] = doc_r5
                scores[strat][mod]["doc_mrr@5"][unit_id] = doc_mrr5

                traces.append(
                    {
                        "run_id": run_ids[cond_key],
                        "condition": cond_key,
                        "strategy": strat,
                        "modality": mod,
                        "unit_id": unit_id,
                        "query_id": eq.query_id,
                        "gold_doc_id": gold_doc,
                        "gold_chunk_ids": gold_chunks,
                        "retrieved_chunk_ids": ret_chunk_ids,
                        "retrieved_doc_ids": ret_docs,
                        "retrieved_scores": [round(s, 6) for _, s in retrieved],
                        "recall@5": r5,
                        "precision@5": p5,
                        "mrr@5": mrr5,
                        "ndcg@5": ndcg5,
                        "doc_recall@5": doc_r5,
                        "doc_mrr@5": doc_mrr5,
                        "latency_ms": elapsed_ms,
                    }
                )

    print("6. Computing paired statistics & Holm-Bonferroni (m=4)...")
    analyzer = LanguageTransferAnalyzer()
    all_metrics = ["recall@5", "mrr@5", "ndcg@5", "precision@5", "doc_recall@5", "doc_mrr@5"]
    unit_ids = sorted(scores["dense"]["EN-EN"]["recall@5"].keys())

    # Save raw_paired_observations.csv
    raw_csv_path = OUT_DIR / "raw_paired_observations.csv"
    with open(raw_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "unit_id",
                "metric",
                "strategy",
                "modality_mono",
                "modality_cross",
                "score_mono",
                "score_cross",
                "penalty",
            ]
        )
        for m in all_metrics:
            for strat in STRATEGIES:
                for m_mono, m_cross in [("EN-EN", "EN-BN"), ("BN-BN", "BN-EN")]:
                    for uid in unit_ids:
                        sm = scores[strat][m_mono][m][uid]
                        sc = scores[strat][m_cross][m][uid]
                        writer.writerow(
                            [uid, m, strat, m_mono, m_cross, f"{sm:.4f}", f"{sc:.4f}", f"{sm - sc:.4f}"]
                        )

    # Compute condition means & transfer comparisons
    summary_runs: dict[str, Any] = {}
    for strat in STRATEGIES:
        for mod in MODALITIES:
            ck = f"{strat}_{mod}"
            summary_runs[ck] = {
                "run_id": run_ids[ck],
                "strategy": strat,
                "modality": mod,
                "n_units": len(unit_ids),
                "mean_latency_ms": sum(latencies[ck]) / len(latencies[ck]),
                "summary_metrics": {
                    m: sum(scores[strat][mod][m].values()) / len(unit_ids) for m in all_metrics
                },
            }

    comparisons: list[dict[str, Any]] = []
    for m in all_metrics:
        for strat in STRATEGIES:
            for m_mono, m_cross in [("EN-EN", "EN-BN"), ("BN-BN", "BN-EN")]:
                rep = analyzer.compute_penalty(
                    mono_scores=scores[strat][m_mono][m],
                    cross_scores=scores[strat][m_cross][m],
                    information_unit_ids=unit_ids,
                    modality_mono=m_mono,
                    modality_cross=m_cross,
                    retrieval_strategy=strat,
                    metric_name=m,
                )
                t_val = float(rep.t_stat or 0.0)
                t_p = student_t_two_tailed_p(abs(t_val), df=len(unit_ids) - 1) if rep.t_stat is not None else 1.0
                _, w_val, w_p = exact_wilcoxon_tied_p(rep.per_unit_penalty)
                dz_val = float(rep.cohens_dz or 0.0)
                comparisons.append(
                    {
                        "metric": m,
                        "strategy": strat,
                        "direction": f"{m_mono}->{m_cross}",
                        "mono_mean": sum(scores[strat][m_mono][m].values()) / len(unit_ids),
                        "cross_mean": sum(scores[strat][m_cross][m].values()) / len(unit_ids),
                        "mean_penalty": rep.mean_penalty,
                        "std_penalty": rep.std_penalty,
                        "ci_95": [rep.ci_95_lower, rep.ci_95_upper],
                        "t_stat": t_val,
                        "t_p": t_p,
                        "wilcoxon_w": w_val,
                        "wilcoxon_p": w_p,
                        "cohens_dz": dz_val,
                    }
                )

    # Primary H1-H4 on recall@5 with Holm-Bonferroni (m=4)
    def eval_hypotheses(metric: str) -> dict[str, Any]:
        h1 = analyzer.compute_penalty(
            scores["dense"]["EN-EN"][metric],
            scores["dense"]["EN-BN"][metric],
            unit_ids,
            "EN-EN",
            "EN-BN",
            "dense",
            metric,
        )
        h2 = analyzer.compute_penalty(
            scores["dense"]["BN-BN"][metric],
            scores["dense"]["BN-EN"][metric],
            unit_ids,
            "BN-BN",
            "BN-EN",
            "dense",
            metric,
        )
        h3_dense_pen = {
            uid: scores["dense"]["EN-EN"][metric][uid] - scores["dense"]["EN-BN"][metric][uid]
            for uid in unit_ids
        }
        h3_hyb_pen = {
            uid: scores["hybrid"]["EN-EN"][metric][uid] - scores["hybrid"]["EN-BN"][metric][uid]
            for uid in unit_ids
        }
        h3 = analyzer.compute_penalty(
            h3_dense_pen,
            h3_hyb_pen,
            unit_ids,
            "dense_EN-BN_penalty",
            "hybrid_EN-BN_penalty",
            "hybrid_vs_dense",
            metric,
        )
        h4_dense_pen = {
            uid: scores["dense"]["BN-BN"][metric][uid] - scores["dense"]["BN-EN"][metric][uid]
            for uid in unit_ids
        }
        h4_hyb_pen = {
            uid: scores["hybrid"]["BN-BN"][metric][uid] - scores["hybrid"]["BN-EN"][metric][uid]
            for uid in unit_ids
        }
        h4 = analyzer.compute_penalty(
            h4_dense_pen,
            h4_hyb_pen,
            unit_ids,
            "dense_BN-EN_penalty",
            "hybrid_BN-EN_penalty",
            "hybrid_vs_dense",
            metric,
        )
        exact_stats = [exact_wilcoxon_tied_p(r.per_unit_penalty) for r in [h1, h2, h3, h4]]
        raw_p = [st[2] for st in exact_stats]
        adj_p = holm_bonferroni(raw_p)
        hyps = {}
        for hid, rep, (n_nz, w_val, w_p), ap in zip(
            ["H1", "H2", "H3", "H4"], [h1, h2, h3, h4], exact_stats, adj_p, strict=True
        ):
            t_val = float(rep.t_stat or 0.0)
            t_p = student_t_two_tailed_p(abs(t_val), df=len(unit_ids) - 1) if rep.t_stat is not None else 1.0
            dz_val = float(rep.cohens_dz or 0.0)
            supported = (ap < 0.05) and (rep.mean_penalty > 0)
            hyps[hid] = {
                "metric": metric,
                "n_nonzero": n_nz,
                "mean_contrast": rep.mean_penalty,
                "std_contrast": rep.std_penalty,
                "ci_95": [rep.ci_95_lower, rep.ci_95_upper],
                "cohens_dz": dz_val,
                "t_stat": t_val,
                "t_p": t_p,
                "wilcoxon_w": w_val,
                "wilcoxon_p_raw": w_p,
                "wilcoxon_p_holm": ap,
                "supported": supported,
                "verdict": "Supported" if supported else "Not Supported",
            }
        return hyps

    hyps_primary = eval_hypotheses("recall@5")
    hyps_doc_recall = eval_hypotheses("doc_recall@5")
    hyps_doc_mrr = eval_hypotheses("doc_mrr@5")

    # Save per_query_traces.jsonl
    traces_path = OUT_DIR / "per_query_traces.jsonl"
    with open(traces_path, "w", encoding="utf-8") as f:
        for tr in traces:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")

    # Save statistical_summary.csv
    stat_csv_path = OUT_DIR / "statistical_summary.csv"
    with open(stat_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "metric",
                "strategy",
                "direction",
                "mono_mean",
                "cross_mean",
                "mean_penalty",
                "ci_95_lower",
                "ci_95_upper",
                "t_stat",
                "t_p",
                "wilcoxon_w",
                "wilcoxon_p",
                "cohens_dz",
            ]
        )
        for comp in comparisons:
            writer.writerow(
                [
                    comp["metric"],
                    comp["strategy"],
                    comp["direction"],
                    f"{comp['mono_mean']:.4f}",
                    f"{comp['cross_mean']:.4f}",
                    f"{comp['mean_penalty']:.4f}",
                    f"{comp['ci_95'][0]:.4f}",
                    f"{comp['ci_95'][1]:.4f}",
                    f"{comp['t_stat']:.4f}",
                    f"{comp['t_p']:.6f}",
                    f"{comp['wilcoxon_w']:.2f}",
                    f"{comp['wilcoxon_p']:.6f}",
                    f"{comp['cohens_dz']:.4f}",
                ]
            )

    # Save statistical_summary.json
    summary_json = {
        "metadata": {
            "study": "RQ3 Multilingual Retrieval Evaluation (Corrected Gold Labels)",
            "model_identifier": MODEL_ID,
            "model_revision": MODEL_REV,
            "IS_MOCK": False,
            "chunking": {"strategy": "fixed", "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP},
            "top_k": TOP_K,
            "rrf_k": RRF_K,
            "n_units": len(unit_ids),
            "primary_metric": "recall@5",
            "secondary_post_bug_metrics": ["doc_recall@5", "doc_mrr@5"],
        },
        "runs": summary_runs,
        "hypotheses_primary_recall_at_5": hyps_primary,
        "hypotheses_secondary_doc_recall_at_5": hyps_doc_recall,
        "hypotheses_secondary_doc_mrr_at_5": hyps_doc_mrr,
        "all_comparisons": comparisons,
    }
    stat_json_path = OUT_DIR / "statistical_summary.json"
    stat_json_path.write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save SQLite DB with corpus, chunks, and query traces
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE documents (doc_id TEXT PRIMARY KEY, content TEXT NOT NULL)"
    )
    cur.execute(
        "CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, chunk_index INTEGER, start_char INTEGER, end_char INTEGER, token_count INTEGER, content TEXT NOT NULL)"
    )
    cur.execute(
        "CREATE TABLE query_traces (run_id TEXT, condition TEXT, strategy TEXT, modality TEXT, unit_id TEXT, query_id TEXT, gold_doc_id TEXT, gold_chunk_ids TEXT, retrieved_chunk_ids TEXT, retrieved_doc_ids TEXT, retrieved_scores TEXT, recall_at_5 REAL, precision_at_5 REAL, mrr_at_5 REAL, ndcg_at_5 REAL, doc_recall_at_5 REAL, doc_mrr_at_5 REAL, latency_ms REAL)"
    )
    for did, txt in corpus_texts.items():
        cur.execute("INSERT INTO documents VALUES (?, ?)", (did, txt))
    for c in chunks:
        cur.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            (c.chunk_id, chunk_to_doc[c.chunk_id], c.chunk_index, c.start_char, c.end_char, c.token_count, c.content),
        )
    for tr in traces:
        cur.execute(
            "INSERT INTO query_traces VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                tr["run_id"],
                tr["condition"],
                tr["strategy"],
                tr["modality"],
                tr["unit_id"],
                tr["query_id"],
                tr["gold_doc_id"],
                json.dumps(tr["gold_chunk_ids"]),
                json.dumps(tr["retrieved_chunk_ids"]),
                json.dumps(tr["retrieved_doc_ids"]),
                json.dumps(tr["retrieved_scores"]),
                tr["recall@5"],
                tr["precision@5"],
                tr["mrr@5"],
                tr["ndcg@5"],
                tr["doc_recall@5"],
                tr["doc_mrr@5"],
                tr["latency_ms"],
            ),
        )
    conn.commit()
    conn.close()

    # Save manifest.json and hashes.json
    manifest = {
        "bundle_version": "ragbench-replication-v2.0-corrected",
        "runs": run_ids,
        "embedding_configuration": {
            "model_identifier": MODEL_ID,
            "model_revision": MODEL_REV,
            "embedding_dimension": 1024,
            "normalize_embeddings": True,
            "embedding_provider": "sentence_transformers",
            "similarity_metric": "cosine",
            "IS_MOCK": False,
        },
        "chunking": {"strategy": "fixed", "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP},
        "top_k": TOP_K,
        "rrf_k": RRF_K,
        "n_units": len(unit_ids),
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    hashes = {
        p.name: sha256_file(p)
        for p in sorted(OUT_DIR.iterdir())
        if p.is_file() and p.name != "hashes.json"
    }
    (OUT_DIR / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"7. Saved all artifacts and hashes to {OUT_DIR}")


if __name__ == "__main__":
    main()
