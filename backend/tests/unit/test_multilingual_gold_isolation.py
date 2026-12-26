"""Regression tests for multilingual gold-label isolation, UTF-8 chunking, and character offsets."""

import json
import uuid
from pathlib import Path

import pytest

from app.engine.benchmark.resolver import GroundTruthChunkResolver, UnresolvedPassageError
from app.engine.chunkers.fixed_token import FixedTokenChunker
from app.schemas.benchmark import BenchmarkQuery, BenchmarkQuerySet, GroundTruthPassage
from app.schemas.chunk import DocumentChunk
from app.schemas.document import RawDocument

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_DIR = REPO_ROOT / "data" / "benchmarks" / "multilingual_bengali_english"


def _build_runtime_corpus() -> tuple[dict[str, str], list[DocumentChunk], dict[str, str]]:
    """Chunk all 50 parallel docs with cl100k_base (200/20) and DB-style UUID doc_ids."""
    chunker = FixedTokenChunker(chunk_size=200, chunk_overlap=20)
    assert chunker._tokenizer is not None, "tiktoken cl100k_base is required"

    corpus_texts: dict[str, str] = {}
    runtime_chunks: list[DocumentChunk] = []
    chunk_to_corpus_doc: dict[str, str] = {}

    with open(BENCHMARK_DIR / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            corpus_doc_id = item["doc_id"]
            content = item["content"]
            corpus_texts[corpus_doc_id] = content

            runtime_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, corpus_doc_id))
            raw_doc = RawDocument.create(
                filename=f"{corpus_doc_id}.txt",
                content=content,
                doc_id=runtime_uuid,
                metadata={"filename": f"{corpus_doc_id}.txt"},
            )
            chunks = chunker.chunk(raw_doc)
            for c in chunks:
                assert "\ufffd" not in c.content, f"U+FFFD found in chunk of {corpus_doc_id}"
                assert (
                    content[c.start_char : c.end_char] == c.content
                ), f"Offset mismatch in {corpus_doc_id} chunk {c.chunk_index}"
                runtime_chunks.append(c)
                chunk_to_corpus_doc[c.chunk_id] = corpus_doc_id

    return corpus_texts, runtime_chunks, chunk_to_corpus_doc


@pytest.mark.parametrize(
    "eval_filename",
    [
        "eval_qa_en_en.jsonl",
        "eval_qa_bn_bn.jsonl",
        "eval_qa_en_bn.jsonl",
        "eval_qa_bn_en.jsonl",
    ],
)
def test_multilingual_gold_isolation_and_spans(eval_filename: str) -> None:
    """Gold chunks must come only from the gold doc, with valid spans, offsets, and no U+FFFD."""
    corpus_texts, runtime_chunks, chunk_to_corpus_doc = _build_runtime_corpus()

    b_queries: list[BenchmarkQuery] = []
    with open(BENCHMARK_DIR / eval_filename, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            passages: list[GroundTruthPassage] = []
            for p in item["ground_truth_passages"]:
                doc_id = p["doc_id"]
                start_char = p["start_char"]
                end_char = p["end_char"]
                snippet = p["text_snippet"]
                # Verify benchmark span actually contains its snippet
                assert snippet in corpus_texts[doc_id][start_char:end_char], (
                    f"{eval_filename} {item['query_id']}: snippet not in span"
                )
                passages.append(
                    GroundTruthPassage(
                        doc_id=doc_id,
                        text_snippet=snippet,
                        start_char=start_char,
                        end_char=end_char,
                    )
                )
            b_queries.append(
                BenchmarkQuery(
                    query_id=item["query_id"],
                    query=item["query"],
                    ground_truth_answer=item["ground_truth_answer"],
                    ground_truth_passages=passages,
                )
            )

    b_set = BenchmarkQuerySet(name=eval_filename, version=1, queries=b_queries)
    resolved = GroundTruthChunkResolver.resolve_benchmark(b_set, chunks=runtime_chunks)

    assert len(resolved) == 25
    for bq, eq in zip(b_queries, resolved, strict=True):
        expected_doc = bq.ground_truth_passages[0].doc_id
        actual_docs = {chunk_to_corpus_doc[cid] for cid in eq.ground_truth_chunks}
        assert actual_docs == {expected_doc}, (
            f"{eval_filename} {eq.query_id}: expected only '{expected_doc}', got {actual_docs}"
        )


def test_unmatched_doc_id_raises_error() -> None:
    """An unmatched non-empty doc_id must raise UnresolvedPassageError instead of falling back."""
    _, runtime_chunks, _ = _build_runtime_corpus()
    passage = GroundTruthPassage(
        doc_id="nonexistent_doc_99",
        text_snippet="Arctic",
        start_char=0,
        end_char=6,
    )
    with pytest.raises(UnresolvedPassageError, match="No chunks matched ground-truth doc_id"):
        GroundTruthChunkResolver.resolve_chunks_for_passage(passage, runtime_chunks)
