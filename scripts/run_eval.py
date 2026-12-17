from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.data.ingestion.pipeline import load_faiss_index
from app.data.retrieval import retrieve_chunks
from app.eval.framework import evaluate_retrieval, load_gold_questions, write_metrics_csv
from build_index import DEFAULT_MODEL, build


class _EmbeddingItem:
    def __init__(self, embedding: list[float]) -> None:
        self.embedding = embedding


class _EmbeddingResponse:
    def __init__(self, embeddings: list[list[float]]) -> None:
        self.data = [_EmbeddingItem(embedding) for embedding in embeddings]


class _DeterministicEmbeddingsAPI:
    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def create(self, model: str, input: list[str]) -> _EmbeddingResponse:
        vectors = [self._to_vector(text) for text in input]
        return _EmbeddingResponse(vectors)

    def _to_vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            index = int(digest[:8], 16) % self.dimensions
            sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class DeterministicEmbeddingClient:
    def __init__(self, dimensions: int = 256) -> None:
        self.embeddings = _DeterministicEmbeddingsAPI(dimensions=dimensions)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CMPA retrieval evaluation with a real FAISS index.")
    parser.add_argument(
        "--gold",
        default="eval/gold_questions_cmpa.csv",
        help="CSV containing question, expected_keywords, expected_section.",
    )
    parser.add_argument(
        "--output",
        default="eval/metrics.csv",
        help="Output CSV path for aggregate metrics.",
    )
    parser.add_argument(
        "--index-dir",
        default="eval/faiss",
        help="Directory for FAISS index and metadata files.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved chunks considered for top-k accuracy.",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.45,
        help="Similarity threshold below which retrieval is treated as refusal.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Embedding model: 'local:<sentence-transformers model>' (default) or 'deterministic' "
        "(hash-based stand-in used only for offline smoke tests).",
    )
    parser.add_argument(
        "--out-of-scope",
        default="eval/out_of_scope.csv",
        help="CSV (column: question) of off-topic questions the bot should refuse; used in --sweep.",
    )
    parser.add_argument(
        "--sweep",
        default="",
        help="Comma-separated thresholds, e.g. 0.2,0.3,0.4. Prints a table instead of writing the CSV.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.model == "deterministic":
        embedding_client = DeterministicEmbeddingClient()
        model = "deterministic-local"
    else:
        embedding_client = None
        model = args.model

    index_path, metadata_path = build(args.index_dir, model, embedding_client)
    index, metadata = load_faiss_index(index_path, metadata_path)
    gold_questions = load_gold_questions(args.gold)

    def run(threshold: float):
        return evaluate_retrieval(
            gold_questions,
            index,
            metadata,
            embedding_model=model,
            embedding_client=embedding_client,
            top_k=args.top_k,
            min_similarity=threshold,
        )

    if args.sweep:
        with open(args.out_of_scope, newline="", encoding="utf-8") as handle:
            off_topic = [row["question"].strip() for row in csv.DictReader(handle) if row["question"].strip()]

        def off_topic_refused(threshold: float) -> float:
            refused = sum(
                bool(
                    retrieve_chunks(
                        query=question,
                        index=index,
                        metadata=metadata,
                        embedding_model=model,
                        embedding_client=embedding_client,
                        top_k=args.top_k,
                        min_similarity=threshold,
                    )["rejected"]
                )
                for question in off_topic
            )
            return refused / len(off_topic)

        print(f"model={model} questions={len(gold_questions)} off_topic={len(off_topic)} top_k={args.top_k}")
        print("min_similarity | topk_acc | top1_acc | in_scope_refused | off_topic_refused | avg_ms")
        for threshold in (float(value) for value in args.sweep.split(",")):
            m = run(threshold)
            print(
                f"{threshold:14.2f} | {m.retrieval_accuracy_topk:8.3f} | {m.retrieval_accuracy_top1:8.3f} | "
                f"{m.refusal_rate:16.3f} | {off_topic_refused(threshold):17.3f} | {m.avg_response_time_ms:6.1f}"
            )
        return

    metrics = run(args.min_similarity)
    write_metrics_csv(metrics, args.output)

    print(f"Evaluation complete for {metrics.total_questions} questions (model: {model}).")
    print(f"Metrics written to: {args.output}")


if __name__ == "__main__":
    main()
