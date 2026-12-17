"""Build the FAISS index (and metadata JSON) used by the Telegram bot.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --model local:sentence-transformers/all-MiniLM-L6-v2
    OPENAI_API_KEY=... python scripts/build_index.py --model text-embedding-3-small
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.data.ingestion.pipeline import build_faiss_index, ingest_guidelines

DEFAULT_MODEL = "local:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

SOURCES = [
    ROOT / "cmpa_knowledge.txt",
    ROOT / "medical_guidelines_summary.txt",
    ROOT / "symptom_checker_logic.txt",
    ROOT / "recipes_database.txt",
]


def build(output_dir: str | Path, model: str = DEFAULT_MODEL, embedding_client: object | None = None):
    records: list[dict[str, object]] = []
    for source in SOURCES:
        records.extend(ingest_guidelines(source))
    return build_faiss_index(
        records,
        output_dir=output_dir,
        embedding_model=model,
        embedding_client=embedding_client,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="eval/faiss")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="'local:<sentence-transformers model>' or an OpenAI model name.")
    args = parser.parse_args()

    index_path, metadata_path = build(args.output_dir, args.model)
    print(f"Index written to {index_path}")
    print(f"Metadata written to {metadata_path}")


if __name__ == "__main__":
    main()
