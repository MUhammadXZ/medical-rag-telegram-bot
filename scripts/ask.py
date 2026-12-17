"""Ask the CMPA bot a question from the command line (no Telegram needed).

    python scripts/ask.py "Is lactose-free milk safe for a child with CMPA?"
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.cmpa_rag_service import CmpaRagService


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="+")
    parser.add_argument("--index", default=os.getenv("CMPA_INDEX_PATH", "eval/faiss/guidelines.index"))
    parser.add_argument("--metadata", default=os.getenv("CMPA_METADATA_PATH", "eval/faiss/guidelines_metadata.json"))
    args = parser.parse_args()

    service = CmpaRagService.from_index_files(index_path=args.index, metadata_path=args.metadata)
    for question in args.question:
        answer = await service.answer(question)
        kind = "emergency" if answer.is_emergency else "refusal" if answer.is_refusal else "answer"
        print(f"\n### [{kind}] {question}\n{answer.text}")


if __name__ == "__main__":
    asyncio.run(main())
