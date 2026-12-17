# CMPA Medical RAG Telegram Bot

A Telegram bot that answers questions about **Cow's Milk Protein Allergy (CMPA)** in English and Arabic. It embeds the question, retrieves the closest passages from a local FAISS index and replies with the matching excerpts from the knowledge base. It does not generate free text, so it cannot invent medical claims.

> **Medical notice:** educational project, not a diagnostic system and not clinically validated.

## How it works

```mermaid
flowchart LR
    U[Telegram message] --> E{Red flag?<br/>EN + AR rules}
    E -- yes --> W[Emergency warning]
    E -- no --> Q[Embed question<br/>multilingual MiniLM]
    Q --> F[(FAISS index<br/>cosine similarity)]
    F --> T{Best score >= 0.45?}
    T -- no --> R[Out-of-scope notice]
    T -- yes --> A[Top excerpts + safety note]
```

- **Emergency rules run first** and need no model: breathing difficulty, lip/face/tongue swelling, loss of consciousness, blue lips, anaphylaxis, and repeated vomiting with lethargy, in English and Arabic (including dialect spellings). They favour recall: a false alarm costs a doctor visit, a miss can cost much more.
- **Scope check:** if the best similarity is below the threshold the bot refuses instead of guessing.
- **Embeddings:** local `sentence-transformers` (no API key). OpenAI embeddings also work if `OPENAI_API_KEY` is set.
- **Knowledge base:** four text files in this repo (`cmpa_knowledge.txt`, `medical_guidelines_summary.txt`, `symptom_checker_logic.txt`, `recipes_database.txt`), chunked and indexed by `scripts/build_index.py`.

## Quick start

```bash
pip install -r requirements.txt -r requirements-embeddings.txt
python scripts/build_index.py            # builds eval/faiss/ (downloads the embedding model once)
python scripts/ask.py "Is lactose-free milk safe for a child with CMPA?"   # try it without Telegram

cp .env.example .env                     # set TELEGRAM_BOT_TOKEN to your own token from @BotFather
python -m app.interfaces.telegram_bot
```

Helpers: `./run_bot.sh` (Linux/macOS), `run_bot.bat` (Windows) and `python setup_and_run.py` (guided) install dependencies, build the index if it is missing and start the bot. All settings are documented in `.env.example`.

## Evaluation

`scripts/run_eval.py` builds the index with the real embedding model and scores two sets:

- `eval/gold_questions_cmpa.csv`: 44 in-scope questions (25 English, 19 Arabic) with expected section and keywords.
- `eval/out_of_scope.csv`: 16 off-topic questions (general, plus medical but not CMPA) that must be refused.

Result with the default model (`paraphrase-multilingual-MiniLM-L12-v2`) and threshold 0.45, top-5 retrieval, run on a GitHub Actions CPU runner:

| Metric | Value |
|---|---|
| Top-5 retrieval accuracy | 68.2% |
| Top-1 retrieval accuracy | 38.6% |
| In-scope questions refused | 6.8% (3 of 44) |
| Off-topic questions refused | 100% (16 of 16) |
| Average retrieval latency | about 14 ms |

Why this model and threshold (best top-5 accuracy per model, from `python scripts/run_eval.py --sweep ...`):

| Embedding model | Best top-5 accuracy |
|---|---|
| all-MiniLM-L6-v2 (English only) | 40.9% |
| distiluse-base-multilingual-cased-v2 | 70.5% |
| **paraphrase-multilingual-MiniLM-L12-v2** | **72.7%** |

| Threshold | Top-5 accuracy | In-scope refused | Off-topic refused |
|---|---|---|---|
| 0.40 | 72.7% | 2.3% | 93.8% |
| **0.45** | **68.2%** | **6.8%** | **100%** |
| 0.50 | 63.6% | 18.2% | 100% |

Read these numbers with care:

- "Accuracy" is a **keyword and section match** on the retrieved text, not a clinician's judgement of the answer.
- The model and threshold were chosen on the same 44 + 16 questions, so the figures are optimistic, and the sets are small.
- An earlier default (English-only model, threshold 0.75) refused every question; fixing that was the main gain here.

Re-run everything from the **Retrieval evaluation** workflow in the Actions tab, or locally with `python scripts/run_eval.py --sweep 0.4,0.45,0.5`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

43 tests cover retrieval and thresholds, the index pipeline, the evaluation metrics, the service responses and the emergency rules (realistic English and Arabic red flags, plus ordinary questions that must not trigger a warning). CI runs them on Python 3.10 and 3.11.

## Limitations

- Replies are **excerpts from an Arabic-language knowledge base**, shown as-is, even for English questions. There is no translation or summarisation.
- The refusal and scope notices are English only; the emergency warning is bilingual.
- Chunks carry no meaningful section labels yet, which limits what the evaluation can measure.
- The emergency rules are keyword patterns and will miss unusual phrasing. They are a safety net, not a triage system.
