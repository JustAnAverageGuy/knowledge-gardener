# Knowledge Gardener Tutor

A LangGraph-powered, OpenAI-backed tutor for a Markdown notes directory. It retrieves useful local passages, uses a real LLM to select a prerequisite-sized teaching step and evaluate an answer, then records a growing concept map in SQLite.


> [!IMPORTANT]
> This is project is at a very proof-of-concept stage and I hope it'll go beyond that
>
> currently it only is a cli, without any config options as such. It does not even load from dotenv, you need to export the api key manually, lmao
>




## Install and run

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
export OPENAI_API_KEY="your_key_here"
kg-tutor learn ./my-notes "I want to understand transformers. I know basic neural networks but not attention."
```

The first command prints an explanation and an exercise. Copy its displayed `session_id`, then submit a response:

```bash
kg-tutor answer ./my-notes SESSION_ID "A single vector has to squeeze every word into a fixed space, so details can get lost."
kg-tutor map ./my-notes SESSION_ID
```

The database is stored at `<notes directory>/.knowledge-gardener/tutor.sqlite3`. It contains only your progress and can be deleted to reset it. Markdown files are never modified. The app sends the learner goal/answer, prior mastery, and the small set of retrieved note excerpts to OpenAI; it does not upload the notes directory as a whole.

By default it uses `gpt-5.6`. Set `KG_TUTOR_MODEL` if you want to select a different compatible model:

```bash
export KG_TUTOR_MODEL="gpt-5.6"
```

## What to study

`src/knowledge_gardener/tutor.py` is the heart of the project. The `build_tutor_graph()` function maps directly to this flow:

```text
understand goal → retrieve notes + progress → diagnose gap → choose strategy
                                                       ↓
                                               explain + exercise
                                                       ↓ (later reply)
                                      evaluate → update concept map → next step
```

Each node returns a partial state update; `StateGraph` merges it into the shared `TutorState`. The conditional edge sends a new goal to the teaching path and an answer to the evaluation path. `OpenAITutorModel` uses the Responses API and Pydantic structured outputs, so the graph receives validated fields instead of parsing prose. The model boundary can be faked in tests or replaced with another provider.

## Design choices

- Retrieval remains a transparent keyword scorer. Its compact excerpts reduce API cost and make it easy to inspect why a note was used. Replace `retrieve_notes` with embeddings when your collection grows.
- Teaching plans and evaluations are real LLM calls with typed schemas. Model output remains guidance, not an authoritative statement; sources are included so the tutor can flag genuine disagreements.
- Tests use a fake model, so they never spend API credits.

See `tests/test_tutor.py` for an end-to-end example.
