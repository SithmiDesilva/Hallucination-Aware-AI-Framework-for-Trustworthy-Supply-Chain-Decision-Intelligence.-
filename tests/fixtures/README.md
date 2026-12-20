# tests/fixtures

Small question files used by the tests and for manual runs. JSONL cannot hold comments, so they are described here.

- `smoke_questions.jsonl`: 3 tiny questions used by the opt-in real-model test in `tests/test_systems_b0.py`
  (`RUN_LLM_TESTS=1`). Purpose: a quick end-to-end check that B0 produces answers and is deterministic.
- `b0_questions.jsonl`: a hand-made question set for trying B0 manually
  (`python -m src.systems.run --system b0 --split dev --questions tests/fixtures/b0_questions.jsonl`).
  Purpose: inspect B0's behaviour (answers, abstentions) before the real benchmark exists.
