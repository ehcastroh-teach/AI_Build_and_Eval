# The recording: illustrative, not measured

`monday_dashboard.jsonl` holds the six model turns that `run.py` replays. It is in the course's recording format (one JSON object per model call, schema version 1), so the repository's own `ReplayClient` plays it back.

**No model wrote it.** `make_recording.py` did, by running `pipeline/illustrative.py`, a fixed policy that plays Reggie. Every record says so: `"provenance": "illustrative"` and `"model_id": "ILLUSTRATIVE-NOT-A-MODEL"`. The dashboard shows a banner and its footer says "model turns replayed from an illustrative recording, not a measured run."

What is real in it:

- The **tool results** inside the conversation came from the real skill scripts run on `data/ames.csv`.
- On replay, the tool and script calls **run again for real**. Only the model's replies come from this file.
- The summary's numbers were filled in from the scripts' own output, so they cannot drift from the data.

What is staged in it, on purpose:

1. On turn 2 the "model" passes `../data/ames.csv`, a path relative to the skill folder. The `skill_script_allowlist` hook blocks it before it runs, and the "model" fixes the path. This shows a guarantee at work.
2. In the summary, for the most expensive neighborhood, the "model" quotes the all-sales median and calls it arm's-length. New homes sold before they were finished (Partial sales) push the all-sales figure up, so the two differ. This is the classic mistake from lesson 05. It is there so you can watch the graders and the claims check catch it.

Each request in the file is identified by a SHA-256 hash of the prompt, the conversation and the tool list. If you change `prompt.txt`, a skill file or a script's output, replay stops with a plain message instead of a wrong answer. To rebuild the file after such a change, run:

```
uv run python end_to_end/make_recording.py
```

`uv run python end_to_end/make_recording.py --check` (also run by the tests) fails if the file is out of date.
