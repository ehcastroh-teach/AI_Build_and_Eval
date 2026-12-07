# HANDOFF: what the owner must do next

This repo was built through pipeline Steps 1-5 locally. Nothing is pushed, no remote exists, `.attribution-pass` was NOT created, and no API was called. See `BUILD-REPORT.md` for every command that ran and what could not be verified.

## Assumed defaults, owner to confirm

The ten decisions in PLAN.md and the five from Addendum A had no answers when the build ran. The builder used these defaults. Change any of them and tell the next builder.

| # | Decision | Default used |
|---|---|---|
| 1 | Name and slug | Repo `AI_Build_and_Eval`, package `build_eval` (renamed by owner instruction during the build; the folder on disk may still carry the old name until you rename it) |
| 2 | Models | Under test `gemini-3.1-flash-lite`, judge `gemini-2.5-flash-lite` (pinned in `config/settings.toml` only) |
| 3 | API surface | Interactions API with `store=False` (default backend in `build_eval/llm/adapter.py`), `generate_content` fallback in the same file. Neither has ever run. |
| 4 | Recording key | A paid key (content not used for training). Free tier works but may take days and Google may use the content. |
| 5 | Owner labels the 24 reference items | NOT done. `labels/reference_labels.csv` is an illustrative placeholder, flagged in its `note` column. |
| 6 | Launcher names | `start_windows.bat` and `start_mac.command` (house naming) |
| 7 | Licenses | The plan gave no default. The builder used MIT for code and CC BY 4.0 for content, the same split as the author's earlier colloquium repo. The Ames data is excluded from both. The copyright line names the author; check it against `references/attribution-removal-rules.md` (a name outside the Contact block) and decide. |
| 8 | Intel Mac | Treated as a hard requirement. `pyproject.toml` pins `cryptography<46` and `argon2-cffi-bindings<26` because newer releases ship Apple Silicon wheels only. `scripts/check_portability.py` fails if any locked binary package loses its macOS x86_64 or universal2 wheel. |
| 9 | Colab | Best effort after the repo is public. Badges and the ZIP bootstrap are in place but unverified. |
| 10 | Pair count | Eight lesson-plus-homework pairs (the original seven plus the new hooks pair from Addendum A) |
| A1 | Hooks notebook | New `07_hooks_and_guardrails.ipynb`; the capstone is now `08_eval_suite_capstone.ipynb` |
| A2 | `privacy_guard` | Always on, blocks instead of redacting, no setting to switch it off |
| A3 | Students record their own runs | `record_runs.py --out` defaults to `cache/my_recordings`; writing into `recordings/` needs `--owner` |
| A4 | Extra recorded calls | See the cost note below: the real count is higher than the plan's estimate |
| A5 | Gemini CLI in the sidebar | Shown in notebook 07 as a markdown table, with Antigravity marked `TODO: verify` |

## The recordings are illustrative

All 2,193 records in `recordings/` (20 files) were written by `scripts/make_illustrative_recordings.py` with a fixed seed. Every record has `"provenance": "illustrative"` and `meta.model_id` `ILLUSTRATIVE-NOT-A-MODEL`. Notebooks print a red ILLUSTRATIVE DATA box above every table built from them, and the README says so. `scripts/check_recordings.py` fails on any record without provenance.

## Owner checklist (pipeline Steps 6-11 and the real-run work)

- [ ] Review and approve the decisions above.
- [ ] Rename the folder on disk to `AI_Build_and_Eval` if it is not already, then run `uv sync --frozen` again (the editable install of `build_eval` records an absolute path).
- [ ] Run `uv run python scripts/record_runs.py --spike` (3 calls, `live = true`, a key set outside the repo). Fix `build_eval/llm/adapter.py` if the stateless function-call shape differs. Every unverified field there carries `# TODO: verify 2026-12-07`.
- [ ] Extend `scripts/record_runs.py` before the full recording: it has runners for prompting, desk, hooks, snapshot, triggers and the three judge experiments only. The homework experiments (Corkscrew and Greenhouse) report "no recorder" and exit 1. Then run the full recording on a key you choose; it resumes if interrupted.
- [ ] After real recordings exist: `scripts/make_homework_labels.py`, `scripts/build_hw04_labels.py`, `scripts/regrade.py`, `scripts/make_expected_outputs.py` (the `assets/hw*_expected.png` images and the label files are derived from the recordings), re-execute the notebooks, and re-read every Decision cell whose winner was written in prose (04 Part 4, 05 Part 4, 01 Part 3, 06 Part 4, 08 Part 4). The prose names a winner; the evidence tables print from code and may disagree with real data.
- [ ] Label the 24 reference items yourself (`labels/reference_labels.csv`, schema in `build_eval/evals/labels.py`; `scripts/label.py` helps).
- [ ] Step 5 final check: run the attribution scrub yourself, then `touch .attribution-pass` only when satisfied. The builder replaced institution-named source labels (the author's earlier repo names) with neutral wording but did not create the marker.
- [ ] Step 6: `create_remote.sh AI_Build_and_Eval` (private). **Watch the first CI run on all four OS legs** (`ubuntu-latest`, `windows-latest`, `macos-latest`, `macos-15-intel`) and fix it before anything else. The workflow was never run.
- [ ] Step 7 About variants (you pick), Step 8 contact block (not appended yet), Step 9 START_HERE row (suggest INT, "Applied AI & Generative AI"), Step 10 resources, Step 11 `verify_publication.sh` (goes public).
- [ ] After it is public: click every "Open in Colab" badge once and confirm the bootstrap. The ZIP URL in each Setup cell is `https://github.com/ehcastroh-teach/AI_Build_and_Eval/archive/refs/heads/main.zip` with a `# TODO: verify` marker.
- [ ] Test the launchers by hand on a real Windows machine and a real Mac (Apple Silicon and Intel): double-click, the Gatekeeper path, the long-path warning, the uv installer prompt.

## Things the builder could not verify

- Anything on Windows or macOS (the builder had only Linux): the launchers' logic, PowerShell and Terminal behaviour, `run_all_notebooks.py` on Windows, the CI workflow, the Intel runner label.
- The Gemini adapter and every SDK field name; free-tier function calling and RPM/RPD limits; thought-signature handling. The code was written from the official pages read on 2026-12-07 and cross-checked against the installed `google-genai` type definitions, never run.
- Several source pages could only be read partly or through a processed answer (WebFetch returns an extracted answer, not raw HTML): `.source_cache/` files say so in their headers. Items marked `TODO: verify` in the notebooks list what to re-read: Gemini pricing and caching minimums, batch support, statsmodels `NormalIndPower` keyword names, the Claude Code hooks page (only part read), Antigravity CLI hooks, Cohen 1960, Wilson 1927, Brown Cai and DasGupta 2001, Benjamini and Hochberg 1995.
- The SVGs: two illustrators could not render them. One re-rendered its five new files in headless Chrome. Eyeball every image once.
- Notebook 03 and notebook 07 may take a student well over 90 minutes (the scope reviewer flagged 03 as borderline broad; it was trimmed in place, not split). Decide whether to split.

## Cost note

The plan estimated about 1,450 calls plus about 170 for hooks. The generator now plans 2,193 calls because the homework experiments need about 525. At roughly 2k input and 300 output tokens per call and the plan's verified 3.1 Flash-Lite price ($0.25 and $1.50 per million tokens, checked 2026-12-07) that is on the order of $2, but recompute from the prices on the day you record.

## Where things are

- `BUILD-REPORT.md`: every acceptance command, exit status, deviations and the unverified list.
- `recordings/plan.toml`: what to record, per experiment.
- `config/settings.toml`: the one live switch and the model IDs.
- `tasks/README.md`, `labels/rubric.md`, `data/DATA_NOTICE.md`.
