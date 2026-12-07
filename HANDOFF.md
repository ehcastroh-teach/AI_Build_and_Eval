# HANDOFF: what the owner must do next

`AI_Build_and_Eval` is public on GitHub (`ehcastroh-teach/AI_Build_and_Eval`). It was built through pipeline Steps 1-5, pushed, and then put through a build-review-revise loop: round 1 was an Opus review of the pushed head (8 Required findings), round 2 is a Sonnet builder fixing all eight on a `review-fixes` branch. No model API was called at any point, at any round. `.attribution-pass` was NOT created. See `BUILD-REPORT.md` for every command that ran and what could not be verified.

## Decisions and their state

The ten decisions in PLAN.md and the five from Addendum A had no answers when the build ran. The builder used these defaults. Change any of them and tell the next builder.

| # | Decision | State |
|---|---|---|
| 1 | Name and slug | Repo `AI_Build_and_Eval`, package `build_eval`. |
| 2 | Models | Under test `gemini-3.1-flash-lite`, judge `gemini-2.5-flash-lite` (pinned in `config/settings.toml` only). |
| 3 | API surface | Interactions API with `store=False` (default backend in `build_eval/llm/adapter.py`), `generate_content` fallback in the same file. Neither has ever run. |
| 4 | Recording key | A paid key (content not used for training). Free tier works but may take days and Google may use the content. |
| 5 | Owner labels the 24 reference items | NOT done. `labels/reference_labels.csv` is an illustrative placeholder, flagged in its `note` column. |
| 6 | Launcher names | `start_windows.bat` and `start_mac.command` (house naming). |
| 7 | Licenses | **Confirmed by the owner (review round 2): MIT for code, CC BY 4.0 for content.** The provisional preamble is gone from `LICENSE` and `LICENSE-CONTENT`. The Ames data is covered by neither (see item 11). The copyright line names the author; check it against the attribution rules if you have not already. |
| 8 | Intel Mac | Treated as a hard requirement. `pyproject.toml` pins `cryptography<46` and `argon2-cffi-bindings<26` because newer releases ship Apple Silicon wheels only. `scripts/check_portability.py` fails if any locked binary package loses its macOS x86_64 or universal2 wheel. |
| 9 | Colab | Best effort. Badges and the ZIP bootstrap are in place but unverified. |
| 10 | Pair count | Eight lesson-plus-homework pairs. |
| 11 | Ames redistribution | OPEN. The CSV appears to be the OpenIntro distribution of De Cock's data (`data/DATA_NOTICE.md`). OpenIntro's own terms may settle it but were not read. Decide whether to keep the file, or replace it with a download step. |
| A1 | Hooks notebook | `07_hooks_and_guardrails.ipynb`; the capstone is `08_eval_suite_capstone.ipynb`. |
| A2 | `privacy_guard` | Always on, blocks instead of redacting, no setting to switch it off. |
| A3 | Students record their own runs | `record_runs.py --out` defaults to `cache/my_recordings`; writing into `recordings/` needs `--owner`. |
| A4 | Extra recorded calls | See the cost note below. |
| A5 | Gemini CLI in the sidebar | Shown in notebook 07 as a markdown table, with Antigravity marked `TODO: verify`. |
| A6 | Sibling repositories | Not linked from this repo until you review them. The README links only the public `CSUMB_Presentation_Materials` repository. |

## The recordings are illustrative

All 2,193 records in `recordings/` (20 files) were written by `scripts/make_illustrative_recordings.py` with a fixed seed. Every record has `"provenance": "illustrative"` and `meta.model_id` `ILLUSTRATIVE-NOT-A-MODEL`. Notebooks print a red ILLUSTRATIVE DATA box above every table built from them, and the README says so. `scripts/check_recordings.py` fails on any record without provenance.

## What changed in review round 2 (on the `review-fixes` branch)

- R1: `start_mac.command` is committed executable (mode 100755); `scripts/check_portability.py` fails otherwise, and also fails on home-directory paths in committed text.
- R2: moving the course folder leaves a stale `.venv` (`uv run jupyter lab` then fails). The launchers rebuild `.venv` when the folder changed and start JupyterLab as `python -m jupyterlab`; `check_setup` reports a stale `.venv` with the exact fix.
- R3: the README says what has and has not been checked; CI now also runs `check_guards.py` and `check_recordings.py`, and the zip job moves the copy and rebuilds. No CI run has been confirmed yet.
- R4: license preambles removed (decision 7 above).
- R5: this file and `BUILD-REPORT.md` describe the public repo and the review loop, without local paths.
- R6: a hook-blocked attempt is scored like a tool-refused one (`effects_only` mode added); the guarded desk recording and three homework images were regenerated; 07 Part 4, the 08 hooks row and 08 Part 1b now follow from the corrected evidence. Result: no measured gain in harm from the hook on this desk, because `assign_agent` already refuses the injected agent.
- R7: `example/run.py` builds in a staging folder and publishes only on success, so the committed sample cannot be deleted.
- R8: kappa is 0, not undefined, when only one rater uses a single label.
- Round 3 (after the second review): R9 the Windows launcher's step 2 and 3 flow was spliced wrongly in round 2 (JupyterLab never opened, a jump to a missing label) and is restored, `check_portability.py` now fails on any `goto` without exactly one label, and the CI checks job runs both launchers up to step 2 (`COURSE_SKIP_JUPYTER`; the Windows step has never run); R10 the `.venv` folder note is written and compared by Python (`scripts/venv_stamp.py`), so an accented folder name cannot crash `check_setup`; R11 07 Part 1 counts attempts, not assignments; 07 Part 4 names the unrelated failure behind its one-run gap and lists "check inside the tool" as Option E; the hooks homework Q5e says why its two arms tie.
- Advisories: visible collapsed answers, time estimates, live-mode trial counts, `PostToolUse` wording, OpenIntro provenance, README "Where this fits".

## Owner checklist

- [ ] Run `start_windows.bat` by hand on a real Windows machine before anything else: it was edited three times and has never been executed (the round 2 splice went unnoticed for that reason). Then look at the Actions tab, where the first Windows leg runs it up to step 2.
- [ ] Look at the Actions tab and get all eight jobs green (`ubuntu-latest`, `windows-latest`, `macos-latest`, `macos-15-intel`, each for `checks` and `zip_copy`). The workflow has never produced a confirmed run, and the `macos-15-intel` label is marked `TODO: verify`.
- [ ] Soften the GitHub repository description ("offline, runs on Windows and Mac") until CI is green. The builder did not run `gh repo edit`.
- [ ] Test the launchers by hand on a real Windows machine and a real Mac (Apple Silicon and Intel): double-click, the Gatekeeper path, the missing-executable-bit fallback, the long-path warning, the moved-folder rebuild, the uv installer prompt.
- [ ] Decide item 11 (Ames redistribution).
- [ ] Run `uv run python scripts/record_runs.py --spike` (3 calls, `live = true`, a key set outside the repo). Fix `build_eval/llm/adapter.py` if the stateless function-call shape differs. Every unverified field there carries `# TODO: verify 2026-12-07`.
- [ ] Extend `scripts/record_runs.py` before the full recording: it has runners for prompting, desk, hooks, snapshot, triggers and the three judge experiments only. The homework experiments report "no recorder" and exit 1. Then run the full recording on a key you choose; it resumes if interrupted.
- [ ] After real recordings exist: `scripts/make_homework_labels.py`, `scripts/build_hw04_labels.py`, `scripts/regrade.py`, `scripts/make_expected_outputs.py`, re-execute the notebooks, and re-read every Decision cell whose winner is written in prose (01 Part 3, 04 Part 4, 05 Part 4, 06 Part 4). 07 Part 4 and 08 Part 1b quote numbers from the recordings and `tests/test_decision_numbers.py` fails if they drift, but re-read their reasoning too.
- [ ] Optional, to measure a prompt rule by itself (07 Part 4): record a desk arm whose `assign_agent` does not validate coverage. Without it the notebook says honestly that the prompt-only arm was not recorded.
- [ ] Label the 24 reference items yourself (`labels/reference_labels.csv`, schema in `build_eval/evals/labels.py`; `scripts/label.py` helps).
- [ ] Step 5 final check: run the attribution scrub yourself, then `touch .attribution-pass` only when satisfied.
- [ ] Step 7 About variants (you pick), Step 8 contact block (not appended yet), Step 9 START_HERE row (suggest INT, "Applied AI & Generative AI"), Step 10 resources, Step 11 `verify_publication.sh`.
- [ ] After CI is green: click every "Open in Colab" badge once and confirm the bootstrap. The ZIP URL in each Setup cell is `https://github.com/ehcastroh-teach/AI_Build_and_Eval/archive/refs/heads/main.zip` with a `# TODO: verify` marker.
- [ ] Decide whether to split notebook 03 after Part 2 (the time estimate is 2 to 2.5 hours).

## Things the builder could not verify

- Anything on Windows or macOS (the builder had only Linux): the launchers' logic (including the new `.venv` rebuild), PowerShell and Terminal behaviour, `run_all_notebooks.py` on Windows, the CI workflow, the Intel runner label, and whether uv's Windows entry points hold the old path after a move (only the POSIX case was reproduced).
- The Gemini adapter and every SDK field name; free-tier function calling and RPM/RPD limits; thought-signature handling. The code was written from the official pages read on 2026-12-07 and cross-checked against the installed `google-genai` type definitions, never run. Live-mode trial counts (`live_trials`) were tested with a fake backend only.
- Several source pages could only be read partly or through a processed answer: `.source_cache/` files say so in their headers. Items marked `TODO: verify` in the notebooks list what to re-read: Gemini pricing and caching minimums, batch support, statsmodels `NormalIndPower` keyword names, the Claude Code hooks page (only part read, including the `PostToolUse` JSON `decision` output), Antigravity CLI hooks, Cohen 1960, Wilson 1927, Brown Cai and DasGupta 2001, Benjamini and Hochberg 1995, and OpenIntro's terms of use.
- The SVGs: two illustrators could not render them. One re-rendered its five new files in headless Chrome. Eyeball every image once.
- The time estimates are from notebook length and one offline run, not from students.
- The self-preference 2x2 from PLAN section 6 was not run (06 explains why).

## Cost note

The plan estimated about 1,450 calls plus about 170 for hooks. The generator plans 2,193 calls because the homework experiments need about 525. At roughly 2k input and 300 output tokens per call and the plan's verified 3.1 Flash-Lite price ($0.25 and $1.50 per million tokens, checked 2026-12-07) that is on the order of $2, but recompute from the prices on the day you record.

## Where things are

- `BUILD-REPORT.md`: every acceptance command, exit status, deviations and the unverified list.
- `recordings/plan.toml`: what to record, per experiment.
- `config/settings.toml`: the one live switch and the model IDs.
- `tasks/README.md`, `labels/rubric.md`, `data/DATA_NOTICE.md`.
