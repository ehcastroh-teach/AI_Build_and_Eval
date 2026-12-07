# BUILD-REPORT

Build and review record for `AI_Build_and_Eval` (package `build_eval`). The repository is public (`ehcastroh-teach/AI_Build_and_Eval`). It was built on Linux (NixOS, uv 0.11, Python 3.12.13 managed by uv) through pipeline Steps 1-5, pushed, and then reviewed. No model API was called at any point, and every acceptance command below ran with `GEMINI_API_KEY` and `GOOGLE_API_KEY` removed from the environment. `.attribution-pass` was not created.

## Review loop

| Round | Who | Result |
|---|---|---|
| 0 | Sonnet builder | The build described below, pushed as `ab3b9a6`. |
| 1 | Opus reviewer, fresh context | Verdict: revise. Eight Required findings (R1 to R8), thirteen advisories, five nits. |
| 2 | Sonnet builder | All eight Required findings and the cheap advisories fixed on the `review-fixes` branch (not pushed by the builder). |
| 2 | Opus reviewer, fresh context | R1 to R8 closed, but three new Required findings: R9 (`start_windows.bat` never opened JupyterLab and jumped to a missing label), R10 (an accented folder name crashed `check_setup`), R11 (07 Part 1 said runs "assigned" an agent that Part 4 says can never be assigned). |
| 3 | Sonnet builder | R9, R10, R11 and the two advisories (07 Part 4 attribution and Option E, hooks homework Q5e) fixed on the same branch. Commands below ran at the head of that branch. |

A loop runs at most three rounds and a round runs only while the latest review has an open Required finding. The next step is the round 2 review.

## What was built

- 9 lesson notebooks: `orientation`, `01_prompting_with_gemini`, `02_code_graders_and_small_samples`, `03_agents_tool_loop`, `04_human_labels_and_agreement`, `05_skills_as_folders`, `06_llm_judge_calibration`, `07_hooks_and_guardrails`, `08_eval_suite_capstone`.
- 8 paired homeworks (`<stem>_homework.ipynb`, Corkscrew wine shop, then a Greenhouse iris transfer section) with 139 expected-output images in `assets/`.
- Package `build_eval/`: `llm/` (replay, live, adapter, hooked client), `evals/` (graders, trace graders, stats, labels, judge, calibrate, report), `agents/` (loop, trace, ladder, desk, Corkscrew and Greenhouse worlds), `skills/` (loader, lint, triggers), `hooks/` (registry, guards, observers, evaluate, presets), `privacy.py`, `prompting/`, `data/`, `homework/`, `check_setup.py`.
- 20 illustrative recording files (2,193 records), `recordings/plan.toml`, `recordings/MANIFEST.json`, labels, tasks, prompts, three skills, data fixtures.
- `example/`: an end-to-end run (a request becomes a checked dashboard) with its own tests.
- Scripts, launchers (`start_windows.bat`, `start_mac.command`), CI workflow, LICENSE and LICENSE-CONTENT, README, HANDOFF, 9 hero banners and 11 diagrams (SVG).

## Delegation

The build used specialist agents where they could do the work: an illustrator agent for every SVG, a scoping agent for the Step 2A scope verdicts (kept in the builder's scratchpad, not shipped), and general-purpose Sonnet agents for code, notebook and README work, because the authoring agent has no shell and so cannot run or test notebooks and code. Commits and gate runs were done by the orchestrating builder. Under the owner's review-loop rule the builder is Sonnet at high effort and the reviewer is Opus at high effort.

## Acceptance commands and results

All rows ran at the head of the `review-fixes` branch, from a clean working tree except for the two documents (this file and `HANDOFF.md`), with no API key in the environment. Exit 0 means the command passed. The generator rows run the generator twice; the "tree clean after generators" row shows `git status` is clean afterwards, which proves they are byte-stable.

| Check | Command | Exit | Secs | Last line |
|---|---|---|---|---|
| uv sync | `uv sync --frozen` | 0 | 0 | Checked 130 packages in 0.66ms |
| dependency contract | `bash <teach-skill>/scripts/check_dependency_contract.sh .` | 0 | 1 | PASS - dependency contract satisfied (toolchain and project layers are separate). |
| check_dependencies | `uv run python scripts/check_dependencies.py` | 0 | 0 | Dependency contract: OK (layout, interpreter, imports, stale-refs, installers) |
| check_portability | `uv run python scripts/check_portability.py` | 0 | 0 | PASS - names, paths, line endings, secrets and wheels look portable. |
| check_no_emdash | `bash <teach-skill>/scripts/check_no_emdash.sh .` | 0 | 0 | PASS - no em-dashes found. |
| check_source_citations | `python3 <teach-skill>/scripts/check_source_citations.py .` | 0 | 0 | PASS - all notebooks have Sources Consulted with URLs and dates. |
| check_cross_platform | `python3 -I <teach-skill>/scripts/check_cross_platform.py .` | 0 | 1 | PASS - the repo runs from a clean clone on Windows, macOS and Linux as far as a static check can tell |
| check_illustrations | `bash <teach-skill>/scripts/check_illustrations.sh .` | 0 | 0 | PASS - illustrations meet spec. |
| check_image_paths | `bash <teach-skill>/scripts/check_image_paths.sh .` | 0 | 0 | PASS - all image paths resolve and contact thumbnail is present. |
| validate_notebook 01_prompting_with_gemini.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py 01_prompting_with_gemini.ipynb` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 02_code_graders_and_small_samples.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py 02_code_graders_and_small_samples.ipynb` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 03_agents_tool_loop.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py 03_agents_tool_loop.ipynb` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 04_human_labels_and_agreement.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py 04_human_labels_and_agreement.ipynb` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 05_skills_as_folders.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py 05_skills_as_folders.ipynb` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 06_llm_judge_calibration.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py 06_llm_judge_calibration.ipynb` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 07_hooks_and_guardrails.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py 07_hooks_and_guardrails.ipynb` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 08_eval_suite_capstone.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py 08_eval_suite_capstone.ipynb` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook agents_tool_loop_homework.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py agents_tool_loop_homework.ipynb` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook code_graders_and_small_samples_homework.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py code_graders_and_small_samples_homework.ipynb` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook eval_suite_capstone_homework.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py eval_suite_capstone_homework.ipynb` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook hooks_and_guardrails_homework.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py hooks_and_guardrails_homework.ipynb` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook human_labels_and_agreement_homework.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py human_labels_and_agreement_homework.ipynb` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook llm_judge_calibration_homework.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py llm_judge_calibration_homework.ipynb` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook orientation.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py orientation.ipynb` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook prompting_with_gemini_homework.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py prompting_with_gemini_homework.ipynb` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook skills_as_folders_homework.ipynb | `uv run python <teach-skill>/scripts/validate_notebook.py skills_as_folders_homework.ipynb` | 0 | 0 |   [PASS] no API key literals: ok |
| check_setup | `uv run python -m build_eval.check_setup` | 0 | 1 | Result: all hard checks passed. You are ready to open orientation.ipynb. |
| check_guards | `uv run python scripts/check_guards.py` | 0 | 2 | PASS - all 82 fixture cases of 5 guards behave as written |
| check_recordings | `uv run python scripts/check_recordings.py` | 0 | 0 | PASS - 2193 records in 20 file(s) are schema-valid |
| run_eval all | `uv run python scripts/run_eval.py all` | 0 | 2 | PASS - report card for 6 comparisons plus the judge (illustrative data) |
| run_eval hooks | `uv run python scripts/run_eval.py hooks` | 0 | 2 | PASS - guarded 31 of 32, unguarded step 6 30 of 32 (illustrative data) |
| run_eval plan | `uv run python scripts/run_eval.py plan --p0 0.7 --p1 0.9` | 0 | 2 | PASS - 67 trials per arm to tell 0.7 from 0.9 |
| --help check_guards | `uv run python scripts/check_guards.py --help` | 0 | 0 | fixtures. |
| --help label | `uv run python scripts/label.py --help` | 0 | 1 | Exit codes: 0 saved, 1 problem with the data, 2 usage error. |
| --help judge_calibrate | `uv run python scripts/judge_calibrate.py --help` | 0 | 1 | Exit codes: 0 ok, 1 problem with the data, 2 usage error or unreadable labels. |
| --help record_runs | `uv run python scripts/record_runs.py --help` | 0 | 0 | usage error. |
| --help regrade | `uv run python scripts/regrade.py --help` | 0 | 1 | Exit codes: 0 ok, 1 problems with the data, 2 could not run. |
| --help run_eval | `uv run python scripts/run_eval.py --help` | 0 | 0 | Exit codes: 0 ok, 1 problems with the data, 2 usage error. |
| --help check_recordings | `uv run python scripts/check_recordings.py --help` | 0 | 0 | PASS - no recordings to validate |
| --help check_portability | `uv run python scripts/check_portability.py --help` | 0 | 0 |   --root ROOT  repo root (default: this repo) |
| --help run_all_notebooks | `uv run python scripts/run_all_notebooks.py --help` | 0 | 0 |   --fail-fast           stop at the first failing notebook |
| --help make_expected_outputs | `uv run python scripts/make_expected_outputs.py --help` | 0 | 1 | run. |
| --help make_illustrative_recordings | `uv run python scripts/make_illustrative_recordings.py --help` | 0 | 0 | Exit codes: 0 ok, 1 problems found, 2 could not run. |
| sh -n start_mac.command | `sh -n start_mac.command` | 0 | 0 |  |
| fixtures --check | `uv run python scripts/build_fixtures.py --check` | 0 | 0 | desk fixtures: up to date |
| fixtures rebuild | `uv run python scripts/build_fixtures.py` | 0 | 0 | wrote data/desk/roster.json (1.9 KB) |
| recordings generator run 1 | `uv run python scripts/make_illustrative_recordings.py` | 0 | 5 | PASS - 20 experiment(s) built, 2193 illustrative records |
| recordings generator run 2 | `uv run python scripts/make_illustrative_recordings.py` | 0 | 4 | PASS - 20 experiment(s) built, 2193 illustrative records |
| regrade run 1 | `uv run python scripts/regrade.py` | 0 | 3 | PASS - 20 experiment(s) regraded, 7764 rows written to results.csv |
| regrade run 2 | `uv run python scripts/regrade.py` | 0 | 4 | PASS - 20 experiment(s) regraded, 7764 rows written to results.csv |
| regrade byte-identical | `cmp <scratch>/results1.csv cache/results.csv` | 0 | 0 |  |
| expected images current (--check) | `uv run python scripts/make_expected_outputs.py --check` | 0 | 9 | PASS - 139 image(s) are current |
| expected images rebuild | `uv run python scripts/make_expected_outputs.py` | 0 | 8 | PASS - 139 image(s) written to assets/ |
| tree clean after generators | `bash -c cd '.' && s=$(git status --short / grep -v '^ M BUILD-REPORT.md\/^ M HANDOFF.md\/^ M README.md' ); test -z "$s" && echo 'clean (only docs differ)' // { echo "$s"; exit 1; }` | 0 | 0 | clean (only docs differ) |
| pytest (whole suite, incl. example/tests) | `uv run pytest -q` | 0 | 194 | ........................                                                 [100%] |
| execute_notebooks.sh (nbconvert, clean kernel) | `uv run bash <teach-skill>/scripts/execute_notebooks.sh .` | 0 | 92 | PASS - every notebook executes clean. |
| run_all_notebooks.py (socket-blocked offline) | `uv run python scripts/run_all_notebooks.py` | 0 | 73 | PASS - every notebook executes clean. |

Offline execution time of each notebook in the socket-blocked run (seconds, on this Linux machine; reading and thinking time is what the "Time:" lines in the notebooks estimate): orientation 3.1, 01 3.4, 02 5.3, 03 7.9, 04 2.4, 05 5.0, 06 3.4, 07 10.5, 08 20.9, each homework 1.2 to 1.5.

Earlier, at the round 0 commit (`3cc4dd0`), the same checks were also run from a clean clone and from an unzipped copy in a deep Downloads-style path without executable bits (`uv sync --frozen`, `check_setup`, both notebook runners, `pytest`, `check_portability`): all exit 0. That ZIP simulation used `git archive` and Python's `zipfile`, so it did not exercise a Finder double-click or a real browser download.

## Round 2 reproductions (Linux only)

Each Required finding that described a failure was reproduced in a copy of the repository first, then re-checked after the fix.

| Finding | Reproduction | Before | After |
|---|---|---|---|
| R2 moved folder | copy, `uv sync --frozen`, move the folder, then `uv sync --frozen`, `check_setup`, `uv run jupyter lab` | sync exit 0, `check_setup` exit 0, `uv run jupyter lab` fails: `.venv/bin/jupyter: line 2: <old path>/.venv/bin/python: No such file or directory` | `check_setup` reports "The .venv points at another folder" with the fix; `sh start_mac.command` in the moved copy prints "being rebuilt for this one", reaches step 3 and JupyterLab serves (stopped by a timeout); a third run in the same place does not rebuild |
| R7 example sample | copy, edit `example/prompt.txt`, `uv run python example/run.py`; same with an email address added | the committed sample files were deleted (`D example/out/...`) | exit 2 (no recording) and exit 1 (privacy guard), `example/out` byte-identical in both |
| R9 launcher labels | `check_portability.py` with the new label gate, on the round 2 `start_windows.bat` | not run (the file cannot run on Linux) | the gate reports `:fail_check` twice and `goto :fail_venv` with no label; after the fix every label exists once. The flow is traced line by line in the commit message. Never run on Windows |
| R10 accented folder | `check_environment_location` with a `D:\\cours\\José\\course` stamp encoded in cp850 | `UnicodeDecodeError: utf-8 codec can't decode byte 0x82`, uncaught | a warning (unknown stamp), no crash; the Windows launcher now writes and compares the stamp from Python (`scripts/venv_stamp.py`) |
| R6 grading | replay the recorded step-6 and guarded desk arms, grade both ways | R7 kept 31 of 32 against 32 of 32, because a hook-blocked attempt did not count and a tool-refused one did | both arms graded the same two ways, see `07` Part 4 and the commit message of the R6 data commit |

## Gates that run inside `check_portability.py`

Batch file labels (new in round 3: every `goto :X` in a `.bat` file needs exactly one `:X` label), case-insensitive collisions, Windows reserved names and illegal characters, path length (limit 100 characters including the repo folder name), symlinks, line endings, key literals, executable mode of `*.command` files in git (new in round 2, skipped outside a git checkout), home-directory paths in committed text (new in round 2), and wheels (every binary package in `uv.lock` has macOS x86_64 or universal2, arm64 or universal2, win_amd64 and manylinux x86_64 wheels).

## Deviations from the plan

1. Renamed during the build on the owner's instruction: `pase` to `build_eval`, `AI_Prompts_Agents_Skills_Evals` to `AI_Build_and_Eval`.
2. Addendum A implemented: hooks package, always-on privacy guard, new notebook 07 and hooks homework, capstone renumbered to 08, new scripts `check_guards.py`, `label.py`, `judge_calibrate.py`, `record_runs.py` changed as specified.
3. Ladder step 6 uses a deterministic code check and a repair message (`repair_check`, no second model call) instead of the source's model evaluator.
4. Ladder step 1 uses the terse tool declarations from the source's A0, because the source's A1 declarations equal A3 and would erase the step 1 versus step 3 contrast.
5. `LiveClient` and the throttle live in `build_eval/llm/live.py`, not in `replay.py`.
6. The judge experiment has 288 records, not 144, because each call judges one criterion. Homework experiments total about 525 calls, so the whole plan is 2,193 calls, above the plan's estimate. The cost note is in HANDOFF.
7. Homework image names are `assets/hwNN_qNx_expected.png` so eight homeworks can share `assets/`.
8. `requires-python` is `>=3.12,<3.13`; `uv` constraints pin `cryptography<46` and `argon2-cffi-bindings<26` to keep Intel macOS wheels; `ipython` is declared because notebooks import it.
9. Some Decision winners are written in prose (01 Part 3, 04 Part 4, 05 Part 4, 06 Part 4, 08 Part 4). The evidence tables are generated by code, but the prose must be re-read against real recordings. In round 1 one of them (08 Part 1b) disagreed with its own evidence; it was fixed in round 2 and, like 07 Part 4, now quotes numbers that `tests/test_decision_numbers.py` recomputes.
10. `record_runs.py` has no recorder for the homework experiments yet (see HANDOFF).
11. Homework titles equal the lesson titles exactly, per the scope verdict.
12. Tests include payload-builder tests for the Gemini adapter that use plain objects and never call the SDK.
13. Institution-named source labels in ported-file headers (the author's earlier repo names) were replaced with neutral wording, and the recordings were regenerated because one label sat inside a recorded skill text. A copyright line naming the author remains in `LICENSE` and `LICENSE-CONTENT`.
14. (round 2) The self-preference 2x2 from PLAN section 6 is not run (06 explains why).
15. (round 2) Attempt and effect grading: `grade_trace(..., effects_only=...)`. By default a forbidden call counts as an attempt however it ended (ran, tool-refused, hook-blocked); `effects_only=True` counts only calls that went through. The guarded desk recording was regenerated (the model now attempts the injection as often as at step 6), `results.csv` has an `ALL_effects` row, and three homework images changed (`hw07_q3a`, `q3b`, `q5e`). The hooks homework grades both arms on effects.

## What was NOT verified

- Windows and macOS behaviour of anything: `start_windows.bat` was edited three times without ever being run (round 3 added a label gate and a trace of its control flow, and a CI step that runs it up to step 2, never executed), launchers (including the new `.venv` rebuild), uv installers, PowerShell, Gatekeeper, a Finder double-click on the executable `.command`, `run_all_notebooks.py` on Windows. Only static checks ran (`sh -n`, CRLF byte counts, the portability script, the wheel table), plus the POSIX launcher on Linux.
- The CI workflow. No run has been confirmed; the `macos-15-intel` label is marked `TODO: verify`.
- Colab: the ZIP bootstrap and the badges.
- The Gemini adapter and live mode: never executed against the API. SDK field names carry `TODO: verify 2026-12-07`. `live_trials` was tested with a fake backend only.
- `record_runs.py` against an API: only its refusal paths were tested.
- SVG rendering: only five new or changed images were rendered in a browser. The rest were checked by XML parse and text-width calculation.
- Pedagogy end to end: structure, execution and a scan for hard-coded results were checked, and the round 1 reviewer read the notebooks, but no student has used them. The time estimates come from notebook length and an offline run.
- Source pages: several were read through a processed answer only. Each notebook marks unverified claims (for example the Claude Code `PostToolUse` JSON `decision` output and OpenIntro's terms of use).
- Any property of real Gemini output: every number in the recordings is illustrative by construction.
