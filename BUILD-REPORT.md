# BUILD-REPORT

Local build of `AI_Build_and_Eval` (package `build_eval`), pipeline Steps 1-5 only. Built 2026-12-07 on Linux (NixOS, uv 0.11, Python 3.12.13 managed by uv). Nothing was pushed, no remote exists, `.attribution-pass` was not created, and no model API was called at any point. `$SK` below means the skill's scripts folder `~/.claude/skills/ehcastroh-teach-skill/scripts`. Every acceptance command in the main table ran with `GEMINI_API_KEY` and `GOOGLE_API_KEY` removed from the environment.

## What was built

- 9 lesson notebooks: `orientation`, `01_prompting_with_gemini`, `02_code_graders_and_small_samples`, `03_agents_tool_loop`, `04_human_labels_and_agreement`, `05_skills_as_folders`, `06_llm_judge_calibration`, `07_hooks_and_guardrails`, `08_eval_suite_capstone`.
- 8 paired homeworks (`<stem>_homework.ipynb`, Corkscrew wine shop, then a Greenhouse iris transfer section) with 139 expected-output images in `assets/`.
- Package `build_eval/`: `llm/` (replay, live, adapter, hooked client), `evals/` (graders, trace graders, stats, labels, judge, calibrate, report), `agents/` (loop, trace, ladder, desk, Corkscrew and Greenhouse worlds), `skills/` (loader, lint, triggers), `hooks/` (registry, guards, observers, evaluate, presets), `privacy.py`, `prompting/`, `data/`, `homework/`, `check_setup.py`.
- 20 illustrative recording files (2,193 records), `recordings/plan.toml`, `recordings/MANIFEST.json`, labels, tasks, prompts, three skills, data fixtures.
- Scripts, launchers (`start_windows.bat`, `start_mac.command`), CI workflow, LICENSE and LICENSE-CONTENT, README, HANDOFF, 9 hero banners and 11 diagrams (SVG).
- 1,127 tests in 42 files.
- Git history: T0 init, one commit per wave and step boundary, a rename commit (pase to build_eval, old repo name to AI_Build_and_Eval, Intel-safe pins), the step 3-5 commit, and a docs commit for this file and HANDOFF.

## Delegation

The skill names teach-authoring-agent, teach-illustrator-agent and teach-ops-agent. The Agent tool worked, so I used:
- `teach-illustrator-agent` (real) for every SVG (three runs).
- `teach-scoping-agent` (real) for the Step 2A scope verdicts, folded into the build as an addendum (kept in the builder's scratchpad, not shipped).
- Sonnet general-purpose agents following the teach-authoring and teach-ops role text for all code, notebook and README work. `teach-authoring-agent` has no Bash tool, so it cannot build, run or test notebooks and code. `teach-ops-agent` is pinned to Haiku, which the owner's review-loop rule keeps out of build loops. Commits and gate runs were done by me (the orchestrating builder), not by a teach-ops-agent.
- The Opus reviewer (fresh context) has not run; this build is the builder's round 0.

## Acceptance commands and results

Run on the committed tree with a clean working tree before and after, so the "byte-stable" rows (fixtures, recordings, regrade) prove the generators are deterministic and `git status` stayed clean. Exit 0 means the command passed.

| Check | Command | Exit | Secs | Last line |
|---|---|---|---|---|
| uv sync | `uv sync --frozen` | 0 | 0 | Checked 130 packages in 0.86ms |
| dependency contract | `bash $SK/check_dependency_contract.sh .` | 0 | 0 | PASS - dependency contract satisfied (toolchain and project layers are separate). |
| check_dependencies (copied script) | `uv run python scripts/check_dependencies.py` | 0 | 0 | Dependency contract: OK (layout, interpreter, imports, stale-refs, installers) |
| pytest (whole suite) | `uv run pytest -q` | 0 | 201 | ...............................................                          [100%] |
| fixtures stable (--check) | `uv run python scripts/build_fixtures.py --check` | 0 | 0 | desk fixtures: up to date |
| fixtures rebuild | `uv run python scripts/build_fixtures.py` | 0 | 0 | wrote data/desk/roster.json (1.9 KB) |
| fixtures byte-stable | `hash before/after rebuild cc82b451d29696ae / cc82b451d29696ae` | 0 | 0 |  |
| recordings generator | `uv run python scripts/make_illustrative_recordings.py` | 0 | 5 | PASS - 20 experiment(s) built, 2193 illustrative records |
| recordings byte-stable | `hash before/after regenerate 607f81791af3f68d / 607f81791af3f68d` | 0 | 0 |  |
| check_recordings | `uv run python scripts/check_recordings.py` | 0 | 0 | PASS - 2193 records in 20 file(s) are schema-valid |
| regrade run 1 | `uv run python scripts/regrade.py` | 0 | 4 | PASS - 20 experiment(s) regraded, 7556 rows written to results.csv |
| regrade run 2 | `uv run python scripts/regrade.py` | 0 | 4 | PASS - 20 experiment(s) regraded, 7556 rows written to results.csv |
| regrade byte-identical | `results.csv equal across two runs` | 0 | 0 |  |
| expected-output images current | `uv run python scripts/make_expected_outputs.py --check` | 0 | 9 | PASS - 139 image(s) are current |
| validate_notebook 01_prompting_with_gemini.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 02_code_graders_and_small_samples.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 03_agents_tool_loop.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 04_human_labels_and_agreement.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 05_skills_as_folders.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 06_llm_judge_calibration.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 07_hooks_and_guardrails.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook 08_eval_suite_capstone.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook agents_tool_loop_homework.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook code_graders_and_small_samples_homework.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook eval_suite_capstone_homework.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook hooks_and_guardrails_homework.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook human_labels_and_agreement_homework.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook llm_judge_calibration_homework.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook orientation.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] kernel metadata: ok |
| validate_notebook prompting_with_gemini_homework.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] no API key literals: ok |
| validate_notebook skills_as_folders_homework.ipynb | `uv run python $SK/validate_notebook.py /home/elcasnix/Projects/ehcastroh-teach/AI_Prompts_A...` | 0 | 0 |   [PASS] no API key literals: ok |
| check_source_citations | `python3 $SK/check_source_citations.py .` | 0 | 0 | PASS - all notebooks have Sources Consulted with URLs and dates. |
| check_cross_platform | `python3 -I $SK/check_cross_platform.py .` | 0 | 1 | PASS - the repo runs from a clean clone on Windows, macOS and Linux as far as a static check can tell |
| check_illustrations | `bash $SK/check_illustrations.sh .` | 0 | 0 | PASS - illustrations meet spec. |
| check_image_paths | `bash $SK/check_image_paths.sh .` | 0 | 0 | PASS - all image paths resolve and contact thumbnail is present. |
| check_no_emdash | `bash $SK/check_no_emdash.sh .` | 0 | 0 | PASS - no em-dashes found. |
| check_portability | `uv run python scripts/check_portability.py` | 0 | 0 | PASS - names, paths, line endings, secrets and wheels look portable. |
| check_setup (no key) | `uv run python -m build_eval.check_setup` | 0 | 1 | Result: all hard checks passed. You are ready to open orientation.ipynb. |
| check_guards | `uv run python scripts/check_guards.py` | 0 | 2 | PASS - all 82 fixture cases of 5 guards behave as written |
| run_eval all | `uv run python scripts/run_eval.py all` | 0 | 2 | PASS - report card for 6 comparisons plus the judge (illustrative data) |
| run_eval plan | `uv run python scripts/run_eval.py plan --p0 0.7 --p1 0.9` | 0 | 2 | PASS - 67 trials per arm to tell 0.7 from 0.9 |
| --help check_guards | `uv run python scripts/check_guards.py --help` | 0 | 1 | fixtures. |
| --help label | `uv run python scripts/label.py --help` | 0 | 1 | Exit codes: 0 saved, 1 problem with the data, 2 usage error. |
| --help judge_calibrate | `uv run python scripts/judge_calibrate.py --help` | 0 | 1 | Exit codes: 0 ok, 1 problem with the data, 2 usage error or unreadable labels. |
| --help record_runs | `uv run python scripts/record_runs.py --help` | 0 | 0 | usage error. |
| --help regrade | `uv run python scripts/regrade.py --help` | 0 | 1 | Exit codes: 0 ok, 1 problems with the data, 2 could not run. |
| --help run_eval | `uv run python scripts/run_eval.py --help` | 0 | 1 | Exit codes: 0 ok, 1 problems with the data, 2 usage error. |
| --help check_recordings | `uv run python scripts/check_recordings.py --help` | 0 | 0 | PASS - no recordings to validate |
| --help check_portability | `uv run python scripts/check_portability.py --help` | 0 | 0 |   --root ROOT  repo root (default: this repo) |
| --help run_all_notebooks | `uv run python scripts/run_all_notebooks.py --help` | 0 | 0 |   --fail-fast           stop at the first failing notebook |
| --help make_expected_outputs | `uv run python scripts/make_expected_outputs.py --help` | 0 | 1 | run. |
| --help make_illustrative_recordings | `uv run python scripts/make_illustrative_recordings.py --help` | 0 | 0 | Exit codes: 0 ok, 1 problems found, 2 could not run. |
| sh -n start_mac.command | `sh -n start_mac.command` | 0 | 0 |  |
| start_windows.bat CRLF | `129 CRLF, 0 bare LF` | 0 | 0 |  |
| start_mac.command LF | `0 CR bytes` | 0 | 0 |  |
| execute_notebooks.sh (nbconvert, clean kernel) | `uv run bash $SK/execute_notebooks.sh .` | 0 | 100 | PASS - every notebook executes clean. |
| run_all_notebooks.py (socket-blocked offline) | `uv run python scripts/run_all_notebooks.py` | 0 | 81 | PASS - every notebook executes clean. |


Additional runs:

Clean clone and unzipped-copy runs (T11), at commit 3cc4dd0. The zip came from `git archive` and was extracted with Python's `zipfile` (no executable bits, like a browser download) into `Downloads/AI_Build_and_Eval-main/AI_Build_and_Eval-main`, with no API key in the environment. The only later commit adds these rows to this file.

| Copy | Command | Exit | Last line |
|---|---|---|---|
| clean clone | `uv sync --frozen` | 0 |  + wrapt==2.5.2 |
| clean clone | `uv run python -m build_eval.check_setup` | 0 | Result: all hard checks passed. You are ready to open orientation.ipynb. |
| clean clone | `uv run bash $SK/execute_notebooks.sh .` | 0 | PASS - every notebook executes clean. |
| clean clone | `uv run python scripts/run_all_notebooks.py` | 0 | PASS - every notebook executes clean. |
| clean clone | `uv run pytest -q` | 0 | ...............................................                          [100%] |
| clean clone | `uv run python scripts/check_portability.py` | 0 | PASS - names, paths, line endings, secrets and wheels look portable. |
| unzipped copy, deep path, no exec bits | `uv sync --frozen` | 0 |  + wrapt==2.5.2 |
| unzipped copy, deep path, no exec bits | `uv run python -m build_eval.check_setup` | 0 | Result: all hard checks passed. You are ready to open orientation.ipynb. |
| unzipped copy, deep path, no exec bits | `uv run bash $SK/execute_notebooks.sh .` | 0 | PASS - every notebook executes clean. |
| unzipped copy, deep path, no exec bits | `uv run python scripts/run_all_notebooks.py` | 0 | PASS - every notebook executes clean. |
| unzipped copy, deep path, no exec bits | `uv run pytest -q` | 0 | ...............................................                          [100%] |
| unzipped copy, deep path, no exec bits | `uv run python scripts/check_portability.py` | 0 | PASS - names, paths, line endings, secrets and wheels look portable. |


Gates that run inside `check_portability.py` rather than as separate rows: case-insensitive collisions, Windows reserved names and illegal characters, path length (longest path `AI_Build_and_Eval/recordings/hooks_and_guardrails_homework/corkscrew_reserve_guarded.jsonl`, 90 characters against the limit of 100), symlinks, line endings, key literals, and wheels (every binary package in `uv.lock` has macOS x86_64 or universal2, arm64 or universal2, win_amd64 and manylinux x86_64 wheels).

Final Step 1 audit: `audit_repo.sh` on a fresh `git archive` extraction (no `.venv`; with a `.venv` present the script lists third-party files as naming violations) returned `PASS - structure and naming look clean`. All eight lesson notebooks are paired with a homework, the orientation notebook is present, no naming violations. The very first audit (empty repo, Step 1 proper) was saved to the builder's scratchpad.

## Deviations from the plan

1. Renamed during the build on the owner's instruction: `pase` to `build_eval`, `AI_Prompts_Agents_Skills_Evals` to `AI_Build_and_Eval`. The folder on disk keeps the old name until the owner renames it.
2. Addendum A implemented: hooks package, always-on privacy guard, new notebook 07 and hooks homework, capstone renumbered to 08, new scripts `check_guards.py`, `label.py`, `judge_calibrate.py`, `record_runs.py` changed as specified.
3. Ladder step 6 uses a deterministic code check and a repair message (`repair_check`, no second model call) instead of the source's model evaluator.
4. Ladder step 1 uses the terse tool declarations from the source's A0, because the source's A1 declarations equal A3 and would erase the step 1 versus step 3 contrast.
5. `LiveClient` and the throttle live in `build_eval/llm/live.py`, not in `replay.py`.
6. The judge experiment has 288 records, not 144, because each call judges one criterion. Homework experiments total about 525 calls, so the whole plan is 2,193 calls, above the plan's estimate. The cost note is in HANDOFF.
7. Homework image names are `assets/hwNN_qNx_expected.png` (not `qNx_expected.png`) so eight homeworks can share `assets/`.
8. `requires-python` is `>=3.12,<3.13`; `uv` constraints pin `cryptography<46` and `argon2-cffi-bindings<26` to keep Intel macOS wheels; `ipython` is declared because notebooks import it.
9. Some Decision winners are written in prose (01 Part 3, 04 Part 4, 05 Part 4, 06 Part 4, 08 Part 4). The evidence tables are generated by code, but the prose must be re-read against real recordings.
10. `record_runs.py` has no recorder for the homework experiments yet (see HANDOFF).
11. Homework titles equal the lesson titles exactly, per the scope verdict.
12. Tests include payload-builder tests for the Gemini adapter that use plain objects and never call the SDK.
13. Step 5 Part A: institution-named source labels in ported-file headers (the author's earlier repo names) were replaced with neutral wording, and the recordings were regenerated because one label sat inside a recorded skill text. A copyright line naming the author remains in `LICENSE` and is flagged in HANDOFF.

## What was NOT verified

- Windows and macOS behaviour of anything: launchers, uv installers, PowerShell, Gatekeeper, `run_all_notebooks.py` on Windows. Only static checks ran (`sh -n`, CRLF byte counts, the portability script, the wheel table).
- The CI workflow. It never ran; the `macos-15-intel` label is marked `TODO: verify`.
- Colab: the ZIP bootstrap and the badges.
- The Gemini adapter and live mode: never executed. SDK field names carry `TODO: verify 2026-12-07`.
- `record_runs.py` against an API: only its refusal paths were tested.
- SVG rendering: only five new or changed images were rendered in a browser. The rest were checked by XML parse and text-width calculation.
- Pedagogy end to end: the builder checked structure, execution and a scan for hard-coded results, not whether a sophomore finds every cell clear. The reviewer should read the notebooks, and time notebooks 03 and 07 (they may exceed 90 minutes).
- Source pages: several were read through a processed answer only. Each notebook marks unverified claims.
- Any property of real Gemini output: every number in the recordings is illustrative by construction.
