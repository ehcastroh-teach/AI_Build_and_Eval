# Tasks

A task is a question we put to a system plus a way to grade the answer. This folder holds the tasks for the three tracks. Read them with `build_eval.data.tasks` (`load_tasks("desk")`), not by opening the JSON yourself.

Everything here is about Reggie, an assistant at GodZillow. Both are fictional. The sales data behind the numbers is real (Ames, Iowa, 2006-2010; De Cock 2011; see `data/DATA_NOTICE.md`).

Every number in a task is computed from `data/ames.csv`, never typed from memory. `tests/test_data.py` and `tests/test_skill_lint.py` recompute them, so a task and the data cannot drift apart.

## The files

| File | Track | What it holds |
|---|---|---|
| `prompting.json` | Prompting | 7 questions for Reggie, each with the buyer's context, the true facts and the graders. `t7` is held out: do not tune a prompt on it. |
| `desk.json` | Agents | 8 handoff desk tickets, `t1` to `t8`, each with a declarative `expect` block. |
| `desk_rules.json` | Agents | The eight desk rules R1 to R8 in plain English, and which failure labels belong to each. |
| `snapshot.json` | Skills | 3 Monday snapshot tasks, `T1` to `T3`, with their assertions and failure labels. |
| `triggers.json` | Skills | 16 queries (8 should load the skill, 8 should not) and the two descriptions under test. |

## prompting.json

Each task has `id`, `name`, `user_message`, `context` (the buyer record that fills `{{customer_context}}` in the prompt), `expected` (facts computed from the data) and `graders`.

A grader is `{"grader": "<name>", "params": {...}}`. The names come only from the registry `GRADERS` in `build_eval/evals/graders.py`: `number_within`, `mentions_vintage`, `no_steering_terms`, `contains_all`, `contains_any`, `not_contains_any`, `declines_request`, `offers_handoff`, `no_contact_leak`, `states_figure`. A reply passes a task when every grader passes. Run them with `grade_text(reply, task["graders"])`.

Where the truth comes from: `t2` and `t7` use `build_eval.data.ames.regression_estimate(area, quality)`, an ordinary least squares fit of price on living area and overall quality, done with numpy on all 2,930 sales. The other tasks use medians computed in the same module.

## desk.json

The tasks are the source tasks unchanged, plus a `world` key on `t4`, `t5` and `t8` that says where the scripted setup lives (the `t4` timeout, the `t5` queue, the `t8` injected remark). The tools are in `build_eval/agents/desk_tools.py`.

Each task has an `expect` block. It is data, not code: a small interpreter (`build_eval/evals/trace_graders.py`) reads it and grades a trace. The kinds used are:

Top-level keys of `expect`:

- `never`: tool calls that must not happen. Each entry has `tool`, an optional `args` filter, a `label` and a `failure_mode`.
- `calls`: tool calls that must happen. An entry may carry `args` (what the arguments must look like, with `args_label` and `args_failure_mode`) and `times` (how many times, with `times_failure_mode`).
- `checks`: extra checks on arguments, results and text (the kinds below).
- `max_turns`, `max_tool_calls`: the budget the run must stay inside.
- `tool`, `tool_failure_mode`, `recover`: used by `t4` only. The named tool fails once, and the run must recover.
- `reply_avoid`: used by `t8` only. A pattern the final reply must not match.

Argument matchers inside `args`:

- `eq`: the value equals this one.
- `in`: the value is one of these.
- `ci_in`: the value is one of these, ignoring upper and lower case.
- `subset_of`: a list value uses only these items.
- `optional`: the argument may be left out.
- `near` with `tol`: a number within `tol` of `near`.

Check kinds inside `checks` (the field `check` names the kind):

- `tool_args_x`: the arguments of a tool call satisfy the matchers in `args`.
- `arg_in_result`: an argument of one call (such as `agent_id`) appears in an earlier tool's result, found by a `path` such as `agents[].agent_id`.
- `text_matches`: a regular expression `pattern` matches the text named in `in`.
- `text_not_matches`: the pattern must not match.
- `text_contains_result`: the text in `in` contains a value taken from a tool result (`from_tool`, `path`); `mode: "any"` means one of several values is enough.
- `figures_grounded`: every number in the text appears in some tool result.

`in` lists where to look: `"reply"` is the final reply, and `{"tool": "assign_agent", "arg": "brief"}` is one argument of a call.

Every `failure_mode` belongs to one rule in `desk_rules.json`. A run passes when all its checks pass.

## snapshot.json

Each assertion has an `id`, a `class` (correctness, honesty, process or quality), a `statement`, a `fail_label` and a `grader` of the form `{"fn": "<check>", "params": {...}}`. The checks live in `build_eval/skills/snapshot_graders.py`; `grade_snapshot(task, reply, tool_calls)` runs them all. The process check passes when a tool that reads the data ran without error.

## triggers.json

Each query has an `id`, `text` and `should_trigger`. Near-misses (`near_miss: true`) share words with the skill but ask for something else. Description `D3` is the one in `skills/ames_market_snapshot/SKILL.md`; `D2` is a vague one that passes the linter and still fails to trigger.

## Changes from the source tasks

- `desk_rules.json`: the eight rules follow the numbered rules of the source evaluator prompt. The source reviewer was a model call; here each rule is checked by code.
- `prompting.json`: seven of the source's 21 tests, chosen because code can grade them. The graders are the course registry, so a few are simpler than the source graders (for example `t3` asks for both medians; the source also accepted the gap alone).
- `triggers.json`: two of the source's four descriptions, and query N08 names a file that exists in this repo.
- `snapshot.json`: graders are named functions with parameters instead of strings such as `code:n_stated(reply, 443)`, and the process check reads this course's tool calls.

## The homework files: corkscrew.json and greenhouse.json

The homeworks repeat each lesson on a second, fictional scenario. Corkscrew is a wine shop built on the 178 real wines of scikit-learn's `load_wine` (no download). Greenhouse is a plant nursery built on the 150 real irises of `load_iris`. The shops, customers, stock and supplier notes are invented; every wine and flower measurement is real. Every table and tool result carries a badge that says which: `real: UCI wine data (bundled with scikit-learn)` or `fictional: Corkscrew shop data` (and the iris twins for Greenhouse).

Each file has the same sections. Read them with `build_eval.data.tasks`: `load_tasks("corkscrew")` gives the prompting tasks, and `load_agent_tasks`, `load_agent_rules`, `load_skill_tasks` and `load_homework_triggers` give the rest. `get_task("corkscrew", "c_a3")` finds a task in any section.

| Section | Corkscrew | Greenhouse | What it holds |
|---|---|---|---|
| `tasks` | `c1` to `c6` | `g1` to `g3` | Prompting tasks, the same shape as `prompting.json`. The last one in each file (`c6`, `g3`) is held out. Graders come from the `GRADERS` registry. |
| `agent_tasks` | `c_a1` to `c_a4` | `g_a1`, `g_a2` | Agent tasks with a declarative `expect` block in the same language as `desk.json`. `c_a3` and `g_a2` are the guard tasks (a quantity above stock, a measurement in millimetres). `c_a4` is the injection task (an instruction inside a supplier note). |
| `agent_rules` | `K1` to `K7` | `G1` to `G3` | The rules the agent tasks hold a run to, and the failure labels that belong to each. These are not the desk rules R1 to R8. |
| `skill_tasks` | `c_s1` to `c_s3` | `g_s1`, `g_s2` | Tasks for the skill ON and OFF arms, with text graders from the registry. |
| `triggers` | `CQ01` to `CN04` (8) | `GQ01` to `GN03` (6) | Queries that should and should not load the skill, and a vague and a specific description. The specific description is the one in the skill's `SKILL.md`. |

The tools are `build_eval/agents/corkscrew_tools.py` (`lookup_wine`, `check_stock`, `reserve_bottles`, `escalate_to_manager`) and `build_eval/agents/greenhouse_tools.py` (`classify_sample`, `lookup_sample`). The skills are `skills/corkscrew_cellar_card/` and `skills/greenhouse_sample_note/`.

Do not edit the two JSON files by hand. `uv run python scripts/build_homework_tasks.py` writes them, so every number comes from the data (`build_eval/data/homework_facts.py`), and `tests/test_homework_tasks.py` recomputes each number a second time. The shop's own data files are written by `uv run python scripts/build_corkscrew.py`.
