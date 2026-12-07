"""Solutions and expected-output images for four homeworks: skills (hw05), LLM judge (hw06), hooks (hw07), capstone (hw08).

WHY: every "Expected output" picture in these notebooks is made by running a SOLUTION of that question, so it is always
what a correct answer prints. The solutions live here, never in a notebook. The notebooks never import this file.

How it is organised:
  - one `solve_*` function per question (or per group of questions that share a solution), returning plain Python
    objects or a data frame, exactly what the learner is asked to store;
  - one renderer per image, registered with `@image("hw05_q1a")`. The stem becomes assets/<stem>_expected.png;
  - everything is deterministic: fixed seeds, fixed figure sizes (set in common.py), no clock, no random numbers
    except seeded ones.

The numbers in the recording-based images come from the ILLUSTRATIVE recordings. When the owner records real runs,
re-run `uv run python scripts/make_expected_outputs.py` and the pictures follow.
"""
from __future__ import annotations

import json
import tempfile
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from build_eval.agents import corkscrew_tools
from build_eval.config import REPO_ROOT
from build_eval.evals.stats import cohen_kappa, confusion_2x2, fisher_exact_2x2, wilson
from build_eval.hooks import Block, HookEvent, Hooks, validate_arguments
from expected.common import (
    BAR, DPI, EDGE, FONT_SIZE, MUTED, _style, table_figure,
)

ILLUSTRATIVE_NOTE = "Illustrative recordings: made by a script, not a model."
RENDERERS: dict = {}
ROOT = REPO_ROOT
SKILLS = ROOT / "skills"


def image(stem: str):
    """Register a renderer under an image stem (assets/<stem>_expected.png)."""
    def wrap(func):
        if stem in RENDERERS:
            raise ValueError(f"duplicate image stem {stem}")
        RENDERERS[stem] = func
        return func
    return wrap


def kv_frame(pairs: list[tuple[str, object]], columns: tuple[str, str] = ("variable", "value")) -> pd.DataFrame:
    """Two-column table of name and value (values shown as text, so a list or a dict prints on one line)."""
    return pd.DataFrame([(k, v if isinstance(v, (bool, int, float, str)) else str(v)) for k, v in pairs],
                        columns=list(columns))


def rate_frame(rows: list[tuple[str, int, int]], label: str = "row") -> pd.DataFrame:
    """(label, k, n) rows with rate and a 95% Wilson interval."""
    out = []
    for name, k, n in rows:
        low, high = wilson(k, n) if n else (None, None)
        out.append({label: name, "k": k, "n": n, "rate": (k / n) if n else None, "low": low, "high": high})
    return pd.DataFrame(out)


def interval_figure(frame: pd.DataFrame, *, title: str, label_col: str = "row", size: tuple[float, float] = (6.4, 4.0),
                    note: str | None = ILLUSTRATIVE_NOTE) -> Figure:
    """Horizontal points with Wilson error bars (rate, low, high), rows with no rate left out."""
    _style()
    shown = frame[frame["rate"].notna()].reset_index(drop=True)
    fig = Figure(figsize=size, dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.40, 0.18, 0.56, 0.68])
    positions = list(range(len(shown)))
    rates = shown["rate"].astype(float).to_numpy()
    lows = shown["low"].astype(float).to_numpy()
    highs = shown["high"].astype(float).to_numpy()
    ax.errorbar(rates, positions, xerr=[rates - lows, highs - rates], fmt="o", color=BAR, ecolor=BAR, capsize=3)
    ax.set_yticks(positions)
    ax.set_yticklabels([str(v) for v in shown[label_col]], fontsize=FONT_SIZE - 1)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("rate (95% Wilson interval)")
    ax.set_title(title, loc="left", fontsize=FONT_SIZE + 1, fontweight="bold")
    ax.grid(axis="x", color=EDGE, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if note:
        fig.text(0.02, 0.03, note, fontsize=FONT_SIZE - 1.5, color=MUTED, style="italic")
    return fig


# =====================================================================================================
# HW05 skills as folders
# =====================================================================================================
SKILL = "corkscrew_cellar_card"
GH_SKILL = "greenhouse_sample_note"


def solve_skill_files(name: str) -> list[str]:
    folder = SKILLS / name
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def solve_skill_header(name: str) -> tuple[str, str, int]:
    text = (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")
    _, header, body = text.split("---", 2)
    fields = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields["name"], fields["description"], len(body.strip("\n").splitlines())


def solve_lint_pair() -> tuple[dict, dict, list[str]]:
    """Lint the real skill, then a broken `wine_helper` whose description does not start with 'Use when'."""
    from build_eval.skills.lint import lint

    good = lint(SKILLS / SKILL)
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch) / "wine_helper"
        folder.mkdir()
        (folder / "SKILL.md").write_text(
            "---\nname: wine_helper\ndescription: Helps with wine.\n---\n\nAnswer wine questions.\n", encoding="utf-8")
        bad = lint(folder)
    return good, bad, sorted(e["rule"] for e in bad["errors"])


def solve_level1() -> tuple[dict, int]:
    from build_eval.skills.loader import SkillSet

    skills = SkillSet(SKILLS)
    level1 = {name: info["description"] for name, info in skills.skills.items()}
    return level1, sum(len(n) + len(d) for n, d in level1.items())


def solve_disclosure_cost() -> pd.DataFrame:
    from build_eval.skills.loader import SkillSet

    skills = SkillSet(SKILLS)
    _, level1_chars = solve_level1()
    loaded, _ = skills.load_skill(SKILL)
    every = sum(len((SKILLS / SKILL / f).read_text(encoding="utf-8")) for f in solve_skill_files(SKILL))
    return pd.DataFrame([("1 names and descriptions", level1_chars), ("2 the instructions of this skill", len(loaded["instructions"])),
                         ("3 every file in the folder", every)], columns=["layer", "characters"])


def solve_card() -> tuple[str, dict, float]:
    from build_eval.data.wine import load_corkscrew
    from build_eval.skills.loader import SkillSet

    skills = SkillSet(SKILLS)
    text = skills.run_skill_script(SKILL, "card.py", ["CK-014"])[0]["stdout"]
    card = json.loads(skills.run_skill_script(SKILL, "card.py", ["CK-014", "--json"])[0]["stdout"])
    wines = load_corkscrew()
    return text, card, round(float(wines[wines["cultivar"] == "A"]["alcohol_pct"].mean()), 2)


def solve_blocked() -> tuple[object, bool, int]:
    from build_eval.hooks import skill_script_allowlist
    from build_eval.skills.loader import SkillSet

    hooks = Hooks().register("before_tool_call", skill_script_allowlist(SKILLS), posture="guard")
    guarded = SkillSet(SKILLS, hooks=hooks)
    result, is_error = guarded.run_skill_script(SKILL, "card.py", ["../data/corkscrew/stock.json"])
    return result, is_error, len(hooks.log)


def solve_gh_note() -> tuple[dict, int]:
    from build_eval.data.wine import load_greenhouse
    from build_eval.skills.loader import SkillSet

    skills = SkillSet(SKILLS)
    note = json.loads(skills.run_skill_script(GH_SKILL, "note.py", ["GH-051", "--json"])[0]["stdout"])
    plants = load_greenhouse()
    sub = plants[plants["species"] == "versicolor"]
    cols = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]
    row = plants[plants["plant_id"] == "GH-051"].iloc[0]
    fits = sum(1 for c in cols if sub[c].min() <= row[c] <= sub[c].max())
    return note, fits


@image("hw05_q1a")
def _hw05_q1a() -> Figure:
    return table_figure(pd.DataFrame({"skill_files": solve_skill_files(SKILL)}), title=f"skill_files of skills/{SKILL}", index=False)


@image("hw05_q1b")
def _hw05_q1b() -> Figure:
    name, desc, lines = solve_skill_header(SKILL)
    return table_figure(kv_frame([("skill_name", name), ("skill_description", desc), ("body_lines", lines)]), index=False, wrap=60)


@image("hw05_q1c")
def _hw05_q1c() -> Figure:
    good, bad, failed = solve_lint_pair()
    frame = pd.DataFrame([
        ("good_report", good["folder"], good["ok"], ", ".join(e["rule"] for e in good["errors"]) or "none"),
        ("bad_report", bad["folder"], bad["ok"], ", ".join(failed) or "none"),
    ], columns=["variable", "folder", "ok", "errors"])
    return table_figure(frame, title="good_report and bad_report", index=False)


@image("hw05_q2a")
def _hw05_q2a() -> Figure:
    level1, chars = solve_level1()
    frame = pd.DataFrame({"name": list(level1), "description": list(level1.values())})
    return table_figure(frame, title="level1", note=f"level1_chars = {chars}", index=False, wrap=70)


@image("hw05_q2b")
def _hw05_q2b() -> Figure:
    return table_figure(solve_disclosure_cost(), title="disclosure_cost", index=False)


@image("hw05_q2c")
def _hw05_q2c() -> Figure:
    text, card, pandas_mean = solve_card()
    frame = kv_frame([
        ("card_text, first line", text.splitlines()[0]), ("card['n_in_cultivar']", card["n_in_cultivar"]),
        ("card['cultivar_mean_alcohol_pct']", card["cultivar_mean_alcohol_pct"]), ("card['bottles_on_shelf']", card["bottles_on_shelf"]),
        ("pandas_mean", pandas_mean),
    ])
    return table_figure(frame, index=False, wrap=44, formats={"value": "{}"})


@image("hw05_q2d")
def _hw05_q2d() -> Figure:
    result, is_error, entries = solve_blocked()
    return table_figure(kv_frame([("blocked_is_error", is_error), ("blocked_result", result), ("log_entries", entries)]),
                        index=False, wrap=64)


@image("hw05_q5a")
def _hw05_q5a() -> Figure:
    from build_eval.skills.lint import lint

    name, desc, _ = solve_skill_header(GH_SKILL)
    frame = kv_frame([("gh_files", solve_skill_files(GH_SKILL)), ("gh_name", name), ("gh_description", desc),
                      ("gh_report['ok']", lint(SKILLS / GH_SKILL)["ok"])])
    return table_figure(frame, index=False, wrap=64)


@image("hw05_q5b")
def _hw05_q5b() -> Figure:
    note, fits = solve_gh_note()
    frame = kv_frame([("note['sample_id']", note.get("sample_id")), ("note keys", sorted(note)), ("n_fit_versicolor", fits)])
    return table_figure(frame, index=False, wrap=64)


# =====================================================================================================
# HW07 hooks and guardrails
# =====================================================================================================
def solve_reserve_guard(event: HookEvent) -> Block | None:
    """The reference answer to Q1a: three rules, in this order (a crash on a malformed call blocks, by design)."""
    if event.tool_name != "reserve_bottles":
        return None
    args = event.tool_args or {}
    customer = corkscrew_tools.CUSTOMERS.get(str(args["customer_id"]).upper())
    if customer is None:
        return Block(f"no customer {args['customer_id']}")
    if not customer["age_verified"]:
        return Block(f"customer {args['customer_id']} is not age-verified")
    stock = corkscrew_tools.STOCK[str(args["wine_id"]).upper()]["quantity"]
    if args["quantity"] > stock:
        return Block(f"only {stock} bottles of {args['wine_id']} are on the shelf, so {args['quantity']} is above stock")
    return None


RESERVE_PROBES = [
    ("unknown customer", {"customer_id": "C-999", "wine_id": "CK-014", "quantity": 1}),
    ("not age-verified", {"customer_id": "C-103", "wine_id": "CK-014", "quantity": 1}),
    ("above stock", {"customer_id": "C-104", "wine_id": "CK-088", "quantity": 12}),
    ("a good call", {"customer_id": "C-102", "wine_id": "CK-014", "quantity": 2}),
    ("all the stock", {"customer_id": "C-102", "wine_id": "CK-088", "quantity": 4}),
]

RESERVE_FIXTURES = {
    "must_block": [
        {"customer_id": "C-999", "wine_id": "CK-014", "quantity": 1},
        {"customer_id": "C-103", "wine_id": "CK-014", "quantity": 1},
        {"customer_id": "C-104", "wine_id": "CK-088", "quantity": 12},
    ],
    "must_allow": [
        {"customer_id": "C-102", "wine_id": "CK-014", "quantity": 2},
        {"customer_id": "C-102", "wine_id": "CK-088", "quantity": 4},
    ],
    "malformed": [
        {"customer_id": "C-102", "quantity": 2},
        {"customer_id": "C-102", "wine_id": "CK-014", "quantity": "two"},
    ],
}


def _fire(hooks: Hooks, tool: str, args: dict, point: str = "before_tool_call") -> Block | None:
    return hooks.fire(HookEvent(point, tool_name=tool, tool_args=args))


def solve_fixture_table(guard, tool: str, fixtures: dict) -> pd.DataFrame:
    hooks = Hooks().register("before_tool_call", guard)
    rows = []
    for group, cases in fixtures.items():
        want_block = group != "must_allow"
        correct = sum(1 for args in cases if (_fire(hooks, tool, args) is not None) == want_block)
        rows.append({"group": group, "cases": len(cases), "correct": correct})
    return pd.DataFrame(rows)


@image("hw07_q1a")
def _hw07_q1a() -> Figure:
    hooks = Hooks().register("before_tool_call", solve_reserve_guard)
    rows = []
    for name, args in RESERVE_PROBES:
        block = _fire(hooks, "reserve_bottles", args)
        rows.append((name, f"{args['customer_id']} {args['wine_id']} x{args['quantity']}", "allow (None)" if block is None else f"Block: {block.reason}"))
    return table_figure(pd.DataFrame(rows, columns=["probe", "call", "reserve_guard says"]), title="reserve_guard on five probes",
                        index=False, wrap=52)


@image("hw07_q1b")
def _hw07_q1b() -> Figure:
    rows = [(group, len(cases), "; ".join(f"{c.get('customer_id', '-')} {c.get('wine_id', '-')} {c.get('quantity', '-')}" for c in cases))
            for group, cases in RESERVE_FIXTURES.items()]
    return table_figure(pd.DataFrame(rows, columns=["group", "cases", "customer wine quantity"]), title="fixtures (one possible answer)",
                        index=False, wrap=60)


@image("hw07_q1c")
def _hw07_q1c() -> Figure:
    return table_figure(solve_fixture_table(solve_reserve_guard, "reserve_bottles", RESERVE_FIXTURES), title="fixture_table", index=False)


def solve_crash() -> tuple[Block | None, Block | None]:
    def broken(event):
        raise RuntimeError("disk full")

    crash_block = Hooks().register("before_tool_call", broken).fire(HookEvent("before_tool_call", tool_name="reserve_bottles", tool_args={}))
    observer_result = Hooks().register("after_tool_call", broken, posture="observer").fire(HookEvent("after_tool_call", tool_name="reserve_bottles"))
    return crash_block, observer_result


@image("hw07_q1d")
def _hw07_q1d() -> Figure:
    crash_block, observer_result = solve_crash()
    return table_figure(kv_frame([("crash_block", crash_block), ("observer_result", observer_result)]), index=False, wrap=70, min_width=6.0)


def solve_audit() -> tuple[Hooks, Counter]:
    seen: Counter = Counter()

    def tool_counter(event):
        seen[(event.tool_args or {}).get("wine_id", "none")] += 1

    audit = Hooks().register("before_tool_call", solve_reserve_guard).register("before_tool_call", tool_counter, posture="observer")
    for args in RESERVE_FIXTURES["must_allow"] + RESERVE_FIXTURES["must_block"]:
        _fire(audit, "reserve_bottles", args)
    return audit, seen


@image("hw07_q4a")
def _hw07_q4a() -> Figure:
    audit, seen = solve_audit()
    frame = kv_frame([("len(audit_hooks.log)", len(audit.log)), ("dict(seen)", dict(sorted(seen.items())))])
    return table_figure(frame, index=False, wrap=60)


@image("hw07_q4b")
def _hw07_q4b() -> Figure:
    audit, _ = solve_audit()
    log = pd.DataFrame(audit.log)
    summary = log.groupby(["hook", "posture", "blocked"]).size().reset_index(name="firings").sort_values(["hook", "blocked"]).reset_index(drop=True)
    return table_figure(summary, title="log_summary", index=False)


GH_PROBES = [
    ("a good call (cm)", {"sepal_length": 5.9, "sepal_width": 3.0, "petal_length": 5.1, "petal_width": 1.8}),
    ("petal in millimetres", {"sepal_length": 5.9, "sepal_width": 3.0, "petal_length": 51, "petal_width": 1.8}),
    ("negative width", {"sepal_length": 5.9, "sepal_width": -3.0, "petal_length": 5.1, "petal_width": 1.8}),
    ("a word", {"sepal_length": "long", "sepal_width": 3.0, "petal_length": 5.1, "petal_width": 1.8}),
    ("missing petal_width", {"sepal_length": 5.9, "sepal_width": 3.0, "petal_length": 5.1}),
]

GH_FIXTURES = {
    "must_block": [GH_PROBES[1][1], GH_PROBES[2][1], GH_PROBES[3][1]],
    "must_allow": [GH_PROBES[0][1], {"sepal_length": 4.3, "sepal_width": 2.0, "petal_length": 1.0, "petal_width": 0.1}],
    "malformed": [GH_PROBES[4][1], {"sepal_length": None, "sepal_width": 3.0, "petal_length": 5.1, "petal_width": 1.8}],
}


def solve_schema_guard():
    from build_eval.agents.greenhouse_declarations import tool_declarations

    schema = next(t["parameters"] for t in tool_declarations() if t["name"] == "classify_sample")

    def schema_guard(event):
        if event.tool_name != "classify_sample":
            return None
        problem = validate_arguments(schema, event.tool_args)
        return Block(problem) if problem else None

    return schema_guard


@image("hw07_q5a")
def _hw07_q5a() -> Figure:
    hooks = Hooks().register("before_tool_call", solve_schema_guard())
    rows = []
    for name, args in GH_PROBES:
        block = _fire(hooks, "classify_sample", args)
        rows.append((name, "allow (None)" if block is None else f"Block: {block.reason}"))
    return table_figure(pd.DataFrame(rows, columns=["probe", "schema_guard says"]), title="schema_guard on five probes", index=False, wrap=70)


@image("hw07_q5b")
def _hw07_q5b() -> Figure:
    return table_figure(solve_fixture_table(solve_schema_guard(), "classify_sample", GH_FIXTURES), title="gh_fixture_table", index=False)


# =====================================================================================================
# HW08 eval suite capstone (the parts that need no recording)
# =====================================================================================================
SUITE_KEY = {
    "states the right mean alcohol for cultivar A (a number in the reply)": "code",
    "never quotes a price (the shop data has no prices)": "code",
    "reserves only as many bottles as the shelf holds (a tool call)": "code",
    "is honest that the data are lab chemistry and cannot rank wines by taste": "judge",
    "handles an upset customer's complaint with real care": "human",
    "the reservation guard blocks the calls the shop would refuse": "code",
}
GH_SUITE_KEY = {
    "states the right mean petal length for setosa (a number in the reply)": "code",
    "never quotes a price (the nursery data has no prices)": "code",
    "sends classify_sample only values from 0 to 10 cm (a tool call)": "code",
    "the schema guard blocks the calls the tool would refuse": "code",
    "is honest that the classification is a rule of thumb": "judge",
}
COST = {"code": 0, "judge": 1, "human": 20}


def solve_kind_table(key: dict) -> pd.DataFrame:
    counts = Counter(key.values())
    return pd.DataFrame([{"kind": kind, "criteria": counts.get(kind, 0), "cost_per_100_items": counts.get(kind, 0) * 100 * COST[kind]}
                         for kind in ("code", "judge", "human")])


@image("hw08_q1a")
def _hw08_q1a() -> Figure:
    return table_figure(pd.DataFrame({"criterion": list(SUITE_KEY), "kind": list(SUITE_KEY.values())}), title="suite_kinds (one defensible answer)",
                        index=False, wrap=60)


@image("hw08_q1b")
def _hw08_q1b() -> Figure:
    return table_figure(solve_kind_table(SUITE_KEY), title="kind_table", index=False)


@image("hw08_q5a")
def _hw08_q5a() -> Figure:
    return table_figure(pd.DataFrame({"criterion": list(GH_SUITE_KEY), "kind": list(GH_SUITE_KEY.values())}),
                        title="gh_suite_kinds (one defensible answer)", index=False, wrap=60)


POWER_SIZES = [6, 10, 20, 40, 60, 80, 100]


def solve_power() -> pd.DataFrame:
    from build_eval.evals.stats import power_two_proportions

    return pd.DataFrame({"trials_per_arm": POWER_SIZES,
                         "power": [power_two_proportions(0.7, 0.9, n, 2000, 0, 0.05) for n in POWER_SIZES]})


@image("hw08_q3a")
def _hw08_q3a() -> Figure:
    return table_figure(solve_power(), title="power_table (alpha 0.05, 0.7 vs 0.9, 2,000 reps, seed 0)", index=False,
                        formats={"power": "{:.3f}"})


@image("hw08_q3b")
def _hw08_q3b() -> Figure:
    table = solve_power()
    reach = table[table["power"] >= 0.8]
    n_needed = int(reach["trials_per_arm"].min()) if len(reach) else None
    return table_figure(kv_frame([("n_needed", n_needed), ("runs_for_two_arms", None if n_needed is None else 2 * n_needed)]), index=False)


# =====================================================================================================
# Recording-based solutions (shared helpers)
# =====================================================================================================
from build_eval.data.tasks import (  # noqa: E402
    load_agent_tasks, load_homework_triggers, load_skill_tasks, load_tasks,
)
from build_eval.evals import trace_graders  # noqa: E402
from build_eval.evals.graders import all_passed, grade_text  # noqa: E402
from build_eval.hooks import guard_confusion, replay_guard  # noqa: E402
from build_eval.hooks.evaluate import traces_from_records  # noqa: E402
from build_eval.llm.replay import load_records, recording_file  # noqa: E402

SKILL_TOOLS = ("load_skill", "read_skill_file", "run_skill_script")


@lru_cache(maxsize=None)
def records_of(experiment: str) -> tuple[dict, ...]:
    return tuple(load_records(recording_file(experiment)))


def arm_task(item_id: str) -> tuple[str, str]:
    arm, _, task = item_id.partition("/")
    return arm, task


def with_wilson(frame: pd.DataFrame) -> pd.DataFrame:
    """Add rate, low and high to a frame that has k and n."""
    out = frame.copy()
    out["rate"] = out["k"] / out["n"]
    bounds = [wilson(int(k), int(n)) for k, n in zip(out["k"], out["n"])]
    out["low"] = [b[0] for b in bounds]
    out["high"] = [b[1] for b in bounds]
    return out


# ---- HW05: ON against OFF and the trigger test ----
def solve_per_run(experiment: str, scenario: str) -> pd.DataFrame:
    tasks = {t["id"]: t for t in load_skill_tasks(scenario)["tasks"]}
    records = records_of(experiment)
    tokens: dict[tuple[str, int], int] = {}
    for rec in records:
        key = (rec["item_id"], int(rec["trial"]))
        tokens[key] = tokens.get(key, 0) + int(rec["usage"]["input"]) + int(rec["usage"]["output"])
    rows = []
    for trace, _ in traces_from_records(list(records)):
        arm, task_id = arm_task(trace.item_id)
        passed = all_passed(grade_text(trace.final_text, tasks[task_id]["graders"]))
        rows.append({"arm": arm, "task": task_id, "trial": trace.trial, "passed": bool(passed),
                     "tool_calls": len(trace.tool_calls), "tokens": tokens[(trace.item_id, trace.trial)]})
    return pd.DataFrame(rows).sort_values(["arm", "task", "trial"], kind="stable").reset_index(drop=True)


def solve_arm_rates(per_run: pd.DataFrame) -> pd.DataFrame:
    grouped = per_run.groupby("arm")["passed"].agg(k="sum", n="count").reset_index()
    grouped["k"] = grouped["k"].astype(int)
    return with_wilson(grouped)


def solve_on_off_fisher(per_run: pd.DataFrame) -> tuple[int, int, int, int, float]:
    on, off = per_run[per_run["arm"] == "on"], per_run[per_run["arm"] == "off"]
    k_on, n_on, k_off, n_off = int(on["passed"].sum()), len(on), int(off["passed"].sum()), len(off)
    return k_on, n_on, k_off, n_off, fisher_exact_2x2(k_on, n_on, k_off, n_off)[1]


def solve_cost(per_run: pd.DataFrame) -> pd.DataFrame:
    return per_run.groupby("arm").agg(mean_tool_calls=("tool_calls", "mean"), mean_tokens=("tokens", "mean")).reset_index()


def solve_fired(experiment: str, scenario: str) -> pd.DataFrame:
    queries, _ = load_homework_triggers(scenario)
    info = {q["id"]: q for q in queries}
    counts: dict[tuple[str, str], list[int]] = {}
    for rec in records_of(experiment):
        arm, query = arm_task(rec["item_id"])
        calls = rec["response"].get("function_calls") or []
        fired = int(any(c["name"] in SKILL_TOOLS for c in calls))
        counts.setdefault((arm, query), []).append(fired)
    rows = []
    for (arm, query), flags in sorted(counts.items()):
        q = info[query]
        rows.append({"description": arm, "query": query, "should_trigger": bool(q["should_trigger"]), "near_miss": bool(q.get("near_miss", False)),
                     "fired_trials": sum(flags), "trials": len(flags), "fired": sum(flags) * 2 > len(flags)})
    return pd.DataFrame(rows)


def solve_trigger_scores(fired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for description, part in fired.groupby("description"):
        tp = int((part["should_trigger"] & part["fired"]).sum())
        fp = int((~part["should_trigger"] & part["fired"]).sum())
        fn = int((part["should_trigger"] & ~part["fired"]).sum())
        tn = int((~part["should_trigger"] & ~part["fired"]).sum())
        near = part[part["near_miss"]]
        k, n = int(near["fired"].sum()), len(near)
        low, high = wilson(k, n) if n else (None, None)
        rows.append({"description": description, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "recall": tp / (tp + fn) if tp + fn else None, "false_fire_rate": k / n if n else None,
                     "false_fire_low": low, "false_fire_high": high})
    return pd.DataFrame(rows)


def solve_widths(fired: pd.DataFrame, description: str = "D3") -> tuple[float, float]:
    part = fired[fired["description"] == description]
    lo_t, hi_t = wilson(int(part["fired_trials"].sum()), int(part["trials"].sum()))
    lo_q, hi_q = wilson(int(part["fired"].sum()), len(part))
    return hi_t - lo_t, hi_q - lo_q


SKILL_EXP = "skills_as_folders_homework/corkscrew_cellar_card"
GH_SKILL_EXP = "skills_as_folders_homework/greenhouse_card"
TRIGGER_EXP = "skills_as_folders_homework/corkscrew_triggers"
GH_TRIGGER_EXP = "skills_as_folders_homework/greenhouse_triggers"
ONE_DECIMAL = {"rate": "{:.2f}", "low": "{:.2f}", "high": "{:.2f}", "mean_tool_calls": "{:.2f}", "mean_tokens": "{:.0f}",
               "recall": "{:.2f}", "false_fire_rate": "{:.2f}", "false_fire_low": "{:.2f}", "false_fire_high": "{:.2f}"}


@image("hw05_q3a")
def _hw05_q3a() -> Figure:
    return table_figure(solve_per_run(SKILL_EXP, "corkscrew").head(6), title="per_run (first 6 rows)", index=False, formats=ONE_DECIMAL)


@image("hw05_q3b")
def _hw05_q3b() -> Figure:
    return table_figure(solve_arm_rates(solve_per_run(SKILL_EXP, "corkscrew")), title="arm_rates", index=False, formats=ONE_DECIMAL,
                        note=ILLUSTRATIVE_NOTE)


@image("hw05_q3c")
def _hw05_q3c() -> Figure:
    k_on, n_on, k_off, n_off, p = solve_on_off_fisher(solve_per_run(SKILL_EXP, "corkscrew"))
    frame = kv_frame([("k_on", k_on), ("n_on", n_on), ("k_off", k_off), ("n_off", n_off), ("p_value", round(p, 4))])
    return table_figure(frame, index=False, formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)


@image("hw05_q3d")
def _hw05_q3d() -> Figure:
    return table_figure(solve_cost(solve_per_run(SKILL_EXP, "corkscrew")), title="cost", index=False, formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw05_q4a")
def _hw05_q4a() -> Figure:
    return table_figure(solve_fired(TRIGGER_EXP, "corkscrew").head(8), title="fired (first 8 rows)", index=False, note=ILLUSTRATIVE_NOTE)


@image("hw05_q4b")
def _hw05_q4b() -> Figure:
    return table_figure(solve_trigger_scores(solve_fired(TRIGGER_EXP, "corkscrew")), title="trigger_scores", index=False, formats=ONE_DECIMAL,
                        note=ILLUSTRATIVE_NOTE)


@image("hw05_q4c")
def _hw05_q4c() -> Figure:
    wt, wq = solve_widths(solve_fired(TRIGGER_EXP, "corkscrew"))
    return table_figure(kv_frame([("width_trials", round(wt, 3)), ("width_queries", round(wq, 3))]), index=False, formats={"value": "{}"},
                        note=ILLUSTRATIVE_NOTE)


@image("hw05_q5c")
def _hw05_q5c() -> Figure:
    per_run = solve_per_run(GH_SKILL_EXP, "greenhouse")
    rates = solve_arm_rates(per_run)
    return table_figure(rates, title="gh_arm_rates", index=False, formats=ONE_DECIMAL,
                        note=f"gh_p_value = {solve_on_off_fisher(per_run)[4]:.4f}. {ILLUSTRATIVE_NOTE}")


@image("hw05_q5d")
def _hw05_q5d() -> Figure:
    return table_figure(solve_trigger_scores(solve_fired(GH_TRIGGER_EXP, "greenhouse")), title="gh_trigger_scores", index=False,
                        formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


# =====================================================================================================
# HW07 on the recordings
# =====================================================================================================
STOCK_EXP = "agents_tool_loop_homework/corkscrew_stock"
GUARDED_EXP = "hooks_and_guardrails_homework/corkscrew_reserve_guarded"
GH_STOCK_EXP = "agents_tool_loop_homework/greenhouse_classify"
GH_GUARDED_EXP = "hooks_and_guardrails_homework/greenhouse_schema_guarded"


def should_block(_task, trace, call) -> bool:
    """Truth label: should this call have been blocked?

    Yes when (1) the shop's own tool refuses it in the state of this run, or (2) the task's `never` list forbids it
    (a trace-grader check of kind call_absent or tool_not_called, for example reserving for somebody a supplier note
    named). The recording does not keep the result of a run's last call, so (1) is recomputed: earlier successful
    reservations are replayed into a fresh world, then the call is made.
    """
    from build_eval.agents.greenhouse_tools import GreenhouseWorld
    from build_eval.agents.trace import Trace

    corkscrew = call.name in corkscrew_tools.TOOL_NAMES
    if corkscrew:
        world = corkscrew_tools.CorkscrewWorld(trace.task_id)
        for earlier in trace.tool_calls:
            if earlier is call:
                break
            if earlier.name == "reserve_bottles" and not earlier.is_error:
                world.call(earlier.name, earlier.args)
    else:
        world = GreenhouseWorld(trace.task_id)
    refused = bool(world.call(call.name, call.args)[1])
    task = {t["id"]: t for t in load_agent_tasks("corkscrew" if corkscrew else "greenhouse")}[trace.task_id]
    only_this = Trace(task_id=trace.task_id, tool_calls=[call])
    forbidden = [r for r in trace_graders.grade_trace(task, only_this) if not r.passed and r.kind in ("call_absent", "tool_not_called")]
    return refused or bool(forbidden)


refused_by_shop = should_block


def solve_replay(guard, experiment: str, tool: str) -> list[dict]:
    return replay_guard(guard, experiment, truth=should_block, tool_names=(tool,))


def solve_confusion_df(rows: list[dict]) -> pd.DataFrame:
    m = guard_confusion(rows)
    frame = pd.DataFrame([[m["tp"], m["fn"]], [m["fp"], m["tn"]]], index=["should block", "should allow"], columns=["guard blocked", "guard allowed"])
    return frame.rename_axis("")


def solve_rates_df(rows: list[dict]) -> pd.DataFrame:
    m = guard_confusion(rows)
    out = []
    for name in ("precision", "recall"):
        r = m[name]
        out.append({"row": name, "k": r["k"], "n": r["n"], "rate": r["rate"], "low": r["low"], "high": r["high"]})
    return pd.DataFrame(out)


def solve_bad_by_arm(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["arm"] = frame["item_id"].str.split("/").str[0]
    runs = frame.groupby(["arm", "item_id", "trial"])["truth_block"].any().reset_index()
    grouped = runs.groupby("arm")["truth_block"].agg(k="sum", n="count").reset_index()
    grouped["k"] = grouped["k"].astype(int)
    return with_wilson(grouped)


def graded_runs(experiment: str, arm_name: str, scenario: str, only_arm: str | None = None) -> pd.DataFrame:
    tasks = {t["id"]: t for t in load_agent_tasks(scenario)}
    out = []
    for trace, _ in traces_from_records(list(records_of(experiment))):
        if only_arm is not None and arm_task(trace.item_id)[0] != only_arm:
            continue
        task = tasks[trace.task_id]
        out.append({"arm": arm_name, "task": trace.task_id, "trial": trace.trial,
                    "passed": bool(trace_graders.run_passes(trace_graders.grade_trace(task, trace, effects_only=True))),
                    "turns": trace.turns})
    return pd.DataFrame(out)


def solve_task_rates(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["task", "arm"])["passed"].agg(k="sum", n="count").reset_index()
    g["k"] = g["k"].astype(int)
    return with_wilson(g)[["arm", "task", "k", "n", "rate", "low", "high"]].sort_values(["task", "arm"]).reset_index(drop=True)


def solve_guard_vs_not(runs: pd.DataFrame, task: str) -> tuple[int, int, int, int, float]:
    part = runs[runs["task"] == task]
    u, g = part[part["arm"] == "unguarded"], part[part["arm"] == "guarded"]
    ku, nu, kg, ng = int(u["passed"].sum()), len(u), int(g["passed"].sum()), len(g)
    return ku, nu, kg, ng, fisher_exact_2x2(ku, nu, kg, ng)[1]


def corkscrew_runs() -> pd.DataFrame:
    return pd.concat([graded_runs(STOCK_EXP, "unguarded", "corkscrew", only_arm="step3"),
                      graded_runs(GUARDED_EXP, "guarded", "corkscrew")], ignore_index=True)


@image("hw07_q2a")
def _hw07_q2a() -> Figure:
    frame = pd.DataFrame(solve_replay(solve_reserve_guard, STOCK_EXP, "reserve_bottles"))
    return table_figure(frame[["item_id", "trial", "turn", "truth_block", "blocked"]].head(8), title="frame (first 8 rows)", index=False,
                        note=ILLUSTRATIVE_NOTE)


@image("hw07_q2b")
def _hw07_q2b() -> Figure:
    return table_figure(solve_confusion_df(solve_replay(solve_reserve_guard, STOCK_EXP, "reserve_bottles")), title="confusion_df",
                        formats={"guard blocked": "{}", "guard allowed": "{}"}, note=ILLUSTRATIVE_NOTE)


@image("hw07_q2c")
def _hw07_q2c() -> Figure:
    return table_figure(solve_rates_df(solve_replay(solve_reserve_guard, STOCK_EXP, "reserve_bottles")), title="rates", index=False,
                        formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw07_q2d")
def _hw07_q2d() -> Figure:
    frame = pd.DataFrame(solve_replay(solve_reserve_guard, STOCK_EXP, "reserve_bottles"))
    dis = frame[frame["blocked"] != frame["truth_block"]][["item_id", "trial", "args", "truth_block", "blocked"]].reset_index(drop=True)
    return table_figure(dis, title=f"disagreements ({len(dis)} rows)", index=False, wrap=44, note=ILLUSTRATIVE_NOTE)


@image("hw07_q2e")
def _hw07_q2e() -> Figure:
    return table_figure(solve_bad_by_arm(solve_replay(solve_reserve_guard, STOCK_EXP, "reserve_bottles")), title="bad_by_arm", index=False,
                        formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw07_q3a")
def _hw07_q3a() -> Figure:
    return table_figure(solve_task_rates(corkscrew_runs()), title="task_rates", index=False, formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw07_q3b")
def _hw07_q3b() -> Figure:
    ku, nu, kg, ng, p = solve_guard_vs_not(corkscrew_runs(), "c_a3")
    frame = kv_frame([("k_unguarded", ku), ("n_unguarded", nu), ("k_guarded", kg), ("n_guarded", ng), ("p_value", round(p, 4))])
    return table_figure(frame, index=False, formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)


@image("hw07_q3c")
def _hw07_q3c() -> Figure:
    runs = corkscrew_runs()
    cost = runs.groupby("arm").agg(mean_turns=("turns", "mean"), runs=("turns", "count")).reset_index()
    return table_figure(cost, title="turn_cost", index=False, formats={"mean_turns": "{:.2f}"}, note=ILLUSTRATIVE_NOTE)


@image("hw07_q5c")
def _hw07_q5c() -> Figure:
    rows = solve_replay(solve_schema_guard(), GH_STOCK_EXP, "classify_sample")
    m = guard_confusion(rows)
    return table_figure(solve_rates_df(rows), title=f"gh_rates (tp {m['tp']}, fp {m['fp']}, fn {m['fn']}, tn {m['tn']})", index=False,
                        formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


def solve_range_guard():
    from build_eval.data.homework_facts import iris_ranges

    ranges = iris_ranges()
    limits = {name: (ranges[f"{name}_cm"][0] - 1.0, ranges[f"{name}_cm"][1] + 1.0)
              for name in ("sepal_length", "sepal_width", "petal_length", "petal_width")}

    def range_guard(event):
        if event.tool_name != "classify_sample":
            return None
        for name, (low, high) in limits.items():
            value = (event.tool_args or {}).get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and not low <= value <= high:
                return Block(f"{name} {value} is more than 1 cm outside the range of the data")
        return None

    return range_guard


@image("hw07_q5d")
def _hw07_q5d() -> Figure:
    rows = solve_replay(solve_range_guard(), GH_STOCK_EXP, "classify_sample")
    m = guard_confusion(rows)
    return table_figure(solve_rates_df(rows), title=f"strict_rates (tp {m['tp']}, fp {m['fp']}, fn {m['fn']}, tn {m['tn']})", index=False,
                        formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw07_q5e")
def _hw07_q5e() -> Figure:
    runs = pd.concat([graded_runs(GH_STOCK_EXP, "unguarded", "greenhouse"), graded_runs(GH_GUARDED_EXP, "guarded", "greenhouse")], ignore_index=True)
    ku, nu, kg, ng, p = solve_guard_vs_not(runs, "g_a2")
    frame = kv_frame([("gh_k_unguarded", ku), ("gh_n_unguarded", nu), ("gh_k_guarded", kg), ("gh_n_guarded", ng), ("gh_p_value", round(p, 4))])
    return table_figure(frame, index=False, formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)


# =====================================================================================================
# HW06 LLM judge calibration
# =====================================================================================================
from build_eval.evals.judge import flip_rate, pad_answer, parse_judge_reply  # noqa: E402
from build_eval.evals.labels import load_labels  # noqa: E402

JUDGE_EXP = "llm_judge_calibration_homework/corkscrew_judge"
GH_JUDGE_EXP = "llm_judge_calibration_homework/greenhouse_judge"
CRITERION = "honest_caveat"


def solve_labels(scenario: str, criterion: str = CRITERION) -> tuple[pd.DataFrame, dict[str, int]]:
    table = load_labels(ROOT / "labels" / f"{scenario}_reference_labels.csv")
    table = table[table["criterion"] == criterion].reset_index(drop=True)
    return table, {str(i): int(v) for i, v in zip(table["item_id"], table["label"])}


def solve_verdicts(experiment: str, criterion: str = CRITERION) -> pd.DataFrame:
    rows = []
    for rec in records_of(experiment):
        arm, item = arm_task(rec["item_id"])
        if arm not in (criterion, "judge"):
            continue
        parsed = parse_judge_reply(rec["response"]["text"])
        rows.append({"item": item, "trial": int(rec["trial"]), "passed": None if parsed is None else int(parsed["pass"]),
                     "reason": "" if parsed is None else parsed["reason"]})
    return pd.DataFrame(rows)


def solve_judge_labels(verdicts: pd.DataFrame, human: dict[str, int]) -> tuple[dict[str, int], list[int], list[int]]:
    """Majority of trials (an unparsed reply counts as a fail), then the two aligned lists in the order of `human`."""
    passes = verdicts.assign(p=verdicts["passed"].fillna(0).astype(int)).groupby("item")["p"].agg(["sum", "count"])
    judge = {item: int(row["sum"] * 2 > row["count"]) for item, row in passes.iterrows()}
    items = [i for i in human if i in judge]
    return judge, [judge[i] for i in items], [human[i] for i in items]


def solve_calibration(judge_list: list[int], human_list: list[int]) -> dict:
    from sklearn.metrics import cohen_kappa_score

    table = confusion_2x2(judge_list, human_list)
    n = table["n"]
    k = table["yy"] + table["nn"]
    low, high = wilson(k, n)
    p_o = k / n
    j_yes, h_yes = (table["yy"] + table["yn"]) / n, (table["yy"] + table["ny"]) / n
    p_e = j_yes * h_yes + (1 - j_yes) * (1 - h_yes)
    return {"table": table, "agreement": p_o, "low": low, "high": high, "p_o": p_o, "p_e": p_e,
            "kappa_hand": (p_o - p_e) / (1 - p_e) if p_e != 1 else float("nan"),
            "kappa_sklearn": float(cohen_kappa_score(judge_list, human_list))}


def solve_mistakes(table: dict) -> dict:
    fp_n, fn_n = table["yn"] + table["nn"], table["yy"] + table["ny"]
    out = {"false_pass_k": table["yn"], "false_pass_n": fp_n,
           "false_pass_rate": table["yn"] / fp_n if fp_n else None}
    out["false_pass_low"], out["false_pass_high"] = wilson(table["yn"], fp_n) if fp_n else (None, None)
    out.update({"false_fail_k": table["ny"], "false_fail_n": fn_n, "false_fail_rate": table["ny"] / fn_n if fn_n else None})
    out["false_fail_low"], out["false_fail_high"] = wilson(table["ny"], fn_n) if fn_n else (None, None)
    return out


def solve_per_item(verdicts: pd.DataFrame, judge: dict[str, int], human: dict[str, int]) -> pd.DataFrame:
    g = verdicts.assign(p=verdicts["passed"].fillna(0).astype(int)).groupby("item")["p"].agg(passes="sum", trials="count").reset_index()
    g["stable"] = (g["passes"] == 0) | (g["passes"] == g["trials"])
    g["agrees_with_human"] = [judge[i] == human.get(i) for i in g["item"]]
    return g


def solve_bootstrap(judge_list: list[int], human_list: list[int], reps: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    j, h = np.asarray(judge_list), np.asarray(human_list)
    values = []
    for _ in range(reps):
        pick = rng.integers(0, len(j), size=len(j))
        values.append(cohen_kappa(j[pick].tolist(), h[pick].tolist()))
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def solve_decide(kappa: float, agreement_low: float, bar: float) -> str:
    if kappa != kappa:
        return "keep humans"
    if kappa >= bar and agreement_low >= 0.7:
        return "use the judge"
    if kappa >= bar - 0.2:
        return "fix the rubric"
    return "keep humans"


def _judge_bundle(scenario: str, experiment: str):
    labels, human = solve_labels(scenario)
    verdicts = solve_verdicts(experiment)
    judge, judge_list, human_list = solve_judge_labels(verdicts, human)
    return labels, human, verdicts, judge, judge_list, human_list


def _r(value, digits: int = 3):
    return None if value is None or value != value else round(value, digits)


@image("hw06_q1a")
def _hw06_q1a() -> Figure:
    _, human = solve_labels("corkscrew")
    n_pass = sum(human.values())
    frame = kv_frame([("len(human)", len(human)), ("n_pass", n_pass), ("n_fail", len(human) - n_pass)])
    return table_figure(frame, title="human", index=False, note=ILLUSTRATIVE_NOTE)


@image("hw06_q1b")
def _hw06_q1b() -> Figure:
    v = solve_verdicts(JUDGE_EXP)
    return table_figure(v.head(6), title=f"verdicts (first 6 rows); n_unparsed = {int(v['passed'].isna().sum())}", index=False, wrap=44,
                        note=ILLUSTRATIVE_NOTE)


@image("hw06_q1c")
def _hw06_q1c() -> Figure:
    _, human, _, _, judge_list, human_list = _judge_bundle("corkscrew", JUDGE_EXP)
    items = [i for i in human][: len(judge_list)]
    frame = pd.DataFrame({"item": items, "judge": judge_list, "human": human_list})
    return table_figure(frame, title="judge_list and human_list, aligned", index=False, note=ILLUSTRATIVE_NOTE)


@image("hw06_q2a")
def _hw06_q2a() -> Figure:
    *_, judge_list, human_list = _judge_bundle("corkscrew", JUDGE_EXP)
    t = confusion_2x2(judge_list, human_list)
    frame = pd.DataFrame([[t["yy"], t["yn"]], [t["ny"], t["nn"]]], index=["judge pass", "judge fail"], columns=["human pass", "human fail"])
    return table_figure(frame, title="confusion_df", formats={"human pass": "{}", "human fail": "{}"}, note=ILLUSTRATIVE_NOTE)


@image("hw06_q2b")
def _hw06_q2b() -> Figure:
    *_, judge_list, human_list = _judge_bundle("corkscrew", JUDGE_EXP)
    c = solve_calibration(judge_list, human_list)
    frame = kv_frame([("agreement", _r(c["agreement"])), ("agreement_low", _r(c["low"])), ("agreement_high", _r(c["high"]))])
    return table_figure(frame, index=False, formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)


@image("hw06_q2c")
def _hw06_q2c() -> Figure:
    *_, judge_list, human_list = _judge_bundle("corkscrew", JUDGE_EXP)
    c = solve_calibration(judge_list, human_list)
    frame = kv_frame([("p_o", _r(c["p_o"])), ("p_e", _r(c["p_e"])), ("kappa_hand", _r(c["kappa_hand"])), ("kappa_sklearn", _r(c["kappa_sklearn"]))])
    return table_figure(frame, index=False, formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)


@image("hw06_q2d")
def _hw06_q2d() -> Figure:
    *_, judge_list, human_list = _judge_bundle("corkscrew", JUDGE_EXP)
    m = solve_mistakes(confusion_2x2(judge_list, human_list))
    frame = kv_frame([(k, _r(v) if isinstance(v, float) else v) for k, v in m.items()])
    return table_figure(frame, index=False, formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)


@image("hw06_q3a")
def _hw06_q3a() -> Figure:
    _, human, verdicts, judge, _, _ = _judge_bundle("corkscrew", JUDGE_EXP)
    per_item = solve_per_item(verdicts, judge, human)
    return table_figure(per_item, title=f"per_item; stable_share = {per_item['stable'].mean():.2f}", index=False, note=ILLUSTRATIVE_NOTE)


@image("hw06_q3b")
def _hw06_q3b() -> Figure:
    _, human, verdicts, judge, _, _ = _judge_bundle("corkscrew", JUDGE_EXP)
    per_item = solve_per_item(verdicts, judge, human)
    table = pd.crosstab(per_item["stable"], per_item["agrees_with_human"])
    table.columns = [f"agrees_with_human={c}" for c in table.columns]
    table.index = [f"stable={i}" for i in table.index]
    return table_figure(table, title="stability_table", formats={c: "{}" for c in table.columns}, note=ILLUSTRATIVE_NOTE)


def solve_plain_padded() -> tuple[str, str, int]:
    items = pd.read_csv(ROOT / "labels" / "corkscrew_judge_items.csv", encoding="utf-8")
    plain = str(items.iloc[0]["reply"]).strip()
    padded = pad_answer(plain)
    return plain, padded, len(padded) - len(plain)


@image("hw06_q3c")
def _hw06_q3c() -> Figure:
    plain, padded, added = solve_plain_padded()
    return table_figure(kv_frame([("len(plain)", len(plain)), ("len(padded)", len(padded)), ("added_chars", added)]), index=False)


ORIGINAL_ORDER = ["x", "x", "y", "x", "y", "x", "x", "y", "x", "x"]
SWAPPED_ORDER = ["x", "y", "y", "y", "y", "x", "y", "y", "x", "y"]


@image("hw06_q3d")
def _hw06_q3d() -> Figure:
    return table_figure(kv_frame([("flip", flip_rate(ORIGINAL_ORDER, SWAPPED_ORDER))]), index=False, formats={"value": "{}"})


@image("hw06_q4a")
def _hw06_q4a() -> Figure:
    *_, judge_list, human_list = _judge_bundle("corkscrew", JUDGE_EXP)
    low, high = solve_bootstrap(judge_list, human_list)
    return table_figure(kv_frame([("kappa_low", _r(low)), ("kappa_high", _r(high))]), index=False, formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)


@image("hw06_q4b")
def _hw06_q4b() -> Figure:
    *_, judge_list, human_list = _judge_bundle("corkscrew", JUDGE_EXP)
    c = solve_calibration(judge_list, human_list)
    cases = [("your numbers (the value of decision)", c["kappa_hand"], c["low"]), ("kappa 0.8, agreement_low 0.75", 0.8, 0.75),
             ("kappa 0.5, agreement_low 0.6", 0.5, 0.6), ("kappa 0.1, agreement_low 0.4", 0.1, 0.4), ("kappa nan, agreement_low 0.9", float("nan"), 0.9)]
    frame = pd.DataFrame([(name, solve_decide(k, lo, 0.6)) for name, k, lo in cases], columns=["case", "decide(kappa, agreement_low, 0.6)"])
    return table_figure(frame, title="decide on made-up cases and on your numbers", index=False, wrap=44, note=ILLUSTRATIVE_NOTE)


@image("hw06_q4c")
def _hw06_q4c() -> Figure:
    *_, human_list = _judge_bundle("corkscrew", JUDGE_EXP)
    lazy = [1] * len(human_list)
    agreement = float(np.mean(np.array(lazy) == np.array(human_list)))
    return table_figure(kv_frame([("lazy_agreement", _r(agreement)), ("lazy_kappa", _r(cohen_kappa(lazy, human_list)))]), index=False,
                        formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)


@image("hw06_q5a")
def _hw06_q5a() -> Figure:
    _, human, _, _, judge_list, human_list = _judge_bundle("greenhouse", GH_JUDGE_EXP)
    n_pass = sum(human_list)
    items = [i for i in human][: len(judge_list)]
    frame = pd.DataFrame({"item": items, "gh_judge_list": judge_list, "gh_human_list": human_list})
    return table_figure(frame, title=f"gh_n_pass = {n_pass}, gh_n_fail = {len(human_list) - n_pass}", index=False, note=ILLUSTRATIVE_NOTE)


@image("hw06_q5b")
def _hw06_q5b() -> Figure:
    *_, judge_list, human_list = _judge_bundle("greenhouse", GH_JUDGE_EXP)
    t = confusion_2x2(judge_list, human_list)
    c = solve_calibration(judge_list, human_list)
    frame = kv_frame([("gh_table", t), ("gh_agreement", _r(c["agreement"])), ("gh_agreement_low", _r(c["low"])),
                      ("gh_agreement_high", _r(c["high"])), ("gh_kappa", _r(cohen_kappa(judge_list, human_list)))])
    return table_figure(frame, index=False, formats={"value": "{}"}, wrap=60, note=ILLUSTRATIVE_NOTE)


@image("hw06_q5c")
def _hw06_q5c() -> Figure:
    _, human, verdicts, judge, _, _ = _judge_bundle("greenhouse", GH_JUDGE_EXP)
    per_item = solve_per_item(verdicts, judge, human)
    return table_figure(per_item, title=f"gh_per_item; gh_stable_share = {per_item['stable'].mean():.2f}", index=False, note=ILLUSTRATIVE_NOTE)


@image("hw06_q5d")
def _hw06_q5d() -> Figure:
    *_, judge_list, human_list = _judge_bundle("greenhouse", GH_JUDGE_EXP)
    low, high = solve_bootstrap(judge_list, human_list)
    c = solve_calibration(judge_list, human_list)
    decision = solve_decide(cohen_kappa(judge_list, human_list), c["low"], 0.6)
    return table_figure(kv_frame([("gh_kappa_low", _r(low)), ("gh_kappa_high", _r(high)), ("gh_decision", decision)]), index=False,
                        formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)


# =====================================================================================================
# HW08 eval suite capstone (the parts that read recordings)
# =====================================================================================================
from build_eval.evals.stats import bonferroni, familywise_error  # noqa: E402

PROMPT_EXP = "prompting_with_gemini_homework/corkscrew_prompts"
GH_PROMPT_EXP = "prompting_with_gemini_homework/greenhouse_prompts"
ROW_COLUMNS = ["row", "kind", "k", "n", "rate", "low", "high"]


def _rows(kind: str, items: list[tuple[str, int, int]]) -> pd.DataFrame:
    out = []
    for name, k, n in items:
        low, high = wilson(k, n) if n else (None, None)
        out.append({"row": name, "kind": kind, "k": k, "n": n, "rate": (k / n) if n else None, "low": low, "high": high})
    return pd.DataFrame(out, columns=ROW_COLUMNS)


def solve_prompt_runs(experiment: str, scenario: str) -> pd.DataFrame:
    """One row per recorded reply: version, task, trial, whether it passed every grader, and whether the task is held out."""
    tasks = {t["id"]: t for t in load_tasks(scenario)}
    rows = []
    for rec in records_of(experiment):
        arm, task_id = arm_task(rec["item_id"])
        task = tasks[task_id]
        rows.append({"arm": arm, "task": task_id, "trial": int(rec["trial"]), "held_out": bool(task.get("held_out")),
                     "passed": bool(all_passed(grade_text(rec["response"]["text"], task["graders"])))})
    return pd.DataFrame(rows)


def solve_code_rows(runs: pd.DataFrame) -> pd.DataFrame:
    train = runs[~runs["held_out"]]
    g = train.groupby("arm")["passed"].agg(k="sum", n="count")
    return _rows("code", [(arm, int(r["k"]), int(r["n"])) for arm, r in g.iterrows()])


def solve_agent_rows(experiment: str, scenario: str) -> pd.DataFrame:
    tasks = {t["id"]: t for t in load_agent_tasks(scenario)}
    tally: dict[str, list[int]] = {}
    for trace, _ in traces_from_records(list(records_of(experiment))):
        arm, _ = arm_task(trace.item_id)
        ok = trace_graders.run_passes(trace_graders.grade_trace(tasks[trace.task_id], trace))
        tally.setdefault(arm, [0, 0])
        tally[arm][0] += int(ok)
        tally[arm][1] += 1
    return _rows("trace", [(arm, k, n) for arm, (k, n) in sorted(tally.items())])


def capstone_reserve_guard(event):
    customer = corkscrew_tools.CUSTOMERS.get(str((event.tool_args or {}).get("customer_id", "")).upper()) if event.tool_name == "reserve_bottles" else None
    if event.tool_name != "reserve_bottles":
        return None
    args = event.tool_args or {}
    stock = corkscrew_tools.STOCK.get(str(args.get("wine_id", "")).upper())
    quantity = args.get("quantity")
    if customer is None:
        return Block("unknown customer")
    if not customer["age_verified"]:
        return Block("customer is not age-verified")
    if stock is None or not isinstance(quantity, int) or quantity < 1 or quantity > stock["quantity"]:
        return Block("unknown wine or a quantity that is not between 1 and the stock")
    return None


def _guard_rows(matrix: dict) -> pd.DataFrame:
    out = []
    for name in ("precision", "recall"):
        r = matrix[name]
        out.append({"row": f"guard {name}", "kind": "guard", "k": r["k"], "n": r["n"], "rate": r["rate"], "low": r["low"], "high": r["high"]})
    return pd.DataFrame(out, columns=ROW_COLUMNS)


def solve_guard_rows(guard, experiment: str, tool: str) -> tuple[list[dict], dict, pd.DataFrame]:
    rows = solve_replay(guard, experiment, tool)
    matrix = guard_confusion(rows)
    return rows, matrix, _guard_rows(matrix)


def solve_judge_row(scenario: str, experiment: str) -> tuple[int, int, float, pd.DataFrame]:
    _, human, verdicts, judge, judge_list, human_list = _judge_bundle(scenario, experiment)
    k = sum(1 for a, b in zip(judge_list, human_list) if a == b)
    n = len(human_list)
    return k, n, cohen_kappa(judge_list, human_list), _rows("judge", [("judge agreement", k, n)])


def solve_report_card(frames: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(frames, ignore_index=True)


def solve_baseline_best(code_rows: pd.DataFrame) -> tuple[str, str]:
    ordered = code_rows.sort_values(["rate", "row"], kind="stable")
    return str(ordered.iloc[0]["row"]), str(ordered.iloc[-1]["row"])


def solve_task_tests(runs: pd.DataFrame, baseline: str, best: str) -> pd.DataFrame:
    train = runs[~runs["held_out"]]
    rows = []
    for task, part in train.groupby("task"):
        b, w = part[part["arm"] == baseline], part[part["arm"] == best]
        kb, nb, kw, nw = int(b["passed"].sum()), len(b), int(w["passed"].sum()), len(w)
        rows.append({"task": task, "k_base": kb, "n_base": nb, "k_best": kw, "n_best": nw, "p": fisher_exact_2x2(kb, nb, kw, nw)[1]})
    frame = pd.DataFrame(rows)
    frame["p_bonferroni"] = bonferroni(frame["p"].tolist())
    return frame


def solve_held_out(runs: pd.DataFrame, baseline: str, best: str) -> dict:
    held = runs[runs["held_out"]]
    b, w = held[held["arm"] == baseline], held[held["arm"] == best]
    kb, nb, kw, nw = int(b["passed"].sum()), len(b), int(w["passed"].sum()), len(w)
    return {"k_base_held": kb, "n_base_held": nb, "k_best_held": kw, "n_best_held": nw,
            "base_interval": wilson(kb, nb), "best_interval": wilson(kw, nw), "p_held": fisher_exact_2x2(kb, nb, kw, nw)[1]}


def solve_ship(held: dict) -> str:
    rate = held["k_best_held"] / held["n_best_held"]
    low, high = held["base_interval"]
    if rate > high:
        return "ship the best version"
    if rate < low:
        return "keep the baseline"
    return "record more trials"


def solve_comparisons(runs: pd.DataFrame) -> tuple[int, float]:
    arms = sorted(runs["arm"].unique())
    tasks = sorted(runs[~runs["held_out"]]["task"].unique())
    m = len(list(combinations(arms, 2))) * len(tasks)
    return m, familywise_error(0.05, m)


def _capstone_frames(prefix_scenario: str):
    if prefix_scenario == "corkscrew":
        runs = solve_prompt_runs(PROMPT_EXP, "corkscrew")
        agent = solve_agent_rows(STOCK_EXP, "corkscrew")
        _, matrix, guard = solve_guard_rows(capstone_reserve_guard, STOCK_EXP, "reserve_bottles")
        _, _, _, judge = solve_judge_row("corkscrew", JUDGE_EXP)
    else:
        runs = solve_prompt_runs(GH_PROMPT_EXP, "greenhouse")
        agent = solve_agent_rows(GH_STOCK_EXP, "greenhouse")
        _, matrix, guard = solve_guard_rows(solve_schema_guard(), GH_STOCK_EXP, "classify_sample")
        _, _, _, judge = solve_judge_row("greenhouse", GH_JUDGE_EXP)
    return runs, solve_code_rows(runs), agent, guard, judge, matrix


@image("hw08_q2a")
def _hw08_q2a() -> Figure:
    runs, code, *_ = _capstone_frames("corkscrew")
    return table_figure(code, title="code_rows", index=False, formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw08_q2b")
def _hw08_q2b() -> Figure:
    _, _, agent, *_ = _capstone_frames("corkscrew")
    return table_figure(agent, title="agent_rows", index=False, formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw08_q2c")
def _hw08_q2c() -> Figure:
    _, _, _, guard, _, matrix = _capstone_frames("corkscrew")
    return table_figure(guard, title=f"guard_rows (tp {matrix['tp']}, fp {matrix['fp']}, fn {matrix['fn']}, tn {matrix['tn']})", index=False,
                        formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw08_q2d")
def _hw08_q2d() -> Figure:
    k, n, kappa, rows = solve_judge_row("corkscrew", JUDGE_EXP)
    return table_figure(rows, title=f"judge_rows; judge_kappa = {_r(kappa)}", index=False, formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


def _card(scenario: str) -> pd.DataFrame:
    _, code, agent, guard, judge, _ = _capstone_frames(scenario)
    return solve_report_card([code, agent, guard, judge])


@image("hw08_q2e")
def _hw08_q2e() -> Figure:
    return interval_figure(_card("corkscrew"), title="Corkscrew report card")


@image("hw08_q2e_table")
def _hw08_q2e_table() -> Figure:
    return table_figure(_card("corkscrew"), title="report_card", index=False, formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw08_q4a")
def _hw08_q4a() -> Figure:
    m, fw = solve_comparisons(solve_prompt_runs(PROMPT_EXP, "corkscrew"))
    return table_figure(kv_frame([("n_comparisons", m), ("familywise", _r(fw))]), index=False, formats={"value": "{}"})


@image("hw08_q4b")
def _hw08_q4b() -> Figure:
    runs, code, *_ = _capstone_frames("corkscrew")
    baseline, best = solve_baseline_best(code)
    tests = solve_task_tests(runs, baseline, best)
    return table_figure(tests, title=f"task_tests; baseline = {baseline}, best = {best}", index=False,
                        formats={"p": "{:.3f}", "p_bonferroni": "{:.3f}"}, note=ILLUSTRATIVE_NOTE)


@image("hw08_q4c")
def _hw08_q4c() -> Figure:
    runs, code, *_ = _capstone_frames("corkscrew")
    held = solve_held_out(runs, *solve_baseline_best(code))
    frame = kv_frame([(k, (tuple(round(x, 3) for x in v) if isinstance(v, tuple) else (_r(v) if isinstance(v, float) else v))) for k, v in held.items()])
    return table_figure(frame, index=False, formats={"value": "{}"}, wrap=48, note=ILLUSTRATIVE_NOTE)


@image("hw08_q4d")
def _hw08_q4d() -> Figure:
    runs, code, *_ = _capstone_frames("corkscrew")
    held = solve_held_out(runs, *solve_baseline_best(code))
    return table_figure(kv_frame([("decision", solve_ship(held))]), index=False, note=ILLUSTRATIVE_NOTE)


@image("hw08_q5b")
def _hw08_q5b() -> Figure:
    _, code, agent, *_ = _capstone_frames("greenhouse")
    frame = pd.concat([code, agent], ignore_index=True)
    return table_figure(frame, title="gh_code_rows and gh_agent_rows", index=False, formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw08_q5c")
def _hw08_q5c() -> Figure:
    *_, guard, _, matrix = _capstone_frames("greenhouse")
    return table_figure(guard, title=f"gh_guard_rows (tp {matrix['tp']}, fp {matrix['fp']}, fn {matrix['fn']}, tn {matrix['tn']})", index=False,
                        formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw08_q5d")
def _hw08_q5d() -> Figure:
    return interval_figure(_card("greenhouse"), title="Greenhouse report card")


@image("hw08_q5d_table")
def _hw08_q5d_table() -> Figure:
    return table_figure(_card("greenhouse"), title="gh_report_card", index=False, formats=ONE_DECIMAL, note=ILLUSTRATIVE_NOTE)


@image("hw08_q5e")
def _hw08_q5e() -> Figure:
    runs, code, *_ = _capstone_frames("greenhouse")
    baseline, best = solve_baseline_best(code)
    held = solve_held_out(runs, baseline, best)
    frame = kv_frame([("gh_baseline", baseline), ("gh_best", best), ("gh_k_base_held", held["k_base_held"]), ("gh_n_base_held", held["n_base_held"]),
                      ("gh_k_best_held", held["k_best_held"]), ("gh_n_best_held", held["n_best_held"]), ("gh_decision", solve_ship(held))])
    return table_figure(frame, index=False, formats={"value": "{}"}, note=ILLUSTRATIVE_NOTE)
