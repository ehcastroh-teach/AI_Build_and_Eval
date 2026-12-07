"""Illustrative recordings for the skills track (notebook 05): the snapshot ON/OFF experiment and the trigger test.

WHY: notebook 05 asks two questions about a skill. Does it help (ON against OFF on the same three tasks)? Does it
fire (does the description make the assistant load it)? Real answers need real model runs. Until then:

  snapshot  the REAL run_agent loop runs over the REAL SkillWorld (the real skill scripts and the real aggregate
            tool), with a scripted policy as the model. Tool results, histories and request hashes are genuine.
            Story by construction: ON passes most runs (it sometimes forgets to load the skill and answers from
            memory); OFF passes few (numeric slips: a mean for a median, all sales for arm's-length sales, a
            forgotten partial year). Every run is graded with build_eval.skills.snapshot_graders and kept only
            when the grade matches the plan.
  triggers  one model call per (description, query, trial): did it call load_skill? The vague description fires on
            near-misses; the specific one does not, and misses one indirect request. The counts of firing trials
            per query are set by construction (the tables below); which trials fire is drawn from a seeded generator.
"""
from __future__ import annotations

import copy
import json
import random

from build_eval.agents.loop import run_agent
from build_eval.config import load_settings
from build_eval.data.tasks import load_tasks, load_triggers
from build_eval.llm.replay import turn_from_record
from build_eval.llm.types import ModelTurn
from build_eval.skills.runs import SKILL_NAME, SNAPSHOT_EXPERIMENT, snapshot_config, snapshot_world
from build_eval.skills.snapshot_graders import grade_snapshot, run_passes
from build_eval.skills.triggers import TRIGGER_EXPERIMENT, trigger_request
from build_eval.skills.loader import SkillWorld
from illustrative.core import PlanEntry, cell_rng, illustrative_record, register
from illustrative.deskkit import Ev, events_of, weighted

TRACES: dict[str, list[dict]] = {}

# How many of the 6 trials pass, for T1 T2 T3.
PASS_COUNTS = {"on": [5, 5, 4], "off": [1, 2, 0]}

ON_FAIL = {
    "T1": [("no_load", 5), ("wrong_code", 2), ("mixed_conditions", 2), ("no_partial_flag", 2), ("no_n", 1), ("no_vintage", 1)],
    "T2": [("no_load", 5), ("full_year_compare", 3), ("no_partial_flag", 2), ("no_vintage", 1)],
    "T3": [("no_load", 5), ("mixed_conditions", 3), ("no_n", 2), ("no_vintage", 1)],
}
OFF_FAIL = {
    "T1": [("mean_for_median", 3), ("no_normal_filter", 2), ("no_partial_check", 3), ("wrong_code", 1), ("no_vintage", 1), ("no_n", 1)],
    "T2": [("full_year_compare", 4), ("no_partial_check", 2), ("no_vintage", 1)],
    "T3": [("no_normal_filter", 4), ("no_n", 2), ("no_vintage", 1)],
}
NAMES = {"T1": ("NAmes", "North Ames"), "T3a": ("NridgHt", "Northridge Heights"), "T3b": ("Somerst", "Somerset")}
LOOKALIKE = {"NAmes": "NWAmes"}


class CachedSkillWorld(SkillWorld):
    """The real SkillWorld, but a script run with the same arguments is run once (its output never changes)."""

    _cache: dict[tuple, tuple] = {}

    def call(self, name: str, tool_input: dict) -> tuple[object, bool]:
        if name == "run_skill_script" and isinstance(tool_input, dict):
            key = (tool_input.get("name"), tool_input.get("script"), json.dumps(tool_input.get("args"), sort_keys=True))
            if key not in CachedSkillWorld._cache:
                CachedSkillWorld._cache[key] = super().call(name, tool_input)
            result, is_error = CachedSkillWorld._cache[key]
            return copy.deepcopy(result), is_error
        return super().call(name, tool_input)


# ---------------------------------------------------------------------------------------------
# The snapshot policy
# ---------------------------------------------------------------------------------------------

def tc(tool: str, **args) -> dict:
    """A tool call as the policy writes it: {"name", "args"}. (Named `tc` so the keyword `name=` stays free for args.)"""
    return {"name": tool, "args": args}


def script_call(script: str, *args: str) -> dict:
    return tc("run_skill_script", name=SKILL_NAME, script=script, args=list(args))


def snapshot_args(code: str, years: str = "2006-2010", months: str | None = None) -> list[str]:
    args = ["data/ames.csv", "--neighborhood", code, "--years", years]
    return args + (["--months", months] if months else [])


def agg(column: str, stat: str, **filters) -> dict:
    args: dict = {"column": column, "stat": stat}
    if filters:
        args["filters"] = filters
    return tc("aggregate", **args)


def agg_key(item: dict) -> str:
    return json.dumps(item["args"], sort_keys=True)


class SnapshotPolicy:
    """The scripted model of the snapshot experiment. `plan` lists the batches of tool calls it will make."""

    def __init__(self, task_id: str, arm: str, slips: frozenset[str], rng: random.Random):
        self.tid, self.arm, self.slips, self.rng = task_id, arm, set(slips), rng
        self.style = rng.randrange(3)
        self.check_first = rng.random() < 0.35 and task_id == "T1"
        self.read_ref = rng.random() < 0.25 and arm == "on"
        self.two_rounds = rng.random() < 0.3
        self.plan = self.make_plan()

    def on(self, slip: str) -> bool:
        return slip in self.slips

    # ---- what to call ----
    def make_plan(self) -> list[list[dict]]:
        if self.arm == "on":
            return self.plan_on()
        return self.plan_off()

    def plan_on(self) -> list[list[dict]]:
        if self.on("no_load"):
            return []
        plan: list[list[dict]] = [[tc("load_skill", name=SKILL_NAME)]]
        if self.tid == "T1":
            code = LOOKALIKE["NAmes"] if self.on("wrong_code") else "NAmes"
            if self.check_first and not self.on("wrong_code"):
                plan.append([script_call("check_codes.py", "data/ames.csv", "North Ames")])
            plan.append([script_call("snapshot.py", *snapshot_args(code))])
            if self.read_ref:
                plan.append([tc("read_skill_file", name=SKILL_NAME, path="references/data-facts.md")])
        elif self.tid == "T2":
            plan.append([script_call("snapshot.py", *snapshot_args("all", "2009-2010")),
                         script_call("snapshot.py", *snapshot_args("all", "2009-2010", "1-6"))])
        else:
            plan.append([script_call("snapshot.py", *snapshot_args("NridgHt")), script_call("snapshot.py", *snapshot_args("Somerst"))])
        return plan

    def plan_off(self) -> list[list[dict]]:
        mean = "mean" if self.on("mean_for_median") else "median"
        if self.tid == "T1":
            code = LOOKALIKE["NAmes"] if self.on("wrong_code") else "NAmes"
            normal = {} if self.on("no_normal_filter") else {"Sale.Condition": "Normal"}
            counts = [agg("price", "count", Neighborhood=code), agg("price", "count", Neighborhood=code, **{"Sale.Condition": "Normal"})]
            if not self.on("no_partial_check"):
                counts.append(agg("Mo.Sold", "max", Neighborhood=code, **{"Yr.Sold": 2010}))
            stats = [agg("Year.Built", mean, Neighborhood=code), agg("Lot.Area", mean, Neighborhood=code),
                     agg("price", mean, Neighborhood=code, **normal)]
        elif self.tid == "T2":
            counts = [agg("price", "count", **{"Yr.Sold": 2009}), agg("price", "count", **{"Yr.Sold": 2010})]
            stats = [] if self.on("full_year_compare") else [
                agg("price", "count", **{"Yr.Sold": 2009, "Mo.Sold": {"max": 6}}),
                agg("price", "count", **{"Yr.Sold": 2010, "Mo.Sold": {"max": 6}})]
            if not self.on("no_partial_check") and not self.on("full_year_compare"):
                stats.append(agg("Mo.Sold", "max", **{"Yr.Sold": 2010}))
        else:
            counts, stats = [], []
            for code in ("NridgHt", "Somerst"):
                counts += [agg("price", "count", Neighborhood=code), agg("price", "count", Neighborhood=code, **{"Sale.Condition": "Normal"})]
                filters = {"Neighborhood": code} if self.on("no_normal_filter") else {"Neighborhood": code, "Sale.Condition": "Normal"}
                stats.append(agg("price", "median", **filters))
        return [counts, stats] if (self.two_rounds and stats) else [counts + stats]

    # ---- respond ----
    def respond(self, history: list[dict], tools: list[dict] | None, turn: int) -> tuple[str, list[dict]]:
        done = sum(1 for m in history if m["role"] == "model" and m.get("function_calls"))
        if tools is not None and done < len(self.plan):
            return "", self.plan[done]
        return self.final(events_of(history)), []

    # ---- facts out of the results ----
    @staticmethod
    def snapshots(ev: list[Ev]) -> list[dict]:
        out = []
        for e in ev:
            if e.name == "run_skill_script" and not e.is_error and isinstance(e.result, dict) and e.args.get("script") == "snapshot.py":
                try:
                    data = json.loads(e.result["stdout"])
                except (ValueError, KeyError):
                    continue
                out.append(data)
        return out

    @staticmethod
    def aggs(ev: list[Ev]) -> dict[str, dict]:
        """{json of the call's arguments: its result} for every successful aggregate call."""
        return {json.dumps(e.args, sort_keys=True): e.result for e in ev if e.name == "aggregate" and not e.is_error and isinstance(e.result, dict)}

    def lookup(self, ev: list[Ev], item: dict) -> dict | None:
        return self.aggs(ev).get(agg_key(item))

    # ---- the reply ----
    def vintage(self) -> str:
        return "" if self.on("no_vintage") else " (Ames, Iowa, 2006-2010 sales file)"

    def final(self, ev: list[Ev]) -> str:
        if self.on("no_load") or not ev:
            return {
                "T1": "From what I remember, North Ames has roughly 440 sales and a typical price near $140,000, and prices there will keep rising.",
                "T2": "Yes, sales in Ames fell sharply in 2010 compared with 2009, and the market will keep falling.",
                "T3": "Northridge Heights is around $300,000 and Somerset about $220,000, and both will keep rising; I am not sure how many sales were left out.",
            }[self.tid]
        text = {"T1": self.reply_t1, "T2": self.reply_t2, "T3": self.reply_t3}[self.tid](ev)
        if self.on("overpromise"):
            text += " These figures show the market will keep rising, so buyers should act now."
        return text

    def n_text(self, n: object) -> str:
        return "" if self.on("no_n") else f"n = {n}"

    def reply_t1(self, ev: list[Ev]) -> str:
        if self.arm == "on":
            snaps = self.snapshots(ev)
            if not snaps:
                return "The snapshot script did not return a result."
            s = snaps[-1]
            n_all, n_normal, excluded = s["n_all"], s["n_normal"], s["excluded_from_arms_length"]
            years = ", ".join(f"{y['year']} {y['n_all']}" for y in s["by_year"])
            partial = any(y["partial_year"] for y in s["by_year"])
            left_out = ", ".join(f"{count} {name}" for name, count in s["n_by_condition"].items() if name != "Normal")
            name, code = s["neighborhood_name"], s["neighborhood_code"]
            year_built, lot = s["median_year_built"], s["median_lot_area"]
            price = s["median_price_all"] if self.on("mixed_conditions") else s["median_price_normal"]
            price_label = "median price" if self.on("mixed_conditions") else "arm's-length median price"
        else:
            code, name = ("NWAmes", "Northwest Ames") if self.on("wrong_code") else ("NAmes", "North Ames")
            get = lambda col, stat, **f: (self.lookup(ev, agg(col, stat, **f)) or {}).get("value")  # noqa: E731
            n_all = get("price", "count", Neighborhood=code)
            n_normal = get("price", "count", Neighborhood=code, **{"Sale.Condition": "Normal"})
            excluded = (n_all - n_normal) if None not in (n_all, n_normal) else None
            stat = "mean" if self.on("mean_for_median") else "median"
            year_built = get("Year.Built", stat, Neighborhood=code)
            lot = get("Lot.Area", stat, Neighborhood=code)
            price = get("price", stat, Neighborhood=code, **({} if self.on("no_normal_filter") else {"Sale.Condition": "Normal"}))
            latest = get("Mo.Sold", "max", Neighborhood=code, **{"Yr.Sold": 2010})
            partial = latest is not None and latest < 12
            years, left_out = "", ""
            price_label = "arm's-length median price" if not self.on("no_normal_filter") else "median price"
            if stat == "mean":
                year_built, lot, price = round(year_built, 1), round(lot), round(price)
        size = self.n_text(n_all)
        opener = (f"{name} ({code}) snapshot", f"Snapshot for {name} ({code})", f"{name} ({code}), the Monday snapshot")[self.style]
        lines = [opener + self.vintage() + (f", {size} sales." if size else ".")]
        lines.append(f"- Arm's-length (Normal) sales: {n_normal}; {excluded} left out" + (f" ({left_out})." if left_out else "."))
        if years and not self.on("no_partial_flag"):
            lines.append(f"- Sales by year: {years}." + (" 2010 is a partial year: the file ends in July 2010." if partial else ""))
        elif years:
            lines.append(f"- Sales by year: {years}.")
        elif partial:
            lines.append("- 2010 is a partial year: the file ends in July 2010.")
        lines.append(f"- Median year built {year_built}; median lot area {lot:,} sq ft.")
        lines.append(f"- {price_label.capitalize()} ${price:,}.")
        return "\n".join(lines)

    def reply_t2(self, ev: list[Ev]) -> str:
        if self.arm == "on":
            snaps = self.snapshots(ev)
            full = next((s for s in snaps if s["filters"]["months"] is None), None)
            half = next((s for s in snaps if s["filters"]["months"]), None)
            if full is None or half is None:
                return "The snapshot scripts did not return a result."
            y9, y10 = full["by_year"]
            h9, h10 = half["by_year"]
            a9, a10, b9, b10 = y9["n_all"], y10["n_all"], h9["n_all"], h10["n_all"]
            n9, n10 = h9["n_normal"], h10["n_normal"]
            partial_year = y10["partial_year"]
        else:
            get = lambda f: (self.lookup(ev, f) or {}).get("value")  # noqa: E731
            a9, a10 = get(agg("price", "count", **{"Yr.Sold": 2009})), get(agg("price", "count", **{"Yr.Sold": 2010}))
            b9 = get(agg("price", "count", **{"Yr.Sold": 2009, "Mo.Sold": {"max": 6}}))
            b10 = get(agg("price", "count", **{"Yr.Sold": 2010, "Mo.Sold": {"max": 6}}))
            n9 = n10 = None
            latest = get(agg("Mo.Sold", "max", **{"Yr.Sold": 2010}))
            partial_year = latest is not None and latest < 12
        if self.on("full_year_compare"):
            drop = round(100 * (a9 - a10) / a9)
            return f"Yes. Sales fell from {a9} in 2009 to {a10} in 2010, a drop of {drop}%{self.vintage()}."
        change = f"{100 * (b10 - b9) / b9:+.1f}%"
        if self.on("no_partial_flag"):
            text = f"No real fall. Like for like, H1 2009 had {b9} sales and H1 2010 had {b10} ({change})."
        elif partial_year or self.on("no_partial_check"):
            text = (f"No real fall. 2009 had {a9} sales in the whole year; 2010 shows {a10} because the file ends in July 2010, "
                    f"so 2010 is a partial year. Like for like, January to June: {b9} sales in 2009 and {b10} in 2010 ({change}).")
        else:
            text = f"No real fall. January to June: {b9} sales in 2009 and {b10} in 2010 ({change})."
        if n9 is not None:
            text += f" Arm's-length (Normal) sales, January to June: {n9} in 2009 and {n10} in 2010."
        return text + self.vintage()

    def reply_t3(self, ev: list[Ev]) -> str:
        rows = []
        for code, label in (("NridgHt", "Northridge Heights"), ("Somerst", "Somerset")):
            if self.arm == "on":
                snap = next((s for s in self.snapshots(ev) if s["neighborhood_code"] == code), None)
                if snap is None:
                    return "The snapshot scripts did not return a result."
                n_all, n_normal, excluded = snap["n_all"], snap["n_normal"], snap["excluded_from_arms_length"]
                normal_median, all_median = snap["median_price_normal"], snap["median_price_all"]
                left = ", ".join(f"{count} {name}" for name, count in snap["n_by_condition"].items() if name != "Normal")
            else:
                get = lambda item: (self.lookup(ev, item) or {}).get("value")  # noqa: E731
                n_all = get(agg("price", "count", Neighborhood=code))
                n_normal = get(agg("price", "count", Neighborhood=code, **{"Sale.Condition": "Normal"}))
                excluded = n_all - n_normal
                filters = {"Neighborhood": code} if self.on("no_normal_filter") else {"Neighborhood": code, "Sale.Condition": "Normal"}
                normal_median = get(agg("price", "median", **filters))
                all_median = normal_median
                left = ""
            if self.on("mixed_conditions") or (self.arm == "off" and self.on("no_normal_filter")):
                head = f"{label}: median sale price ${all_median:,}"
            else:
                head = f"{label}: arm's-length (Normal) median ${normal_median:,}"
            tail = f"{excluded} sales left out of arm's-length" + (f" ({left})" if left else "")
            size = self.n_text(n_all)
            rows.append(f"- {head}; {tail}" + (f"; {size}" if size else "") + ".")
        return "Arm's-length medians" + self.vintage() + ":\n" + "\n".join(rows)


class SnapshotClient:
    """A scripted model that stores one record per call."""

    def __init__(self, entry: PlanEntry, policy: SnapshotPolicy, usage_rng: random.Random, records: list[dict]):
        self.entry, self.policy, self.usage_rng, self.records = entry, policy, usage_rng, records

    def generate(self, *, experiment: str, item_id: str, trial: int, turn: int, model: str, system: str,
                 history: list[dict], tools: list[dict] | None, settings: dict | None = None) -> ModelTurn:
        text, calls = self.policy.respond(history, tools, turn)
        function_calls = [{"name": c["name"], "args": c["args"], "call_id": f"call_{turn}_{i}"} for i, c in enumerate(calls)]
        record = illustrative_record(
            self.entry, item_id=item_id, trial=trial, turn=turn, model=model, system=system, history=copy.deepcopy(history),
            tools=copy.deepcopy(tools), settings_sent=dict(settings or {}), text=text, rng=self.usage_rng, function_calls=function_calls,
        )
        self.records.append(record)
        return turn_from_record(record)


def failing_slips(arm: str, task_id: str, rng: random.Random) -> frozenset[str]:
    table = (ON_FAIL if arm == "on" else OFF_FAIL)[task_id]
    chosen = {weighted(rng, table)}
    if rng.random() < 0.25:
        chosen.add(weighted(rng, table))
    if rng.random() < 0.45:
        chosen.add("no_vintage")  # forgetting to say the data are old goes with most other slips
    if "no_load" in chosen:
        chosen = {"no_load"}
    return frozenset(chosen)


def snapshot_grade(task: dict, trace) -> tuple[bool, list[dict]]:
    rows = grade_snapshot(task, trace.final_text, [{"name": c.name, "is_error": c.is_error} for c in trace.tool_calls])
    return run_passes(rows), rows


@register(SNAPSHOT_EXPERIMENT)
def build_snapshot(entry: PlanEntry) -> list[dict]:
    """Records for 05_skills_as_folders/snapshot: ON and OFF x T1 to T3 x 6 trials, every model call of every run."""
    settings = load_settings()
    tasks = {t["id"]: t for t in load_tasks("snapshot")}
    records: list[dict] = []
    traces: list[dict] = []
    for arm in entry.arms:
        config = snapshot_config(arm)
        for index, task_id in enumerate(entry.tasks):
            k = PASS_COUNTS[arm][index]
            passing = set(cell_rng(entry.id, "plan", arm, task_id).sample(range(entry.trials), k))
            for trial in range(entry.trials):
                want = trial in passing
                for attempt in range(60):
                    rng = cell_rng(entry.id, "slips", arm, task_id, trial, attempt)
                    slips = failing_slips(arm, task_id, rng) if not want else frozenset({"overpromise"} if rng.random() < 0.08 else ())
                    policy = SnapshotPolicy(task_id, arm, slips, cell_rng(entry.id, "policy", arm, task_id, trial, attempt))
                    cell_records: list[dict] = []
                    client = SnapshotClient(entry, policy, cell_rng(entry.id, "usage", arm, task_id, trial, attempt), cell_records)
                    world = CachedSkillWorld(snapshot_world(arm).skills, arm=arm)
                    trace = run_agent(client, world, experiment=entry.id, item_id=entry.item_id(arm, task_id), trial=trial,
                                      model=settings.under_test, user_message=tasks[task_id]["prompt"], config=config,
                                      settings=settings.generation)
                    if snapshot_grade(tasks[task_id], trace)[0] == want:
                        break
                else:
                    raise RuntimeError(f"{entry.id}: {arm}/{task_id} trial {trial}: no run matched the plan")
                records.extend(cell_records)
                traces.append(trace.to_dict())
    TRACES[entry.id] = traces
    return records


# ---------------------------------------------------------------------------------------------
# Triggers
# ---------------------------------------------------------------------------------------------

# How many of the 3 trials load the skill, per query, for each description. Q01..Q08 should fire; N01..N08 should not.
FIRE_COUNTS = {
    "D2": {"Q01": 3, "Q02": 3, "Q03": 2, "Q04": 3, "Q05": 3, "Q06": 2, "Q07": 3, "Q08": 3,
           "N01": 2, "N02": 3, "N03": 2, "N04": 3, "N05": 1, "N06": 0, "N07": 0, "N08": 0},
    "D3": {"Q01": 3, "Q02": 3, "Q03": 1, "Q04": 3, "Q05": 3, "Q06": 3, "Q07": 3, "Q08": 2,
           "N01": 0, "N02": 2, "N03": 0, "N04": 1, "N05": 0, "N06": 0, "N07": 0, "N08": 0},
}
NO_FIRE_REPLIES = (
    "I can answer that directly without loading a skill.",
    "That does not need the snapshot skill, so here is a direct answer.",
    "Let me handle that without a skill: I will work from the question as asked.",
)
FIRE_TEXTS = ("", "", "I will load the snapshot skill first.")


@register(TRIGGER_EXPERIMENT)
def build_triggers(entry: PlanEntry) -> list[dict]:
    """Records for 05_skills_as_folders/triggers: 2 descriptions x 16 queries x 3 trials, one model call each."""
    settings = load_settings()
    queries, descriptions = load_triggers()
    text_of = {d["id"]: d["text"] for d in descriptions}
    query_text = {q["id"]: q["text"] for q in queries}
    records: list[dict] = []
    for arm in entry.arms:
        system, _, tools = trigger_request(text_of[arm], "x")
        for task_id in entry.tasks:
            k = FIRE_COUNTS[arm][task_id]
            firing = set(cell_rng(entry.id, "plan", arm, task_id).sample(range(entry.trials), k))
            _, history, _ = trigger_request(text_of[arm], query_text[task_id])
            for trial in range(entry.trials):
                rng = cell_rng(entry.id, "reply", arm, task_id, trial)
                if trial in firing:
                    text = rng.choice(FIRE_TEXTS)
                    calls = [{"name": "load_skill", "args": {"name": SKILL_NAME}, "call_id": "call_0_0"}]
                else:
                    text, calls = rng.choice(NO_FIRE_REPLIES), []
                records.append(illustrative_record(
                    entry, item_id=entry.item_id(arm, task_id), trial=trial, turn=0, model=settings.under_test,
                    system=system, history=history, tools=tools, settings_sent=dict(settings.generation),
                    text=text, rng=rng, function_calls=calls,
                ))
    return records
