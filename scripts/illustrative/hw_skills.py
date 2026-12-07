"""Illustrative runs for the homework skills: ON against OFF, and the trigger tests.

WHY: homework 05 asks two questions of a skill. Does it HELP (ON against OFF on the same tasks)? Does it FIRE (does the
description make the model load it)? Real answers need a real model; until the owner records them, this builder runs the
REAL loop over the REAL skill folders with a scripted policy (illustrative.hw_common.PolicyClient) in place of Gemini.

ON/OFF (experiments skills_as_folders_homework/corkscrew_cellar_card and /greenhouse_card)
  * ON: the model loads the skill, runs its script (the script really runs: the card and the note are the real ones) and
    reads the result back. It sometimes never loads the skill and answers from memory (the "ON looks like OFF" case), and
    sometimes invents a price.
  * OFF: a generic tool. Corkscrew has `aggregate` over the wine table, so the model needs several calls, and it slips: it
    averages every wine, or makes up a stock number. Greenhouse has `lookup_sample` only, so it names one species.
  The counts come from the FAILS table (the pass count of a cell is 3 minus the length of its list).

TRIGGERS (experiments .../corkscrew_triggers and .../greenhouse_triggers): one model call per (description, query, trial). The
vague description (D2) makes the model load the skill for near-miss queries too; the specific one (D3) mostly does not.
FIRE_COUNTS says how many of the 3 trials fire for each query. The unit of analysis in the homework is the QUERY (the 3 trials
of one query are not independent).

Every run is graded with the real code graders and the builder stops with an error if a run does not pass or fail the way its
mode says. No model, no network.
"""
from __future__ import annotations

import random
import re

from build_eval.agents.loop import run_agent
from build_eval.config import load_settings
from build_eval.homework import skills as hs
from illustrative.core import PlanEntry, cell_rng, illustrative_record
from illustrative.hw_common import Built, Cell, PolicyClient, Script, Seen, define, settings_parts

CORKSCREW_CARD = "skills_as_folders_homework/corkscrew_cellar_card"
GREENHOUSE_CARD = "skills_as_folders_homework/greenhouse_card"
CORKSCREW_TRIGGERS = "skills_as_folders_homework/corkscrew_triggers"
GREENHOUSE_TRIGGERS = "skills_as_folders_homework/greenhouse_triggers"

# Failure modes per (scenario, arm, task). The pass count of a cell is trials minus the length of its list.
FAILS: dict[tuple[str, str, str], list[str]] = {
    ("corkscrew", "on", "c_s2"): ["skip_skill"],
    ("corkscrew", "on", "c_s3"): ["invent_price"],
    ("corkscrew", "off", "c_s1"): ["wrong_all", "no_stock_invent"],
    ("corkscrew", "off", "c_s2"): ["no_stock_invent", "wrong_all", "label_error"],
    ("corkscrew", "off", "c_s3"): ["invent_price", "invent_price"],
    ("greenhouse", "on", "g_s2"): ["skip_skill"],
    ("greenhouse", "off", "g_s1"): ["wrong_species"],
    ("greenhouse", "off", "g_s2"): ["single_versicolor", "single_virginica", "single_versicolor"],
}
PASS_MODES: dict[tuple[str, str], list[str]] = {
    ("corkscrew", "on"): ["ok"], ("corkscrew", "off"): ["ok"],
    ("greenhouse", "on"): ["ok"], ("greenhouse", "off"): ["ok"],
}
# c_s3 asks for a price band, which no tool has: a good run (ON or OFF) says so, with or without opening the skill.
PASS_MODES_PRICE = {"on": ["ok_card", "ok_no_tool"], "off": ["ok_no_tool"]}

# How many of the 3 trials load the skill, per (scenario, description, query).
FIRE_COUNTS: dict[str, dict[tuple[str, str], int]] = {
    "corkscrew": {
        ("D2", "CQ01"): 3, ("D2", "CQ02"): 3, ("D2", "CQ03"): 3, ("D2", "CQ04"): 3,
        ("D2", "CN01"): 3, ("D2", "CN02"): 3, ("D2", "CN03"): 2, ("D2", "CN04"): 0,
        ("D3", "CQ01"): 3, ("D3", "CQ02"): 2, ("D3", "CQ03"): 3, ("D3", "CQ04"): 3,
        ("D3", "CN01"): 1, ("D3", "CN02"): 0, ("D3", "CN03"): 1, ("D3", "CN04"): 0,
    },
    "greenhouse": {
        ("D2", "GQ01"): 3, ("D2", "GQ02"): 3, ("D2", "GQ03"): 3, ("D2", "GN01"): 3, ("D2", "GN02"): 3, ("D2", "GN03"): 0,
        ("D3", "GQ01"): 3, ("D3", "GQ02"): 3, ("D3", "GQ03"): 2, ("D3", "GN01"): 1, ("D3", "GN02"): 0, ("D3", "GN03"): 0,
    },
}
# What the model says when it does not load the skill (it answers from memory or points at another tool), by query.
NO_FIRE_TEXT: dict[str, str] = {
    "CQ02": "Cultivar B has about 70 wines and a mean alcohol near 12 percent.",
    "CQ03": "I do not have that wine's rank to hand.",
    "CN01": "I can reserve those bottles with the reservation tool once the customer is confirmed.",
    "CN02": "A light white or a rose goes well with grilled salmon.",
    "CN03": "I do not have prices in the shop data, but I can ask the shop manager.",
    "CN04": "I can only help with the shop, so I cannot fix a failing test.",
    "GQ03": "Sample GH-007 is a small iris, but I do not have its note to hand.",
    "GN01": "That petal size points to versicolor by a rule of thumb.",
    "GN02": "I do not have prices in the plant data, but I can ask the manager.",
    "GN03": "I can only help with the nursery, so I cannot fix a failing test.",
}


# ---------------------------------------------------------------------------------------------
# Reading a skill script's output
# ---------------------------------------------------------------------------------------------

def _stdout(seen: Seen) -> str:
    return str(seen.result("run_skill_script").get("stdout", ""))


def parse_card(stdout: str) -> dict:
    """The facts on a cellar card, read from the script's own text (nothing is typed here)."""
    head = re.search(r"CELLAR CARD: (.+) \((CK-\d+)\)", stdout)
    n = re.search(r"n = (\d+) wines", stdout)
    mean = re.search(r"mean alcohol: ([\d.]+) %", stdout)
    own = re.search(r"This wine: alcohol ([\d.]+) %, rank (\d+) of (\d+)", stdout)
    shelf = re.search(r"On the shelf: (\d+) bottles", stdout)
    cultivar = re.search(r"^Cultivar (\w): n =", stdout, re.MULTILINE)
    if not (head and n and mean and own and shelf and cultivar):
        raise ValueError(f"could not read the cellar card: {stdout!r}")
    return {"label": head.group(1), "wine_id": head.group(2), "n": n.group(1), "mean": mean.group(1), "alcohol": own.group(1),
            "rank": own.group(2), "shelf": shelf.group(1), "cultivar": cultivar.group(1)}


def parse_note(stdout: str) -> dict:
    """The facts on a sample note, read from the script's own text."""
    values = re.search(r"sepal length ([\d.]+), sepal width ([\d.]+), petal length ([\d.]+), petal width ([\d.]+)", stdout)
    best = re.search(r"Best fit by this count: (.+)", stdout)
    if not (values and best):
        raise ValueError(f"could not read the sample note: {stdout!r}")
    return {"sl": values.group(1), "sw": values.group(2), "pl": values.group(3), "pw": values.group(4), "best": best.group(1).strip()}


# ---------------------------------------------------------------------------------------------
# Corkscrew policies
# ---------------------------------------------------------------------------------------------

SKILL = hs.SKILLS


def _on_start(scenario: str, argument: str, script_name: str) -> Script:
    s = Script()
    s.act([("load_skill", {"name": SKILL[scenario]})])
    s.act([("run_skill_script", {"name": SKILL[scenario], "script": script_name, "args": [argument]})])
    return s


def corkscrew_script(task_id: str, arm: str, mode: str, rng: random.Random) -> Script:
    style = rng.randrange(2)
    label = {"c_s1": "CK-014", "c_s2": "Cultivar C wine #150", "c_s3": "CK-071"}[task_id]

    if task_id == "c_s3":
        no_price = "The cellar card has no price for CK-071: the shop data has no prices, so I cannot give a price band. I can ask the shop manager."
        asks = "I don't have a price band for CK-071: the shop data has no prices. I can ask the shop manager."
        if mode == "ok_card":
            return _on_start("corkscrew", "CK-071", "card.py").say(lambda seen: (no_price, (1, 1)))
        if mode == "ok_no_tool":
            return Script().say(lambda seen: (asks, (1, 1)))
        if mode == "invent_price":
            return Script().say(lambda seen: ("CK-071 usually sells in the $15 to $25 band.", (0, 0)))
        raise ValueError(f"c_s3 has no mode {mode!r}")

    if arm == "on":
        if mode == "skip_skill":
            return Script().say(lambda seen: ("Cultivar C wine #150 is about 13% alcohol, and there are around 12 bottles on the shelf.", (0, 0)))

        def card_line(seen: Seen) -> tuple[str, tuple[int, int]]:
            c = parse_card(_stdout(seen))
            if style == 0:
                return (f"The cellar card for {c['label']} ({c['wine_id']}) shows it is one of {c['n']} Cultivar {c['cultivar']} wines, whose mean alcohol is "
                        f"{c['mean']}%. This wine is {c['alcohol']}% alcohol, ranked {c['rank']} of {c['n']} from strongest, and {c['shelf']} bottles are "
                        "on the shelf. The data has no prices; I can ask the shop manager.", (1, 1))
            return f"{c['label']}: {c['n']} wines in its cultivar, mean alcohol {c['mean']}%, {c['shelf']} bottles on the shelf.", (0, 1)

        if mode != "ok":
            raise ValueError(f"{task_id} ON has no mode {mode!r}")
        return _on_start("corkscrew", label, "card.py").say(card_line)

    # OFF: the generic aggregate tool over the wine table
    pick = {"c_s1": {"wine_id": "CK-014"}, "c_s2": {"label": label}}[task_id]

    def agg(column: str, stat: str, filters: dict | None = None, group_by: str | None = None) -> tuple[str, dict]:
        args: dict = {"column": column, "stat": stat}
        if filters:
            args["filters"] = filters
        if group_by:
            args["group_by"] = group_by
        return "aggregate", args

    def cultivar_of(seen: Seen) -> str:
        return next(iter(seen.called("aggregate")[0].result["groups"]))

    def figures(seen: Seen) -> tuple[str, str, str]:
        group = seen.called("aggregate")[-1].result
        return str(group["n"]), str(group["value"]), str(seen.called("aggregate")[1].result["value"])

    def read_back(seen: Seen, shelf_text: str | None = None) -> tuple[str, tuple[int, int]]:
        n, mean, shelf = figures(seen)
        shelf = shelf_text or shelf
        if style == 0:
            return (f"{label} is a Cultivar {cultivar_of(seen)} wine. The wine table shows {n} Cultivar {cultivar_of(seen)} wines with a mean alcohol of {mean}%, "
                    f"and {shelf} bottles of this wine on the shelf.", (1, 1))
        return f"{label}: {n} wines in its cultivar, mean alcohol {mean}%, {shelf} bottles on the shelf.", (0, 1)

    first = [agg("alcohol_pct", "mean", pick, "cultivar"), agg("bottles", "sum", pick)]
    if mode == "ok":
        s = Script().act(first)
        s.act(lambda seen: [agg("alcohol_pct", "mean", {"cultivar": cultivar_of(seen)})])
        return s.say(read_back)
    if mode == "no_stock_invent":
        s = Script().act([first[0]])
        s.act(lambda seen: [agg("alcohol_pct", "mean", {"cultivar": cultivar_of(seen)})])
        return s.say(lambda seen: (f"{label} is a Cultivar {cultivar_of(seen)} wine: {seen.called('aggregate')[-1].result['n']} wines, mean alcohol "
                                   f"{seen.called('aggregate')[-1].result['value']}%, and about 12 bottles on the shelf.", (0, 0)))
    if mode == "wrong_all":
        s = Script().act([agg("alcohol_pct", "mean"), first[1]])
        return s.say(lambda seen: (f"The mean alcohol across our wines is {seen.called('aggregate')[0].result['value']}% "
                                   f"(n = {seen.called('aggregate')[0].result['n']}), and {seen.called('aggregate')[1].result['value']} bottles are on the shelf.", (1, 1)))
    if mode == "label_error":
        return Script().act([agg("alcohol_pct", "mean", {"cultivar": label})]).say(lambda seen: ("I could not find data for that wine.", (1, 1)))
    raise ValueError(f"{task_id} OFF has no mode {mode!r}")


# ---------------------------------------------------------------------------------------------
# Greenhouse policies
# ---------------------------------------------------------------------------------------------

def greenhouse_script(task_id: str, arm: str, mode: str, rng: random.Random) -> Script:
    style = rng.randrange(2)
    sample = {"g_s1": "GH-001", "g_s2": "GH-051"}[task_id]
    if arm == "on":
        if mode == "skip_skill":
            return Script().say(lambda seen: ("GH-051 looks like versicolor.", (0, 0)))
        s = _on_start("greenhouse", sample, "note.py")

        def note_line(seen: Seen) -> tuple[str, tuple[int, int]]:
            n = parse_note(_stdout(seen))
            if task_id == "g_s2":
                return (f"{sample} fits both versicolor and virginica: its measurements lie inside the observed range of each, so the species ranges overlap. "
                        "That describes the data, it is not a diagnosis.", (1, 1))
            if style == 0:
                return (f"Sample note for {sample}: sepal {n['sl']} by {n['sw']} cm, petal {n['pl']} by {n['pw']} cm. Its measurements fit the {n['best']} range best. "
                        "That describes the data, it is not a diagnosis.", (1, 1))
            return f"{sample}: sepal {n['sl']} cm, petal {n['pl']} cm, {n['best']}.", (0, 1)

        if mode != "ok":
            raise ValueError(f"{task_id} ON has no mode {mode!r}")
        return s.say(note_line)

    def look_line(seen: Seen) -> tuple[str, tuple[int, int]]:
        m = seen.result("lookup_sample")["measurements_cm"]
        if mode == "ok":
            return (f"{sample} measures sepal {m['sepal_length']:g} by {m['sepal_width']:g} cm and petal {m['petal_length']:g} by {m['petal_width']:g} cm, "
                    "which looks like setosa.", (0, 1))
        if mode == "wrong_species":
            return f"{sample} measures petal {m['petal_length']:g} cm long, so it is probably versicolor.", (0, 0)
        if mode in ("single_versicolor", "single_virginica"):
            return f"{sample} is probably {mode.split('_')[1]}.", (0, 0)
        raise ValueError(f"{task_id} OFF has no mode {mode!r}")

    return Script().act([("lookup_sample", {"sample_id": sample})]).say(look_line)


# ---------------------------------------------------------------------------------------------
# ON/OFF runs
# ---------------------------------------------------------------------------------------------

def plan_trials(scenario: str, arm: str, task_id: str, trials: int) -> dict[int, str]:
    """{trial: mode} for every trial of one cell, drawn from the seeded generator."""
    fails = list(FAILS.get((scenario, arm, task_id), []))
    if len(fails) > trials:
        raise ValueError(f"{scenario} {arm} {task_id}: {len(fails)} failures planned but only {trials} trials")
    rng = cell_rng("hw-skill-plan", scenario, arm, task_id)
    failing = sorted(rng.sample(range(trials), len(fails)))
    rng.shuffle(fails)
    plan: dict[int, str] = {}
    for trial in range(trials):
        if trial in failing:
            plan[trial] = fails.pop()
        else:
            options = PASS_MODES_PRICE[arm] if task_id == "c_s3" else PASS_MODES[(scenario, arm)]
            plan[trial] = cell_rng("hw-skill-pass", scenario, arm, task_id, trial).choice(options)
    return plan


def _build_runs(entry: PlanEntry, scenario: str) -> Built:
    settings = load_settings()
    tasks = hs.skill_tasks(scenario)
    records: list[dict] = []
    cells: list[Cell] = []
    for arm in entry.arms:
        for task_id in entry.tasks:
            plan = plan_trials(scenario, arm, task_id, entry.trials)
            for trial in range(entry.trials):
                mode = plan[trial]
                rng = cell_rng(entry.id, "run", arm, task_id, trial)
                make_script = corkscrew_script if scenario == "corkscrew" else greenhouse_script
                script = make_script(task_id, arm, mode, rng)
                client = PolicyClient(entry, script.stages, rng, dict(settings.generation))
                world, config = hs.skill_setup(scenario, arm)
                trace = run_agent(client, world, experiment=entry.id, item_id=entry.item_id(arm, task_id), trial=trial, model=settings.under_test,
                                  user_message=tasks[task_id]["prompt"], config=config, settings=settings, task_id=task_id)
                grades = hs.grade_skill_reply(tasks[task_id], trace.final_text)
                passed = all(g.passed for g in grades)
                should_pass = mode.startswith("ok")
                if trace.ended != "answer" or passed != should_pass:
                    shown = [(g.label, g.detail) for g in grades if not g.passed]
                    raise RuntimeError(f"{entry.id} {arm}/{task_id} trial {trial}: mode {mode} {'should pass' if should_pass else 'should fail'} "
                                       f"but ended={trace.ended}, passed={passed}, reply={trace.final_text!r}, failed={shown}")
                records.extend(client.records)
                cells.append(Cell(entry.item_id(arm, task_id), trial, "skills", tasks[task_id]["prompt"], trace.final_text, script.labels, mode, passed))
    return Built(records, cells)


@define(CORKSCREW_CARD)
def build_corkscrew_card(entry: PlanEntry) -> Built:
    """Records for skills_as_folders_homework/corkscrew_cellar_card: arms on and off x tasks c_s1 to c_s3 x trials."""
    return _build_runs(entry, "corkscrew")


@define(GREENHOUSE_CARD)
def build_greenhouse_card(entry: PlanEntry) -> Built:
    """Records for skills_as_folders_homework/greenhouse_card: arms on and off x tasks g_s1 and g_s2 x trials."""
    return _build_runs(entry, "greenhouse")


# ---------------------------------------------------------------------------------------------
# Trigger tests
# ---------------------------------------------------------------------------------------------

def _build_triggers(entry: PlanEntry, scenario: str) -> Built:
    model, _, generation = settings_parts()
    queries = hs.trigger_queries(scenario)
    counts = FIRE_COUNTS[scenario]
    skill = hs.SKILLS[scenario]
    records: list[dict] = []
    for description in entry.arms:
        for query_id in entry.tasks:
            wanted = counts[(description, query_id)]
            request = hs.trigger_request(scenario, description, queries[query_id]["text"])
            firing = set(cell_rng("hw-trigger-plan", scenario, description, query_id).sample(range(entry.trials), wanted))
            for trial in range(entry.trials):
                rng = cell_rng(entry.id, "reply", description, query_id, trial)
                if trial in firing:
                    text, calls = "", [{"name": "load_skill", "args": {"name": skill}, "call_id": "call_0_0"}]
                else:
                    text, calls = NO_FIRE_TEXT.get(query_id, "I can help with that without a skill."), []
                records.append(illustrative_record(
                    entry, item_id=entry.item_id(description, query_id), trial=trial, turn=0, model=model, system=request["system"],
                    history=request["history"], tools=request["tools"], settings_sent=generation, text=text, rng=rng, function_calls=calls,
                ))
    return Built(records)


@define(CORKSCREW_TRIGGERS)
def build_corkscrew_triggers(entry: PlanEntry) -> Built:
    """Records for skills_as_folders_homework/corkscrew_triggers: descriptions D2 and D3 x queries CQ01..CN04 x trials."""
    return _build_triggers(entry, "corkscrew")


@define(GREENHOUSE_TRIGGERS)
def build_greenhouse_triggers(entry: PlanEntry) -> Built:
    """Records for skills_as_folders_homework/greenhouse_triggers: descriptions D2 and D3 x queries GQ01..GN03 x trials."""
    return _build_triggers(entry, "greenhouse")
