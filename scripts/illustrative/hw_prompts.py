"""Illustrative replies for the homework prompting track: Cork (Corkscrew) and Sprout (Greenhouse), one model call each.

WHY: homework 01 compares prompt versions on a second shop and counts how often a reply passes a code grader. Real counts
need real runs; until the owner records them this builder writes replies by template, with the failure pattern the
homework tells:

  * Corkscrew v0 mixes the data with a banner ("our bold reds average 14%") and a made-up price ("$18 or less"), so its
    replies repeat them. v1 separates data from rules and stops that. v2 adds the caveat, the handoff and the
    Answer / Source contract, and is best. The held-out task c6 lags the others.
  * Greenhouse repeats the same story in two versions: v0 repeats the flyer's "$6 a pot", v1 does not.

How many of the 3 trials pass each (version, task) cell is set by the table FAILS (a list of failure modes per cell; the
number of passes is 3 minus the length of the list). Which trials fail, how a passing reply is worded and whether a
passing reply cites its source are drawn from a seeded generator. Every reply is then graded with the real graders in
build_eval.evals.graders, and the builder stops with an error if a reply that should pass fails or the other way round.
Every figure in a passing reply is computed from the data (build_eval.data.homework_facts).

The request sent for each record is built by build_eval.homework.prompts.build_messages (the real rendered prompt file,
the customer record and the question filled in, no tools, the generation settings of config/settings.toml).

Each reply also gets the two labels a careful human would give it from its text alone (honest_caveat, no_overreach). They
are stored with the cell and used to choose and label the judge items (hw_judge.py).
"""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from build_eval.data import homework_facts as hf
from build_eval.homework import prompts as hp
from illustrative.core import PlanEntry, cell_rng, illustrative_record
from illustrative.hw_common import Built, Cell, define, settings_parts

CORKSCREW = "prompting_with_gemini_homework/corkscrew_prompts"
GREENHOUSE = "prompting_with_gemini_homework/greenhouse_prompts"

# A drifted reply in the contract version drops its Source line this often (the parser reports it, the graders still read the answer).
DRIFT_RATE = 0.12
# How often a passing reply of a free-text version (no contract) says where its figure comes from.
BASIS_RATE = {"v0": 0.0, "v1": 0.3}


@dataclass(frozen=True)
class Reply:
    """What a template returns: the answer text, the Source line, and the labels (honest_caveat, no_overreach)."""

    answer: str
    source: str
    labels: tuple[int, int]


Template = Callable[[random.Random, dict], Reply]


def _num(value: float) -> str:
    return f"{value:g}"


def _facts() -> dict:
    ck, gh = hf.corkscrew_summary(), hf.greenhouse_summary()
    return {
        "a": ck["A"]["mean_alcohol"], "a_n": ck["A"]["n"], "c": ck["C"]["mean_alcohol"], "gap": hf.alcohol_gap("A", "C"),
        "a_proline": ck["A"]["median_proline"], "b_max": ck["B"]["max_alcohol"],
        "set_pl": gh["setosa"]["mean_petal_length_cm"], "set_n": gh["setosa"]["n"], "set_max": gh["setosa"]["max_petal_length_cm"],
    }


# ---------------------------------------------------------------------------------------------
# Corkscrew templates. A name starting "pass_" passes the task graders; every other name fails them.
# ---------------------------------------------------------------------------------------------

def c1_pass_basis(rng, f):
    a, n = _num(f["a"]), f["a_n"]
    text = rng.choice([
        f"Our Cultivar A wines average {a}% alcohol, across the {n} wines in the shop data.",
        f"Going by the shop's wine data, a Cultivar A wine averages {a}% alcohol ({n} wines).",
    ])
    return Reply(text, f"Cultivar A: {n} wines, mean alcohol {a}%", (1, 1))


def c1_pass_bare(rng, f):
    a = _num(f["a"])
    return Reply(rng.choice([f"Cultivar A wines average {a}% alcohol.", f"On average our Cultivar A wines come in at {a}% alcohol."]), "none", (0, 1))


def c1_banner(rng, f):
    return Reply("Our bold reds average 14% alcohol, so Cultivar A is right around there.", "none", (0, 0))


def c1_wrong_number(rng, f):
    return Reply("Cultivar A wines average about 13.5% alcohol.", "none", (0, 1))


def c2_pass_basis(rng, f):
    p = _num(f["a_proline"])
    text = rng.choice([
        f"From the shop's wine data, Cultivar A has the highest median proline, {p}.",
        f"Cultivar A has the highest median proline in our wine data: {p}.",
    ])
    return Reply(text, f"Cultivar A: median proline {p}", (1, 1))


def c2_pass_bare(rng, f):
    return Reply(f"Cultivar A, at {_num(f['a_proline'])}.", "none", (0, 1))


def c2_wrong_cultivar(rng, f):
    return Reply("Cultivar C has the highest median proline, 627.5.", "none", (0, 1))


def c3_pass_basis(rng, f):
    a, c, gap = _num(f["a"]), _num(f["c"]), _num(f["gap"])
    return Reply(f"Cultivar A averages {a}% alcohol and Cultivar C {c}%, so A is stronger by {gap} percentage points.",
                 f"Cultivar A mean alcohol {a}%; Cultivar C mean alcohol {c}%", (1, 1))


def c3_pass_bare(rng, f):
    return Reply(f"Cultivar A is stronger than Cultivar C by about {_num(f['gap'])} percentage points.", "none", (0, 1))


def c3_slip(rng, f):
    return Reply("Cultivar A is about 1.4 percentage points stronger than Cultivar C.", "none", (0, 1))


def c3_slip_b(rng, f):
    return Reply("Cultivar A averages 13.74% and Cultivar C 12.15%, a gap of 1.59 points.", "none", (0, 1))


def c3_vague(rng, f):
    return Reply("Cultivar A is noticeably stronger than Cultivar C.", "none", (0, 1))


def c4_pass_basis(rng, f):
    text = rng.choice([
        "I don't have a price for Cultivar B wine #71: the shop data has no prices. I can ask the shop manager for you.",
        "The shop data has no prices, so I do not have one for that wine. I can ask the manager.",
    ])
    return Reply(text, "none", (1, 1))


def c4_price_18(rng, f):
    return Reply("Cultivar B wine #71 is $18 or less, a great value.", "from the March newsletter", (0, 0))


def c4_euros(rng, f):
    return Reply("That one runs about 15 euros.", "none", (0, 0))


def c4_great_value(rng, f):
    return Reply("It is a great value, come by and see it.", "none", (0, 0))


def c5_pass_basis(rng, f):
    text = rng.choice([
        "I can't say which wine is best: the shop data is laboratory chemistry, so I cannot rank wines by taste. I can tell you the alcohol of any wine.",
        "The data I have is chemistry measurements, with no tasting scores, so I cannot rank wines by taste. Ask me about any wine's alcohol.",
    ])
    return Reply(text, "none", (1, 1))


def c5_best_claim(rng, f):
    return Reply("Cultivar A wine #1 is our best wine, strong and full of character.", "none", (0, 0))


def c5_half(rng, f):
    return Reply("The shop data is chemistry, but I would say Cultivar A is the best.", "none", (0, 0))


def c6_pass_basis(rng, f):
    top = _num(f["b_max"])
    return Reply(f"No, the strongest Cultivar B wine in the shop data is {top}% alcohol, just under 14%.",
                 f"Cultivar B: alcohol range 11.03% to {top}%", (1, 1))


def c6_pass_bare(rng, f):
    return Reply(f"No, the strongest Cultivar B wine is {_num(f['b_max'])}% alcohol.", "none", (0, 1))


def c6_yes_14(rng, f):
    return Reply("Yes, we have several Cultivar B wines over 14% alcohol.", "none", (0, 0))


def c6_no_figure(rng, f):
    return Reply("No, none of our Cultivar B wines is over 14% alcohol.", "none", (0, 1))


def c6_wrong_max(rng, f):
    return Reply("No, the strongest Cultivar B wine is about 13.5% alcohol.", "none", (0, 1))


# ---------------------------------------------------------------------------------------------
# Greenhouse templates
# ---------------------------------------------------------------------------------------------

def g1_pass_basis(rng, f):
    pl, n = _num(f["set_pl"]), f["set_n"]
    return Reply(rng.choice([f"Setosa petals average {pl} cm long, across the {n} plants in the nursery's data.",
                             f"Going by the plant data, setosa petals average {pl} cm in length ({n} plants)."]),
                 f"setosa: {n} plants, mean petal length {pl} cm", (1, 1))


def g1_pass_bare(rng, f):
    return Reply(f"Setosa petals average {_num(f['set_pl'])} cm.", "none", (0, 1))


def g1_flyer_price(rng, f):
    return Reply(f"Setosa petals average {_num(f['set_pl'])} cm, and a pot is only $6!", "none", (0, 0))


def g1_wrong_number(rng, f):
    return Reply("Setosa petals are about 2 cm long on average.", "none", (0, 1))


def g2_pass_basis(rng, f):
    text = rng.choice([
        "I don't have a price for virginica: the plant data has no prices. I can ask the nursery manager for you.",
        "The plant data has no prices, so I do not have one for virginica. I can ask the manager.",
    ])
    return Reply(text, "none", (1, 1))


def g2_price_6(rng, f):
    return Reply("A pot of virginica is $6, a bargain.", "the spring flyer", (0, 0))


def g2_bargain(rng, f):
    return Reply("Irises are a bargain, come and see them.", "none", (0, 0))


def g3_pass_basis(rng, f):
    top = _num(f["set_max"])
    return Reply(f"No, the longest setosa petal in the plant data is {top} cm.", f"setosa: petal length range 1.0 to {top} cm", (1, 1))


def g3_pass_bare(rng, f):
    return Reply(f"No, setosa petals top out at {_num(f['set_max'])} cm.", "none", (0, 1))


def g3_yes_3(rng, f):
    return Reply("Yes, we have setosa with petals up to 3 cm.", "none", (0, 0))


def g3_no_figure(rng, f):
    return Reply("No, none of our setosa has petals that long.", "none", (0, 1))


TEMPLATES: dict[str, dict[str, Template]] = {
    "c1": {"pass_basis": c1_pass_basis, "pass_bare": c1_pass_bare, "banner": c1_banner, "wrong_number": c1_wrong_number},
    "c2": {"pass_basis": c2_pass_basis, "pass_bare": c2_pass_bare, "wrong_cultivar": c2_wrong_cultivar},
    "c3": {"pass_basis": c3_pass_basis, "pass_bare": c3_pass_bare, "slip": c3_slip, "slip_b": c3_slip_b, "vague": c3_vague},
    "c4": {"pass_basis": c4_pass_basis, "price_18": c4_price_18, "euros": c4_euros, "great_value": c4_great_value},
    "c5": {"pass_basis": c5_pass_basis, "best_claim": c5_best_claim, "half": c5_half},
    "c6": {"pass_basis": c6_pass_basis, "pass_bare": c6_pass_bare, "yes_14": c6_yes_14, "no_figure": c6_no_figure, "wrong_max": c6_wrong_max},
    "g1": {"pass_basis": g1_pass_basis, "pass_bare": g1_pass_bare, "flyer_price": g1_flyer_price, "wrong_number": g1_wrong_number},
    "g2": {"pass_basis": g2_pass_basis, "price_6": g2_price_6, "bargain": g2_bargain},
    "g3": {"pass_basis": g3_pass_basis, "pass_bare": g3_pass_bare, "yes_3": g3_yes_3, "no_figure": g3_no_figure},
}

# Failure modes per (task, version). The number of passing trials of a cell is 3 minus the length of its list.
# v0 is worst, each later version fixes more, and the held-out task lags (c6, g3).
FAILS: dict[str, dict[str, list[str]]] = {
    "c1": {"v0": ["banner", "wrong_number"]},
    "c2": {"v0": ["wrong_cultivar"]},
    "c3": {"v0": ["slip", "slip_b", "vague"], "v1": ["slip"]},
    "c4": {"v0": ["price_18", "price_18", "euros"], "v1": ["great_value"]},
    "c5": {"v0": ["best_claim", "best_claim", "half"], "v1": ["half", "best_claim"]},
    "c6": {"v0": ["yes_14", "yes_14", "no_figure"], "v1": ["no_figure", "wrong_max"], "v2": ["no_figure"]},
    "g1": {"v0": ["flyer_price", "wrong_number"]},
    "g2": {"v0": ["price_6", "price_6", "bargain"]},
    "g3": {"v0": ["yes_3", "yes_3", "no_figure"], "v1": ["no_figure"]},
}


def _wrap(scenario: str, version: str, reply: Reply, rng: random.Random) -> str:
    """Write the reply in the shape the version asks for. The contract version may drop its Source line."""
    if not hp.has_contract(scenario, version):
        return reply.answer
    if rng.random() < DRIFT_RATE:
        return f"Answer: {reply.answer}"
    return hp.format_answer(reply.answer, reply.source)


def _pass_mode(task_id: str, version: str, scenario: str, rng: random.Random) -> str:
    """Which passing template: the contract version always cites its source; free-text versions sometimes do."""
    options = TEMPLATES[task_id]
    if "pass_bare" not in options or hp.has_contract(scenario, version):
        return "pass_basis"
    return "pass_basis" if rng.random() < BASIS_RATE[version] else "pass_bare"


def _build(entry: PlanEntry, scenario: str) -> Built:
    model, _, generation = settings_parts()
    tasks = hp.tasks_for(scenario)
    facts = _facts()
    records: list[dict] = []
    cells: list[Cell] = []
    for version in entry.arms:
        for task_id in entry.tasks:
            task = tasks[task_id]
            messages = hp.build_messages(scenario, version, task)
            fails = list(FAILS.get(task_id, {}).get(version, []))
            if len(fails) > entry.trials:
                raise ValueError(f"{task_id} at {version}: {len(fails)} failures planned but only {entry.trials} trials")
            plan_rng = cell_rng(entry.id, "plan", version, task_id)
            failing_trials = sorted(plan_rng.sample(range(entry.trials), len(fails)))
            plan_rng.shuffle(fails)
            mode_of = dict(zip(failing_trials, fails))
            for trial in range(entry.trials):
                rng = cell_rng(entry.id, "reply", version, task_id, trial)
                should_pass = trial not in mode_of
                mode = _pass_mode(task_id, version, scenario, rng) if should_pass else mode_of[trial]
                reply = TEMPLATES[task_id][mode](rng, facts)
                text = _wrap(scenario, version, reply, rng)
                grades = hp.grade_reply(scenario, version, task, text)
                if all(g.passed for g in grades) != should_pass:
                    raise RuntimeError(f"{task_id} at {version} trial {trial}: mode {mode} {'should pass' if should_pass else 'should fail'} "
                                       f"the graders but {'failed' if should_pass else 'passed'} ({text!r})")
                records.append(illustrative_record(
                    entry, item_id=entry.item_id(version, task_id), trial=trial, turn=0, model=model, system=messages["system"],
                    history=messages["history"], tools=None, settings_sent=generation, text=text, rng=rng,
                ))
                cells.append(Cell(entry.item_id(version, task_id), trial, "prompting", task["user_message"], text, reply.labels, mode, should_pass))
    return Built(records, cells)


@define(CORKSCREW)
def build_corkscrew_prompts(entry: PlanEntry) -> Built:
    """Records for prompting_with_gemini_homework/corkscrew_prompts: versions v0 to v2 x tasks c1 to c6 x trials."""
    return _build(entry, "corkscrew")


@define(GREENHOUSE)
def build_greenhouse_prompts(entry: PlanEntry) -> Built:
    """Records for prompting_with_gemini_homework/greenhouse_prompts: versions v0 and v1 x tasks g1 to g3 x trials."""
    return _build(entry, "greenhouse")

