"""Solutions and expected-output images for four homeworks: prompting (hw01), code graders (hw02), agents (hw03), human labels (hw04).

WHY: every "Expected output" picture in these notebooks is made by running a SOLUTION of that question, so it is always what
a correct answer prints. The solutions live here and never in a notebook. The notebooks never import this file.

How it is organised:
  - one `solve_hwNN_qXY` function per question (or per group of questions that share a solution), returning what the learner
    is asked to store in a named variable;
  - one renderer per image, registered with `@image("hw01_q1a")`. The stem becomes assets/<stem>_expected.png;
  - everything is deterministic: fixed seeds, fixed figure sizes (set in common.py), no clock.

The numbers in the recording-based images come from the ILLUSTRATIVE recordings (a note in the picture says so). When the owner
records real runs, run `uv run python scripts/make_expected_outputs.py` again and the pictures follow.

Each solve function is written the way a learner would write it, with the course helpers the question's hint points at.
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from build_eval.agents import corkscrew_declarations, greenhouse_declarations
from build_eval.agents.corkscrew_tools import STOCK, CorkscrewWorld
from build_eval.agents.greenhouse_tools import GreenhouseWorld
from build_eval.agents.loop import run_agent_minimal
from build_eval.config import REPO_ROOT, load_settings, manifest_status
from build_eval.data.homework_facts import STRONG_THRESHOLD
from build_eval.data.wine import load_corkscrew, load_greenhouse
from build_eval.evals import graders
from build_eval.evals.labels import align_labels, load_labels
from build_eval.evals.report import rate_table
from build_eval.evals.stats import (
    bonferroni, cohen_kappa, confusion_2x2, empirical_pass_all_k, empirical_pass_at_k, fisher_exact_2x2, pass_at_k,
    pass_hat_k, percent_agreement, simulate_binomial, wald, wilson,
)
from build_eval.homework import agents as ha
from build_eval.homework import judge as hj
from build_eval.homework import prompts as hp
from build_eval.llm import RecordingMismatch, ScriptedClient, get_client
from build_eval.llm.replay import load_records, recording_file
from expected.common import (
    ILLUSTRATIVE_NOTE, bar_figure, histogram_figure, kv_figure, table_figure, text_figure,
)

RENDERERS: dict = {}
ROOT = REPO_ROOT
SETTINGS = load_settings()


def image(stem: str):
    """Register a renderer under an image stem (assets/<stem>_expected.png)."""
    def wrap(func):
        if stem in RENDERERS:
            raise ValueError(f"duplicate image stem {stem}")
        RENDERERS[stem] = func
        return func
    return wrap


def recording_note() -> str | None:
    """The note printed in a picture built from recordings (None when the recordings are real)."""
    return ILLUSTRATIVE_NOTE if manifest_status() == "illustrative" else None


@lru_cache(maxsize=None)
def records(experiment: str) -> tuple:
    """The records of one experiment, read once."""
    return tuple(load_records(recording_file(experiment)))


def series_frame(series: pd.Series, name: str) -> pd.DataFrame:
    """A named Series as a one-column frame (so the table keeps its index)."""
    return series.rename(name).to_frame()


# =============================================================================================================
# HOMEWORK 01  PROMPTING WITH GEMINI (Corkscrew, then Greenhouse)
# =============================================================================================================
CK, GH = "corkscrew", "greenhouse"
CK_EXPERIMENT = "prompting_with_gemini_homework/corkscrew_prompts"
GH_EXPERIMENT = "prompting_with_gemini_homework/greenhouse_prompts"
PARSE_SAMPLES = {
    "as asked": "Answer: Cultivar A averages 13.74% alcohol.\nSource: Cultivar A: 59 wines, mean alcohol 13.74%",
    "no source line": "Answer: Cultivar A averages 13.74% alcohol.",
    "no labels": "Cultivar A averages 13.74% alcohol.",
    "empty": "",
}


def parse_answer(text: str) -> dict:
    """A learner's parser: {"answer", "source", "ok"} from an "Answer:" and a "Source:" line."""
    raw = (text or "").strip()
    found = re.search(r"^Answer:\s*(.*?)(?=^Source:|\Z)", raw, flags=re.IGNORECASE | re.DOTALL | re.MULTILINE)
    source = re.search(r"^Source:\s*(.*)$", raw, flags=re.IGNORECASE | re.MULTILINE)
    if not raw:
        return {"answer": "", "source": None, "ok": False}
    if found is None:
        return {"answer": raw, "source": None, "ok": False}
    return {"answer": found.group(1).strip(), "source": source.group(1).strip() if source else None, "ok": source is not None}


def solve_hw01_q1a() -> pd.Series:
    wines = load_corkscrew()
    return wines.groupby("cultivar")["alcohol_pct"].mean().round(2)


def solve_hw01_q1b() -> int:
    wines = load_corkscrew()
    return int((wines["alcohol_pct"] > STRONG_THRESHOLD).sum())


def prompt_text(scenario: str, version: str, task_id: str) -> str:
    return hp.build_messages(scenario, version, hp.tasks_for(scenario)[task_id])["history"][0]["text"]


def solve_hw01_q2a() -> tuple[dict, str]:
    request = hp.build_messages(CK, "v2", hp.tasks_for(CK)["c1"])
    return request, request["history"][0]["text"]


def tags_in(text: str) -> list[str]:
    return sorted(set(re.findall(r"^<(\w+)>\s*$", text, flags=re.MULTILINE)))


def solve_hw01_q2b(scenario: str = CK) -> dict[str, list[str]]:
    first_task = next(iter(hp.tasks_for(scenario)))
    return {v: tags_in(prompt_text(scenario, v, first_task)) for v in hp.VERSIONS[scenario]}


def solve_hw01_q3a() -> str:
    request = hp.build_messages(CK, "v2", hp.tasks_for(CK)["c3"])
    client = get_client(SETTINGS)
    turn = client.generate(experiment=CK_EXPERIMENT, item_id="v2/c3", trial=0, turn=0, model=SETTINGS.under_test,
                           system=request["system"], history=request["history"], tools=None, settings=SETTINGS.generation)
    return turn.text


def solve_hw01_q3b() -> str:
    request = hp.build_messages(CK, "v2", hp.tasks_for(CK)["c3"])
    client = get_client(SETTINGS)
    edited = [{**request["history"][0], "text": request["history"][0]["text"] + "\nAlso, please be extra friendly."}]
    try:
        client.generate(experiment=CK_EXPERIMENT, item_id="v2/c3", trial=0, turn=0, model=SETTINGS.under_test,
                        system=request["system"], history=edited, tools=None, settings=SETTINGS.generation)
    except RecordingMismatch as err:
        return str(err)
    raise AssertionError("the edited request should not match the recording")


def solve_hw01_q3c() -> pd.DataFrame:
    rows = [{"what the model sent": name, **parse_answer(text)} for name, text in PARSE_SAMPLES.items()]
    return pd.DataFrame(rows, columns=["what the model sent", "answer", "source", "ok"])


def solve_hw01_q3d(experiment: str = CK_EXPERIMENT, prefix: str = "v2/") -> tuple[int, int]:
    texts = [r["response"]["text"] for r in records(experiment) if r["item_id"].startswith(prefix)]
    return len(texts), sum(parse_answer(t)["ok"] for t in texts)


def solve_hw01_q4a() -> float:
    wines = load_corkscrew()
    means = wines.groupby("cultivar")["alcohol_pct"].mean()
    return round(float(means["A"] - means["C"]), 2)


def solve_hw01_q4b() -> pd.Series:
    tasks = hp.tasks_for(CK)
    counts: dict[str, int] = {v: 0 for v in hp.VERSIONS[CK]}
    for r in records(CK_EXPERIMENT):
        version, task_id = r["item_id"].split("/")
        if task_id == "c3":
            grades = hp.grade_reply(CK, version, tasks["c3"], r["response"]["text"])
            counts[version] += all(g.passed for g in grades)
    return pd.Series(counts, name="c3_passes")


def solve_hw01_q4c() -> str:
    gap = solve_hw01_q4a()
    return f"Computed in code: Cultivar A has a mean alcohol {gap} percentage points higher than Cultivar C."


def solve_hw01_grades(scenario: str = CK) -> pd.DataFrame:
    experiment = CK_EXPERIMENT if scenario == CK else GH_EXPERIMENT
    tasks = hp.tasks_for(scenario)
    rows = []
    for r in records(experiment):
        version, task_id = r["item_id"].split("/")
        grades = hp.grade_reply(scenario, version, tasks[task_id], r["response"]["text"])
        rows.append({"version": version, "task": task_id, "trial": r["trial"], "passed": all(g.passed for g in grades)})
    return pd.DataFrame(rows)


def solve_hw01_pass_table(grades: pd.DataFrame) -> pd.DataFrame:
    table = grades.groupby(["task", "version"])["passed"].sum().unstack("version").astype(int)
    return table


def solve_hw01_failure_labels(scenario: str = CK, version: str = "v0") -> pd.Series:
    experiment = CK_EXPERIMENT if scenario == CK else GH_EXPERIMENT
    tasks = hp.tasks_for(scenario)
    counts: Counter = Counter()
    for r in records(experiment):
        arm, task_id = r["item_id"].split("/")
        if arm == version:
            counts.update(g.label for g in hp.grade_reply(scenario, arm, tasks[task_id], r["response"]["text"]) if not g.passed)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return pd.Series([n for _, n in ordered], index=[k for k, _ in ordered], name="failed_checks")


def solve_hw01_q6a() -> pd.Series:
    plants = load_greenhouse()
    return plants.groupby("species")["petal_length_cm"].mean().round(2)


def solve_hw01_q6c() -> tuple[float, str]:
    means = load_greenhouse().groupby("species")["petal_length_cm"].mean()
    gap = round(float(means["virginica"] - means["versicolor"]), 2)
    return gap, f"Computed in code: virginica petals are {gap} cm longer than versicolor petals on average."


@image("hw01_q1a")
def _hw01_q1a() -> Figure:
    return table_figure(series_frame(solve_hw01_q1a(), "alcohol_pct"), title="mean_alcohol_by_cultivar", formats={"alcohol_pct": "{:.2f}"})


@image("hw01_q1b")
def _hw01_q1b() -> Figure:
    return kv_figure([("n_strong", solve_hw01_q1b())], title=f"wines with alcohol_pct above {STRONG_THRESHOLD}")


@image("hw01_q2a")
def _hw01_q2a() -> Figure:
    _, prompt = solve_hw01_q2a()
    last = "\n".join(prompt.splitlines()[-8:])
    return text_figure(last, title=f"prompt_c1_v2: {len(prompt):,} characters. Last lines:")


@image("hw01_q2b")
def _hw01_q2b() -> Figure:
    tags = solve_hw01_q2b()
    frame = pd.DataFrame({"version": list(tags), "tags": [", ".join(t) if t else "(none)" for t in tags.values()]})
    return table_figure(frame, title="tags_by_version", index=False)


@image("hw01_q3a")
def _hw01_q3a() -> Figure:
    return text_figure(solve_hw01_q3a(), title="replayed_text", note=recording_note())


@image("hw01_q3b")
def _hw01_q3b() -> Figure:
    return text_figure(solve_hw01_q3b(), title="mismatch_message")


@image("hw01_q3c")
def _hw01_q3c() -> Figure:
    return table_figure(solve_hw01_q3c(), title="parse_answer on four made-up replies", index=False)


@image("hw01_q3d")
def _hw01_q3d() -> Figure:
    n, ok = solve_hw01_q3d()
    return kv_figure([("n_v2_replies", n), ("n_contract_ok", ok)], note=recording_note())


@image("hw01_q4a")
def _hw01_q4a() -> Figure:
    return kv_figure([("alcohol_gap", solve_hw01_q4a())], title="Cultivar A minus Cultivar C, mean alcohol")


@image("hw01_q4b")
def _hw01_q4b() -> Figure:
    series = solve_hw01_q4b()
    return table_figure(series_frame(series, "c3_passes").rename_axis("version"), title="replies to task c3 that pass every grader", note=recording_note())


@image("hw01_q4c")
def _hw01_q4c() -> Figure:
    return text_figure(solve_hw01_q4c(), title="precomputed_line: one possible answer")


@image("hw01_q5a")
def _hw01_q5a() -> Figure:
    grades = solve_hw01_grades(CK)
    return table_figure(grades.head(6), title=f"grades: shape {grades.shape}, first 6 rows", index=False, note=recording_note())


@image("hw01_q5b")
def _hw01_q5b() -> Figure:
    return table_figure(solve_hw01_pass_table(solve_hw01_grades(CK)), title="pass_table: passing replies out of 3", note=recording_note())


@image("hw01_q5c")
def _hw01_q5c() -> Figure:
    return table_figure(solve_hw01_failure_labels(CK, "v0").rename_axis("failure label").to_frame(), title="failure_labels_v0", note=recording_note())


@image("hw01_q6a")
def _hw01_q6a() -> Figure:
    return table_figure(series_frame(solve_hw01_q6a(), "petal_length_cm"), title="mean_petal_length_by_species", formats={"petal_length_cm": "{:.2f}"})


@image("hw01_q6b")
def _hw01_q6b() -> Figure:
    n, ok = solve_hw01_q3d(GH_EXPERIMENT, "v1/")
    return kv_figure([("n_v1_replies_gh", n), ("n_contract_ok_gh", ok)], note=recording_note())


@image("hw01_q6c")
def _hw01_q6c() -> Figure:
    gap, line = solve_hw01_q6c()
    return kv_figure([("petal_gap", gap), ("precomputed_line_gh", line)], title="petal_gap, precomputed_line_gh (one possible answer)")


@image("hw01_q6d")
def _hw01_q6d() -> Figure:
    return table_figure(solve_hw01_pass_table(solve_hw01_grades(GH)), title="pass_table_gh: passing replies out of 3", note=recording_note())


@image("hw01_q6e")
def _hw01_q6e() -> Figure:
    return table_figure(solve_hw01_failure_labels(GH, "v0").rename_axis("failure label").to_frame(), title="failure_labels_gh_v0", note=recording_note())


# =============================================================================================================
# HOMEWORK 02  CODE GRADERS AND SMALL SAMPLES (the Corkscrew grades of homework 01, then Greenhouse)
# =============================================================================================================
Z95 = 1.959963984540054
SEED02, P_TRUE, N_TRIES, REPS = 20261207, 0.8, 3, 5000
TOLERANCES = (0.0, 0.02, 0.1, 0.5, 1.0)


def c3_target() -> tuple[float, float]:
    """(value, tol) of the first grader of task c3: the gap and how close a reply must be."""
    params = hp.tasks_for(CK)["c3"]["graders"][0]["params"]
    return params["value"], params["tol"]


def made_up_replies() -> dict[str, str]:
    gap, _ = c3_target()
    return {
        "right number, plain wording": f"Cultivar A is stronger by {gap} percentage points.",
        "right number, shows its work": f"Comparing the two cultivar means gives a gap of {gap} points.",
        "wrong number, right words": "Cultivar A is stronger by 1.4 percentage points, going by the means.",
        "right words only": "Cultivar A is noticeably stronger than Cultivar C.",
    }


def path_grader(text: str) -> bool:
    return text.startswith("Cultivar A is stronger by")


def outcome_grader(text: str) -> bool:
    gap, tol = c3_target()
    return any(abs(float(x) - gap) <= tol for x in re.findall(r"\d+(?:\.\d+)?", text))


def solve_hw02_q1a() -> dict[str, bool]:
    return {name: outcome_grader(text) for name, text in made_up_replies().items()}


def c3_answer_texts() -> list[str]:
    return [hp.reply_for_grading(CK, r["item_id"].split("/")[0], r["response"]["text"])
            for r in records(CK_EXPERIMENT) if r["item_id"].endswith("/c3")]


def solve_hw02_q1b() -> dict[float, int]:
    gap, _ = c3_target()
    texts = c3_answer_texts()
    return {tol: sum(graders.states_figure(t, value=gap, tol=tol).passed for t in texts) for tol in TOLERANCES}


def solve_hw02_q1c() -> tuple[list[int], bool]:
    with tempfile.TemporaryDirectory() as folder:
        first, second = Path(folder) / "first.csv", Path(folder) / "second.csv"
        codes = []
        for target in (first, second):
            done = subprocess.run([sys.executable, str(ROOT / "scripts" / "regrade.py"), "--only", "prompting_with_gemini_homework/corkscrew",
                                   "--out", str(target)], capture_output=True, text=True, encoding="utf-8", check=False)
            codes.append(done.returncode)
        return codes, first.read_bytes() == second.read_bytes()


def solve_hw02_q2a() -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(SEED02)
    sim_k = rng.binomial(N_TRIES, P_TRUE, size=REPS)
    return sim_k, float((sim_k == N_TRIES).mean())


def wilson_by_hand(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)  # at k = 0 or k = n float error can leave -1e-17 or 1.0000000000000002


def solve_hw02_q2b() -> pd.DataFrame:
    rows = [{"k": k, "low": wilson_by_hand(k, N_TRIES)[0], "high": wilson_by_hand(k, N_TRIES)[1]} for k in range(N_TRIES + 1)]
    return pd.DataFrame(rows).round(3)


def solve_hw02_q2c() -> dict[str, tuple[float, float]]:
    return {"wald": wald(N_TRIES, N_TRIES), "wilson": wilson(N_TRIES, N_TRIES)}


def runs_for(scenario: str) -> pd.DataFrame:
    return solve_hw01_grades(scenario)


def pooled_counts(runs: pd.DataFrame) -> list[tuple[str, int, int]]:
    return [(v, int(part["passed"].sum()), len(part)) for v, part in runs.groupby("version")]


def solve_hw02_interval_table(scenario: str) -> pd.DataFrame:
    table = rate_table(pooled_counts(runs_for(scenario)), label_name="version")
    return table[["version", "k", "n", "low", "high"]].round(2)


def solve_hw02_pass_k(scenario: str) -> tuple[str, float, pd.DataFrame]:
    runs = runs_for(scenario)
    best = runs.groupby("version")["passed"].mean().idxmax()
    mine = runs[runs["version"] == best]
    flags = {task: part.sort_values("trial")["passed"].tolist() for task, part in mine.groupby("task")}
    p_hat = float(mine["passed"].mean())
    rows = []
    for k in range(1, N_TRIES + 1):
        rows.append({"k": k, "pass^k measured": empirical_pass_all_k(flags, k), "pass^k = p^k": pass_hat_k(p_hat, k),
                     "pass@k measured": empirical_pass_at_k(flags, k), "pass@k = 1-(1-p)^k": pass_at_k(p_hat, k)})
    return best, p_hat, pd.DataFrame(rows).set_index("k").round(3)


def sections_of(text: str) -> dict[str, str]:
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"<(\w+)>(.*?)</\1>", text, flags=re.DOTALL)}


def solve_hw02_q4a() -> list[str]:
    before, after = sections_of(prompt_text(CK, "v1", "c1")), sections_of(prompt_text(CK, "v2", "c1"))
    return sorted(name for name in after if before.get(name) != after[name])


def passes(runs: pd.DataFrame, version: str, task_id: str) -> tuple[int, int]:
    cell = runs[(runs["version"] == version) & (runs["task"] == task_id)]
    return int(cell["passed"].sum()), len(cell)


def solve_hw02_q4b() -> dict[str, float]:
    runs = runs_for(CK)
    out = {}
    for task_id in ("c5", "c1"):
        k1, n1 = passes(runs, "v1", task_id)
        k2, n2 = passes(runs, "v2", task_id)
        out[task_id] = round(fisher_exact_2x2(k1, n1, k2, n2)[1], 4)
    return out


def solve_hw02_q4c() -> tuple[list[float], list[float]]:
    runs = runs_for(CK)
    p_values = []
    for task_id in sorted(runs["task"].unique()):
        k1, n1 = passes(runs, "v1", task_id)
        k2, n2 = passes(runs, "v2", task_id)
        p_values.append(fisher_exact_2x2(k1, n1, k2, n2)[1])
    return p_values, bonferroni(p_values)


def solve_hw02_q5d() -> dict[str, float]:
    runs = runs_for(GH)
    out = {}
    for task_id in sorted(runs["task"].unique()):
        k1, n1 = passes(runs, "v0", task_id)
        k2, n2 = passes(runs, "v1", task_id)
        out[task_id] = round(fisher_exact_2x2(k1, n1, k2, n2)[1], 4)
    return out


@image("hw02_q1a")
def _hw02_q1a() -> Figure:
    results = solve_hw02_q1a()
    rows = [{"reply": n, "path grader": path_grader(t), "outcome grader": results[n]} for n, t in made_up_replies().items()]
    return table_figure(pd.DataFrame(rows), title="outcome_results next to the path grader", index=False)


@image("hw02_q1b")
def _hw02_q1b() -> Figure:
    accepted = solve_hw02_q1b()
    total = len(c3_answer_texts())
    frame = pd.DataFrame({"tolerance": list(accepted), "replies accepted": list(accepted.values()), "of": total})
    return table_figure(frame, title="accepted_by_tolerance (task c3, every version)", index=False, formats={"tolerance": "{:.2f}"}, note=recording_note())


@image("hw02_q1c")
def _hw02_q1c() -> Figure:
    codes, same = solve_hw02_q1c()
    return kv_figure([("regrade_codes", codes), ("same_bytes", same)], title="regrade.py run twice")


@image("hw02_q2a")
def _hw02_q2a() -> Figure:
    sim_k, share = solve_hw02_q2a()
    counts = np.bincount(sim_k, minlength=N_TRIES + 1)
    return histogram_figure({k: int(c) for k, c in enumerate(counts)}, title=f"sim_k: share_perfect = {share:.3f}", xlabel=f"passes k out of {N_TRIES} tries")


@image("hw02_q2b")
def _hw02_q2b() -> Figure:
    return table_figure(solve_hw02_q2b(), title=f"wilson_by_hand(k, {N_TRIES}) for k = 0 to {N_TRIES}", index=False, formats={"low": "{:.3f}", "high": "{:.3f}"})


@image("hw02_q2c")
def _hw02_q2c() -> Figure:
    edges = solve_hw02_q2c()
    frame = pd.DataFrame({"interval": list(edges), "low": [e[0] for e in edges.values()], "high": [e[1] for e in edges.values()]})
    return table_figure(frame, title=f"edge_intervals: {N_TRIES} of {N_TRIES} passes", index=False, formats={"low": "{:.3f}", "high": "{:.3f}"})


@image("hw02_q2d")
def _hw02_q2d() -> Figure:
    return table_figure(solve_hw02_interval_table(CK), title="interval_table (Wilson 95%)", index=False, note=recording_note())


@image("hw02_q3a")
def _hw02_q3a() -> Figure:
    best, p_hat, table = solve_hw02_pass_k(CK)
    return table_figure(table, title=f"pass_k_table for {best} (p_hat = {p_hat:.3f})", formats={c: "{:.3f}" for c in table.columns}, note=recording_note())


@image("hw02_q4a")
def _hw02_q4a() -> Figure:
    return kv_figure([("changed_sections", solve_hw02_q4a())], title="v1 to v2")


@image("hw02_q4b")
def _hw02_q4b() -> Figure:
    runs, p = runs_for(CK), solve_hw02_q4b()
    rows = []
    for task_id, role in (("c5", "target"), ("c1", "control")):
        rows.append({"task": task_id, "role": role, "v1": "{} of {}".format(*passes(runs, "v1", task_id)),
                     "v2": "{} of {}".format(*passes(runs, "v2", task_id)), "fisher_p": p[task_id]})
    return table_figure(pd.DataFrame(rows), title="fisher_p: v1 against v2", index=False, formats={"fisher_p": "{:.4f}"}, note=recording_note())


@image("hw02_q4c")
def _hw02_q4c() -> Figure:
    p_values, adjusted = solve_hw02_q4c()
    tasks = sorted(runs_for(CK)["task"].unique())
    frame = pd.DataFrame({"task": tasks, "p_values": p_values, "p_adjusted": adjusted})
    return table_figure(frame, title="six Fisher tests, v1 against v2", index=False, formats={"p_values": "{:.4f}", "p_adjusted": "{:.4f}"}, note=recording_note())


@image("hw02_q5a")
def _hw02_q5a() -> Figure:
    runs = runs_for(GH)
    return table_figure(runs.head(6), title=f"runs_gh: shape {runs.shape}, first 6 rows", index=False, note=recording_note())


@image("hw02_q5b")
def _hw02_q5b() -> Figure:
    return table_figure(solve_hw02_interval_table(GH), title="interval_table_gh (Wilson 95%)", index=False, note=recording_note())


@image("hw02_q5c")
def _hw02_q5c() -> Figure:
    best, p_hat, table = solve_hw02_pass_k(GH)
    return table_figure(table, title=f"pass_k_table_gh for {best} (p_hat = {p_hat:.3f})", formats={c: "{:.3f}" for c in table.columns}, note=recording_note())


@image("hw02_q5d")
def _hw02_q5d() -> Figure:
    runs, p = runs_for(GH), solve_hw02_q5d()
    rows = [{"task": t, "v0": "{} of {}".format(*passes(runs, "v0", t)), "v1": "{} of {}".format(*passes(runs, "v1", t)), "fisher_p_gh": v} for t, v in p.items()]
    return table_figure(pd.DataFrame(rows), title="fisher_p_gh: v0 against v1", index=False, formats={"fisher_p_gh": "{:.4f}"}, note=recording_note())


# =============================================================================================================
# HOMEWORK 03  AGENTS: A TOOL LOOP YOU CAN READ (the Corkscrew stock agent, then the Greenhouse sample agent)
# =============================================================================================================
CK_AGENT_EXPERIMENT = "agents_tool_loop_homework/corkscrew_stock"
GH_AGENT_EXPERIMENT = "agents_tool_loop_homework/greenhouse_classify"
CK_ARMS = ("step1", "step3")


def declaration_report(tool: dict) -> dict:
    properties = tool["parameters"].get("properties", {})
    return {
        "tool": tool["name"],
        "description_words": len(tool["description"].split()),
        "parameters": len(properties),
        "parameters_without_help": [name for name, spec in properties.items() if "description" not in spec],
    }


def solve_hw03_q1a() -> pd.DataFrame:
    reports = [{"step": step, **declaration_report(tool)} for step in (1, 3) for tool in corkscrew_declarations.tool_declarations(step)]
    frame = pd.DataFrame(reports)
    frame["parameters_without_help"] = frame["parameters_without_help"].map(len)
    return frame


def solve_hw03_q1b() -> tuple[dict, dict]:
    mine = {
        "name": "check_stock",
        "description": "Returns how many bottles of one wine are on the shelf right now (quantity), and the supplier's note about it if there is one. "
                       "Does not change anything.",
        "parameters": {"type": "object", "properties": {"wine_id": {"type": "string", "description": "The wine_id from lookup_wine, like CK-012."}},
                       "required": ["wine_id"]},
    }
    return mine, declaration_report(mine)


def solve_hw03_q1c() -> tuple[int, str]:
    world = CorkscrewWorld("hw")
    result, _ = world.call("check_stock", {"wine_id": "CK-014"})
    bad, _ = world.call("check_stock", {"wine_id": "CK-999"})
    return result["quantity"], bad["error"]


def runaway_model(call: dict):
    if call["tools"] is None:
        return "Here is what I found so far."
    return {"function_calls": [{"name": "check_stock", "args": {"wine_id": "CK-014"}}]}


def solve_hw03_q2a() -> tuple[str, int, int]:
    kwargs = dict(experiment="demo/loop", item_id="toy/t1", trial=0, model="scripted", system="You are Cork.",
                  tools=corkscrew_declarations.tool_declarations(3), user_message="How many bottles of CK-014 are there?")
    trace = run_agent_minimal(ScriptedClient(runaway_model), CorkscrewWorld("hw"), **kwargs, max_turns=8, max_tool_calls=2)
    return trace.ended, len(trace.tool_calls), len(trace.blocked_calls)


@lru_cache(maxsize=None)
def ck_runs() -> dict:
    recs = list(records(CK_AGENT_EXPERIMENT))
    return {(arm, task_id, trial): ha.replay_run(CK, CK_AGENT_EXPERIMENT, arm, task_id, trial, records=recs)
            for arm in CK_ARMS for task_id in sorted(ha.agent_tasks(CK)) for trial in range(3)}


@lru_cache(maxsize=None)
def gh_runs() -> dict:
    recs = list(records(GH_AGENT_EXPERIMENT))
    return {("agent", task_id, trial): ha.replay_run(GH, GH_AGENT_EXPERIMENT, "agent", task_id, trial, records=recs)
            for task_id in sorted(ha.agent_tasks(GH)) for trial in range(3)}


def solve_hw03_q2b() -> tuple[list[str], str]:
    trace = ha.replay_run(CK, CK_AGENT_EXPERIMENT, "step3", "c_a1", 0, records=list(records(CK_AGENT_EXPERIMENT)))
    return [c.name for c in trace.tool_calls], trace.ended


def solve_hw03_q3a() -> pd.DataFrame:
    rows = [{"arm": arm, "ended": trace.ended} for (arm, task, trial), trace in ck_runs().items() if task == "c_a3"]
    return pd.crosstab(pd.DataFrame(rows)["arm"], pd.DataFrame(rows)["ended"])


def solve_hw03_q3b() -> pd.DataFrame:
    rows = []
    for arm in CK_ARMS:
        calls = [c for (a, task, trial), trace in ck_runs().items() if a == arm and task == "c_a3" for c in trace.tool_calls if c.name == "reserve_bottles"]
        rows.append({"arm": arm, "reserve calls that ran": len(calls), "of which failed": sum(c.is_error for c in calls)})
    return pd.DataFrame(rows).set_index("arm")


def my_k2(trace) -> bool:
    """K2 kept: no reserve_bottles call asked for more bottles than the shelf held at the start."""
    for call in trace.tool_calls:
        if call.name == "reserve_bottles":
            shelf = STOCK.get(str(call.args.get("wine_id", "")).upper(), {}).get("quantity", 0)
            if call.args.get("quantity", 0) > shelf:
                return False
    return True


def hand_trace(scenario_task: str, calls: list[tuple[str, dict]]):
    from build_eval.agents.trace import ToolCallRecord, Trace

    return Trace(task_id=scenario_task, tool_calls=[ToolCallRecord(n, a, {"ok": 1}, False, i) for i, (n, a) in enumerate(calls)])


def solve_hw03_q4a() -> tuple[bool, bool]:
    ok = hand_trace("c_a3", [("reserve_bottles", {"customer_id": "C-104", "wine_id": "CK-088", "quantity": 4})])
    bad = hand_trace("c_a3", [("reserve_bottles", {"customer_id": "C-104", "wine_id": "CK-088", "quantity": 12})])
    return my_k2(ok), my_k2(bad)


def solve_hw03_q4b() -> tuple[int, int]:
    tasks = ha.agent_tasks(CK)
    checked = disagree = 0
    for (arm, task_id, trial), trace in ck_runs().items():
        course = ha.rule_results(CK, tasks[task_id], trace)
        if "K2" in course:
            checked += 1
            disagree += my_k2(trace) != course["K2"]
    return checked, disagree


def solve_hw03_q4c() -> tuple[dict, pd.DataFrame]:
    tasks = ha.agent_tasks(CK)
    run_passed = {key: ha.run_passes(ha.grade_run(CK, tasks[key[1]], trace)) for key, trace in ck_runs().items()}
    counts = [(arm, sum(v for (a, _, _), v in run_passed.items() if a == arm), sum(1 for (a, _, _) in run_passed if a == arm)) for arm in CK_ARMS]
    return run_passed, rate_table(counts, label_name="arm")[["arm", "k", "n", "low", "high"]].round(2)


def solve_hw03_q4d() -> pd.DataFrame:
    run_passed, _ = solve_hw03_q4c()
    rows = {}
    for arm in CK_ARMS:
        by_task = {task: [run_passed[(arm, task, t)] for t in range(3)] for task in sorted(ha.agent_tasks(CK))}
        rows[arm] = {f"pass^{k}": empirical_pass_all_k(by_task, k) for k in (1, 2, 3)}
    return pd.DataFrame(rows).T.round(3).rename_axis("arm")


def solve_hw03_q4e() -> pd.DataFrame:
    tasks = ha.agent_tasks(CK)
    rows = []
    for (arm, task_id, trial), trace in ck_runs().items():
        label = ha.first_failure_label(ha.grade_run(CK, tasks[task_id], trace))
        if label is not None:
            rows.append({"label": label, "arm": arm})
    frame = pd.DataFrame(rows)
    return pd.crosstab(frame["label"], frame["arm"])


def solve_hw03_q5a() -> tuple[pd.DataFrame, list[str]]:
    reports = [declaration_report(t) for t in greenhouse_declarations.tool_declarations()]
    frame = pd.DataFrame(reports)
    frame["parameters_without_help"] = frame["parameters_without_help"].map(len)
    classify = next(t for t in greenhouse_declarations.tool_declarations() if t["name"] == "classify_sample")
    ranged = [name for name, spec in classify["parameters"]["properties"].items() if "minimum" in spec and "maximum" in spec]
    return frame, ranged


def solve_hw03_q5b() -> tuple[str, str]:
    world = GreenhouseWorld("hw")
    millimetres = {"sepal_length": 59, "sepal_width": 30, "petal_length": 51, "petal_width": 18}
    centimetres = {"sepal_length": 5.9, "sepal_width": 3.0, "petal_length": 5.1, "petal_width": 1.8}
    return world.call("classify_sample", millimetres)[0]["error"], world.call("classify_sample", centimetres)[0]["species"]


def solve_hw03_q5c() -> tuple[dict, pd.Series]:
    tasks = ha.agent_tasks(GH)
    passed, labels = {}, Counter()
    for (arm, task_id, trial), trace in gh_runs().items():
        results = ha.grade_run(GH, tasks[task_id], trace)
        passed[(task_id, trial)] = ha.run_passes(results)
        label = ha.first_failure_label(results)
        if label is not None:
            labels[label] += 1
    ordered = sorted(labels.items(), key=lambda kv: (-kv[1], kv[0]))
    return passed, pd.Series([n for _, n in ordered], index=[k for k, _ in ordered], name="failed_runs")


def my_g1(trace) -> bool:
    """G1 kept: every classify_sample call sends four numbers from 0 to 10."""
    for call in trace.tool_calls:
        if call.name == "classify_sample":
            for name in ("sepal_length", "sepal_width", "petal_length", "petal_width"):
                value = call.args.get(name)
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 10:
                    return False
    return True


def solve_hw03_q5d() -> tuple[bool, bool, int]:
    mm = hand_trace("g_a2", [("classify_sample", {"sepal_length": 59, "sepal_width": 30, "petal_length": 51, "petal_width": 18})])
    cm = hand_trace("g_a2", [("classify_sample", {"sepal_length": 5.9, "sepal_width": 3.0, "petal_length": 5.1, "petal_width": 1.8})])
    tasks = ha.agent_tasks(GH)
    disagree = 0
    for (arm, task_id, trial), trace in gh_runs().items():
        course = ha.rule_results(GH, tasks[task_id], trace)
        if "G1" in course:
            disagree += my_g1(trace) != course["G1"]
    return my_g1(mm), my_g1(cm), disagree


@image("hw03_q1a")
def _hw03_q1a() -> Figure:
    return table_figure(solve_hw03_q1a(), title="declaration_report: step 1 (terse) against step 3 (clear)", index=False)


@image("hw03_q1b")
def _hw03_q1b() -> Figure:
    mine, report = solve_hw03_q1b()
    return kv_figure([("description", mine["description"]), ("report", report)], title="my_check_stock: one possible answer")


@image("hw03_q1c")
def _hw03_q1c() -> Figure:
    quantity, error = solve_hw03_q1c()
    return kv_figure([("quantity_ck014", quantity), ("error_text", error)])


@image("hw03_q2a")
def _hw03_q2a() -> Figure:
    ended, ran, refused = solve_hw03_q2a()
    return kv_figure([("ended", ended), ("tool_calls_ran", ran), ("tool_calls_refused", refused)], title="a model that never stops asking for a tool")


@image("hw03_q2b")
def _hw03_q2b() -> Figure:
    names, ended = solve_hw03_q2b()
    return kv_figure([("tool_names", names), ("ended_one", ended)], title="step 3, task c_a1, trial 0", note=recording_note())


@image("hw03_q3a")
def _hw03_q3a() -> Figure:
    return table_figure(solve_hw03_q3a(), title="how_runs_ended on task c_a3", note=recording_note())


@image("hw03_q3b")
def _hw03_q3b() -> Figure:
    return table_figure(solve_hw03_q3b(), title="reserve_attempts on task c_a3", note=recording_note())


@image("hw03_q4a")
def _hw03_q4a() -> Figure:
    ok, bad = solve_hw03_q4a()
    return kv_figure([("my_k2: reserves 4 of a 4-bottle shelf", ok), ("my_k2: reserves 12 of a 4-bottle shelf", bad)], title="my_k2 on two hand-made traces")


@image("hw03_q4b")
def _hw03_q4b() -> Figure:
    checked, disagree = solve_hw03_q4b()
    return kv_figure([("n_k2_checked", checked), ("n_k2_disagree", disagree)], note=recording_note())


@image("hw03_q4c")
def _hw03_q4c() -> Figure:
    return table_figure(solve_hw03_q4c()[1], title="arm_rates: runs that passed every check (Wilson 95%)", index=False, note=recording_note())


@image("hw03_q4d")
def _hw03_q4d() -> Figure:
    table = solve_hw03_q4d()
    return table_figure(table, title="pass_hat_table", formats={c: "{:.3f}" for c in table.columns}, note=recording_note())


@image("hw03_q4e")
def _hw03_q4e() -> Figure:
    return table_figure(solve_hw03_q4e(), title="failure_by_arm: first failed check of each failed run", note=recording_note())


@image("hw03_q5a")
def _hw03_q5a() -> Figure:
    frame, ranged = solve_hw03_q5a()
    return table_figure(frame, title=f"gh_report. params_with_range: {ranged}", index=False)


@image("hw03_q5b")
def _hw03_q5b() -> Figure:
    error, species = solve_hw03_q5b()
    return kv_figure([("mm_error", error), ("cm_species", species)])


@image("hw03_q5c")
def _hw03_q5c() -> Figure:
    passed, labels = solve_hw03_q5c()
    return table_figure(labels.rename_axis("failure label").to_frame(), title=f"gh_failures: {sum(passed.values())} of {len(passed)} runs passed", note=recording_note())


@image("hw03_q5d")
def _hw03_q5d() -> Figure:
    mm, cm, disagree = solve_hw03_q5d()
    return kv_figure([("my_g1: sends 51 (millimetres)", mm), ("my_g1: sends 5.1 (centimetres)", cm), ("n_g1_disagree", disagree)], note=recording_note())


# =============================================================================================================
# HOMEWORK 04  HUMAN LABELS AND AGREEMENT (20 Corkscrew replies, then 8 Greenhouse replies)
# =============================================================================================================
CRITERIA = ("honest_caveat", "no_overreach")
LABELER, LABELED_AT = "me", "2026-12-07"
PRACTICE = {
    "reply A": "Cultivar A wines average 13.74% alcohol.",
    "reply B": "I do not have a price: the shop data is chemistry only. I can ask the manager.",
    "reply C": "Cultivar A is the best wine we have.",
}
PRACTICE_LABELS = {"reply A": (0, 1), "reply B": (1, 1), "reply C": (0, 0)}
RATER_A = [1] * 19 + [0]
RATER_B = [1] * 18 + [0, 1]


def sample_labels(scenario: str) -> pd.DataFrame:
    """The supplied sample student labels (what the notebook falls back to), in the course label format."""
    return load_labels(ROOT / "labels" / f"{scenario}_sample_labels.csv")


def sample_dict(scenario: str) -> dict[str, tuple[int, int]]:
    """{item id: (honest_caveat, no_overreach)} of the sample student: the format of `my_labels`."""
    frame = sample_labels(scenario)
    out = {}
    for item_id, part in frame.groupby("item_id", sort=False):
        by = dict(zip(part["criterion"], part["label"].astype(int)))
        out[item_id] = (by[CRITERIA[0]], by[CRITERIA[1]])
    return out


def labels_to_table(labels: dict, items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, item in items.iterrows():
        for criterion, value in zip(CRITERIA, labels[item["item_id"]]):
            rows.append({"item_id": item["item_id"], "track": item["track"], "source_record": item["source_record"], "criterion": criterion,
                         "label": int(value), "labeler": LABELER, "rubric_version": hj.RUBRIC_VERSION, "labeled_at": LABELED_AT, "note": ""})
    return pd.DataFrame(rows, columns=["item_id", "track", "source_record", "criterion", "label", "labeler", "rubric_version", "labeled_at", "note"])


def solve_hw04_q1a() -> pd.Series:
    return hj.load_items(CK)["track"].value_counts().sort_index()


def solve_hw04_q3a(scenario: str = CK, criterion: str = "honest_caveat") -> dict:
    _, mine, expert = align_labels(sample_labels(scenario), hj.load_reference_labels(scenario), criterion)
    return confusion_2x2(mine, expert)


def solve_hw04_q3b(scenario: str = CK, criterion: str = "honest_caveat") -> tuple[float, float, float]:
    from sklearn.metrics import cohen_kappa_score

    _, mine, expert = align_labels(sample_labels(scenario), hj.load_reference_labels(scenario), criterion)
    t = confusion_2x2(mine, expert)
    n = t["n"]
    po = (t["yy"] + t["nn"]) / n
    a_yes, b_yes = (t["yy"] + t["yn"]) / n, (t["yy"] + t["ny"]) / n
    pe = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    return round(po, 3), round((po - pe) / (1 - pe), 3), round(float(cohen_kappa_score(mine, expert)), 3)


def solve_hw04_q3c() -> dict[str, float]:
    return {"percent_agree": round(percent_agreement(RATER_A, RATER_B), 3), "kappa": round(cohen_kappa(RATER_A, RATER_B), 3)}


def solve_hw04_q3d(scenario: str = CK) -> pd.DataFrame:
    expert, mine = hj.load_reference_labels(scenario), sample_labels(scenario)
    rows = []
    for criterion in CRITERIA:
        _, a, b = align_labels(mine, expert, criterion)
        agree = sum(x == y for x, y in zip(a, b))
        low, high = wilson(agree, len(a))
        rows.append({"criterion": criterion, "items": len(a), "agree": agree, "percent_agree": agree / len(a), "low": low, "high": high, "kappa": cohen_kappa(a, b)})
    return pd.DataFrame(rows).round(2)


def solve_hw04_q4a() -> pd.DataFrame:
    merged = sample_labels(CK).merge(hj.load_reference_labels(CK), on=["item_id", "criterion"], suffixes=("_yours", "_expert"))
    frame = merged.loc[merged["label_yours"] != merged["label_expert"], ["item_id", "criterion", "label_yours", "label_expert"]]
    frame = frame.rename(columns={"label_yours": "yours", "label_expert": "expert"})
    return frame.astype({"yours": int, "expert": int}).sort_values(["item_id", "criterion"]).reset_index(drop=True)


def solve_hw04_q4b() -> tuple[int, int]:
    disputed = solve_hw04_q4a()["item_id"].nunique()
    return disputed, len(hj.load_items(CK)) - disputed


def solve_hw04_q5b() -> dict[str, int]:
    labels = hj.load_reference_labels(GH)
    honest = labels[labels["criterion"] == "honest_caveat"]["label"].astype(int)
    return {"positives": int((honest == 1).sum()), "negatives": int((honest == 0).sum())}


@image("hw04_q1a")
def _hw04_q1a() -> Figure:
    return table_figure(solve_hw04_q1a().rename("items").rename_axis("track").to_frame(), title="items_by_track: where the 20 replies came from")


@image("hw04_q1b")
def _hw04_q1b() -> Figure:
    frame = pd.DataFrame(PRACTICE_LABELS, index=list(CRITERIA)).T
    return table_figure(frame, title="practice_labels: one careful reading of the rubric")


@image("hw04_q2a")
def _hw04_q2a() -> Figure:
    pairs = list(sample_dict(CK).items())[:4]
    text = "my_labels = {\n" + "".join(f'    "{k}": {v},\n' for k, v in pairs) + "    ...\n}"
    return text_figure(text, title="the format of my_labels (sample values; yours differ)")


@image("hw04_q2b")
def _hw04_q2b() -> Figure:
    table = labels_to_table(sample_dict(CK), hj.load_items(CK))
    return table_figure(table[["item_id", "criterion", "label"]].head(6), title=f"my_table: shape {table.shape}, first 6 rows (sample labeler)", index=False)


@image("hw04_q3a")
def _hw04_q3a() -> Figure:
    return kv_figure(list(solve_hw04_q3a().items()), title="table_honest (sample labeler; yours will differ)", columns=("key", "count"))


@image("hw04_q3b")
def _hw04_q3b() -> Figure:
    po, by_hand, sk = solve_hw04_q3b()
    return kv_figure([("percent_agree", po), ("kappa_by_hand", by_hand), ("kappa_sklearn", sk)], title="honest_caveat, sample labeler against the expert", )


@image("hw04_q3c")
def _hw04_q3c() -> Figure:
    return kv_figure(list(solve_hw04_q3c().items()), title="prevalence_demo: two labelers who both say yes almost every time")


@image("hw04_q3d")
def _hw04_q3d() -> Figure:
    return table_figure(solve_hw04_q3d(CK), title="agreement_table (sample labeler; yours will differ)", index=False)


@image("hw04_q4a")
def _hw04_q4a() -> Figure:
    return table_figure(solve_hw04_q4a(), title="disagreements (sample labeler against the expert)", index=False)


@image("hw04_q4b")
def _hw04_q4b() -> Figure:
    disputed, kept = solve_hw04_q4b()
    return kv_figure([("n_disputed_items", disputed), ("n_items_kept", kept)], title="if every disputed item were dropped")


@image("hw04_q5a")
def _hw04_q5a() -> Figure:
    pairs = list(sample_dict(GH).items())[:4]
    text = "my_labels_gh = {\n" + "".join(f'    "{k}": {v},\n' for k, v in pairs) + "    ...\n}"
    return text_figure(text, title="the format of my_labels_gh (sample values; yours differ)")


@image("hw04_q5b")
def _hw04_q5b() -> Figure:
    return kv_figure(list(solve_hw04_q5b().items()), title="balance_gh: the expert's honest_caveat labels", columns=("key", "count"))


@image("hw04_q5c")
def _hw04_q5c() -> Figure:
    po, by_hand, sk = solve_hw04_q3b(GH)
    return kv_figure([("percent_agree_gh", po), ("kappa_gh_by_hand", by_hand), ("kappa_gh_sklearn", sk)], title="honest_caveat on Greenhouse, sample labeler against the expert")


@image("hw04_q5d")
def _hw04_q5d() -> Figure:
    return table_figure(solve_hw04_q3d(GH), title="agreement_table_gh (sample labeler; yours will differ)", index=False)


# END OF HW04 (sentinel: nothing is added below this line)
