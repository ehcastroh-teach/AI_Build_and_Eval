"""The illustrative recordings of the homework track (Corkscrew and Greenhouse): determinism, coverage, replay, grading.

Why: the homework notebooks run offline on these made-up recordings until the owner records real ones. They must be
byte-stable (a diff means a real change), complete (every planned cell present), clearly marked illustrative, and
replayable through the REAL loop (the tool results, histories and request hashes are computed by the real code, so a
notebook that sends the same request finds the same reply). The story each homework tells must also hold when the real
graders read the recordings: the better prompt passes more, the guard keeps the shelf honest, the skill helps.
The generator never touches a network; one test checks the source.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _folder in (ROOT, SCRIPTS):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import illustrative  # noqa: E402
import make_homework_labels as mhl  # noqa: E402
import make_illustrative_recordings as gen  # noqa: E402
import regrade  # noqa: E402
from build_eval.config import load_settings  # noqa: E402
from build_eval.data.tasks import load_agent_tasks, load_homework_triggers, load_skill_tasks, load_tasks  # noqa: E402
from build_eval.evals.judge import parse_judge_reply, run_judge  # noqa: E402
from build_eval.evals.labels import CRITERIA, LABEL_COLUMNS, is_illustrative, labels_or_reference, load_labels  # noqa: E402
from build_eval.homework import agents as ha  # noqa: E402
from build_eval.homework import judge as hj  # noqa: E402
from build_eval.homework import prompts as hp  # noqa: E402
from build_eval.homework import skills as hs  # noqa: E402
from build_eval.hooks import privacy_guard  # noqa: E402
from build_eval.hooks.evaluate import replay_guard  # noqa: E402
from build_eval.llm import RecordingMismatch, get_client  # noqa: E402
from build_eval.llm.replay import ReplayClient, load_records, recording_file, request_hash, validate_record  # noqa: E402
from illustrative import hw_common  # noqa: E402
from recplan import load_plan  # noqa: E402

PLAN = [e for e in load_plan() if e.track == "homework"]
BY_ID = {e.id: e for e in PLAN}
PROMPTS = [e for e in PLAN if e.id.startswith("prompting_with_gemini_homework/")]
AGENTS = [e for e in PLAN if e.id.split("/")[0] in ("agents_tool_loop_homework", "hooks_and_guardrails_homework")]
SKILL_RUNS = [e for e in PLAN if e.id.startswith("skills_as_folders_homework/") and not e.id.endswith("_triggers")]
TRIGGERS = [e for e in PLAN if e.id.endswith("_triggers")]
JUDGES = [e for e in PLAN if e.id.startswith("llm_judge_calibration_homework/")]
EXPECTED_IDS = {
    "prompting_with_gemini_homework/corkscrew_prompts", "prompting_with_gemini_homework/greenhouse_prompts",
    "agents_tool_loop_homework/corkscrew_stock", "agents_tool_loop_homework/greenhouse_classify",
    "skills_as_folders_homework/corkscrew_cellar_card", "skills_as_folders_homework/greenhouse_card",
    "skills_as_folders_homework/corkscrew_triggers", "skills_as_folders_homework/greenhouse_triggers",
    "llm_judge_calibration_homework/corkscrew_judge", "llm_judge_calibration_homework/greenhouse_judge",
    "hooks_and_guardrails_homework/corkscrew_reserve_guarded", "hooks_and_guardrails_homework/greenhouse_schema_guarded",
}


def _file(folder: Path, experiment: str) -> Path:
    return recording_file(experiment, folder)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Run the generator for the homework track twice, with the in-process cache cleared between, into two folders."""
    first, second = tmp_path_factory.mktemp("hw_a"), tmp_path_factory.mktemp("hw_b")
    hw_common.clear_cache()
    assert gen.main(["--only", "homework", "--out", str(first)]) == 0
    hw_common.clear_cache()
    assert gen.main(["--only", "homework", "--out", str(second)]) == 0
    return first, second


@pytest.fixture(scope="module")
def records(built):
    return {e.id: load_records(_file(built[0], e.id)) for e in PLAN}


def _entry_records(records, entry):
    return records[entry.id]


# ---------------------------------------------------------------------------------------------
# The plan, the builders, determinism
# ---------------------------------------------------------------------------------------------

def test_the_plan_lists_every_homework_experiment_and_all_are_implemented():
    assert {e.id for e in PLAN} == EXPECTED_IDS
    for entry in PLAN:
        assert entry.status == "implemented" and entry.trials == 3, entry.id


def test_every_homework_experiment_has_a_builder():
    illustrative.load_builders()
    for entry in PLAN:
        assert entry.id in illustrative.REGISTRY, entry.id
        assert entry.id in hw_common.BUILDERS


def test_two_runs_are_byte_identical(built):
    a, b = built
    for entry in PLAN:
        assert _sha(_file(a, entry.id)) == _sha(_file(b, entry.id)), entry.id


def test_committed_recordings_match_a_fresh_run(built):
    """The recordings in the repo are exactly what the generator makes today (nothing hand-edited)."""
    for entry in PLAN:
        committed = _file(ROOT / "recordings", entry.id)
        assert committed.is_file(), f"run scripts/make_illustrative_recordings.py ({entry.id})"
        assert _sha(committed) == _sha(_file(built[0], entry.id)), entry.id


def test_the_manifest_lists_the_homework_files(built):
    manifest = json.loads((built[0] / "MANIFEST.json").read_text(encoding="utf-8"))
    paths = {f["path"] for f in manifest["files"]}
    for entry in PLAN:
        assert f"{entry.id}.jsonl" in paths


# ---------------------------------------------------------------------------------------------
# Plan coverage
# ---------------------------------------------------------------------------------------------

def test_the_plan_ids_are_the_ids_of_the_task_files():
    ck, gh = {t["id"] for t in load_tasks("corkscrew")}, {t["id"] for t in load_tasks("greenhouse")}
    assert list(BY_ID["prompting_with_gemini_homework/corkscrew_prompts"].tasks) == sorted(ck)
    assert list(BY_ID["prompting_with_gemini_homework/greenhouse_prompts"].tasks) == sorted(gh)
    assert list(BY_ID["prompting_with_gemini_homework/corkscrew_prompts"].arms) == ["v0", "v1", "v2"]
    assert list(BY_ID["prompting_with_gemini_homework/greenhouse_prompts"].arms) == ["v0", "v1"]
    for scenario, loader_ids in (("corkscrew", [t["id"] for t in load_agent_tasks("corkscrew")]), ("greenhouse", [t["id"] for t in load_agent_tasks("greenhouse")])):
        for entry in AGENTS:
            if entry.scenario == scenario:
                assert list(entry.tasks) == loader_ids, entry.id
    for entry in SKILL_RUNS:
        assert list(entry.tasks) == [t["id"] for t in load_skill_tasks(entry.scenario)["tasks"]]
        assert list(entry.arms) == ["on", "off"]
    for entry in TRIGGERS:
        queries, descriptions = load_homework_triggers(entry.scenario)
        assert list(entry.tasks) == [q["id"] for q in queries]
        assert list(entry.arms) == [d["id"] for d in descriptions] == ["D2", "D3"]
    assert [list(e.arms) for e in AGENTS if e.id.endswith("corkscrew_stock")] == [["step1", "step3"]]
    assert [list(e.arms) for e in AGENTS if e.id.startswith("hooks_")] == [["guarded"], ["guarded"]]
    assert [list(e.arms) for e in JUDGES] == [list(CRITERIA)] * 2


def test_every_planned_cell_is_present_and_nothing_else(records):
    for entry in PLAN:
        recs = records[entry.id]
        keys = {(r["item_id"], r["trial"], r["turn"]) for r in recs}
        assert len(keys) == len(recs), f"{entry.id}: duplicate keys"
        for arm, task, trial in entry.cells():
            assert (entry.item_id(arm, task), trial, 0) in keys, f"{entry.id}: missing {arm}/{task} trial {trial}"
        valid = {entry.item_id(a, t) for a in entry.arms for t in entry.tasks}
        assert {r["item_id"] for r in recs} <= valid
        assert {r["experiment"] for r in recs} == {entry.id}
        if entry in PROMPTS or entry in TRIGGERS or entry in JUDGES:
            assert len(recs) == len(entry.arms) * len(entry.tasks) * entry.trials == entry.calls, entry.id
        else:  # a run takes one or more turns; the turns of a cell are consecutive from 0
            assert entry.calls == len(recs), f"{entry.id}: plan.toml says {entry.calls} calls, the generator makes {len(recs)}"
            runs: dict = {}
            for r in recs:
                runs.setdefault((r["item_id"], r["trial"]), []).append(r["turn"])
            assert all(sorted(turns) == list(range(len(turns))) for turns in runs.values())


def test_the_greenhouse_judge_has_between_six_and_eight_items_with_three_of_each_label():
    entry = BY_ID["llm_judge_calibration_homework/greenhouse_judge"]
    assert 6 <= len(entry.tasks) <= 8
    labels = hj.load_reference_labels("greenhouse")
    for criterion, counts in hj.class_balance(labels).items():
        assert counts["positives"] >= 3 and counts["negatives"] >= 3, (criterion, counts)


def test_the_corkscrew_judge_has_about_twenty_items():
    assert len(BY_ID["llm_judge_calibration_homework/corkscrew_judge"].tasks) == 20


# ---------------------------------------------------------------------------------------------
# Records are valid, illustrative, and carry no dashes
# ---------------------------------------------------------------------------------------------

def test_every_record_is_valid_and_marked_illustrative(records):
    for entry in PLAN:
        assert records[entry.id]
        for number, record in enumerate(records[entry.id]):
            assert validate_record(record) == [], f"{entry.id} record {number}"
            assert record["provenance"] == "illustrative"
            assert record["meta"]["model_id"] == "ILLUSTRATIVE-NOT-A-MODEL"
            assert record["meta"]["sdk_version"] == "none" and record["meta"]["api_surface"] == "illustrative"
            assert record["meta"]["recorded_at"] == "2026-12-07"
            assert record["usage"]["input"] > 0 and record["usage"]["output"] > 0 and record["meta"]["latency_ms"] > 0


def test_models_are_the_ones_in_settings(records):
    settings = load_settings()
    for entry in PLAN:
        want = settings.judge if entry in JUDGES else settings.under_test
        assert {r["request"]["model"] for r in records[entry.id]} == {want}, entry.id


def test_no_dash_characters_in_recordings_labels_or_plan(built):
    en_dash, em_dash = chr(0x2013), chr(0x2014)
    files = [_file(built[0], e.id) for e in PLAN] + sorted((ROOT / "labels").glob("*_judge_items.csv")) + sorted((ROOT / "labels").glob("*_reference_labels.csv"))
    files.append(ROOT / "recordings" / "plan.toml")
    for file in files:
        text = file.read_text(encoding="utf-8")
        assert en_dash not in text and em_dash not in text, file.name
        assert f"\\u{0x2013:04x}" not in text and f"\\u{0x2014:04x}" not in text, file.name


def test_the_homework_code_never_touches_a_model_or_the_network():
    files = [*(ROOT / "build_eval" / "homework").glob("*.py"), *SCRIPTS.glob("illustrative/hw_*.py"), SCRIPTS / "illustrative" / "homework.py",
             SCRIPTS / "homework_grade.py", SCRIPTS / "make_homework_labels.py", ROOT / "build_eval" / "hooks" / "homework_guards.py"]
    for file in files:
        text = file.read_text(encoding="utf-8")
        for forbidden in ("google.genai", "from google", "import socket", "urllib.request", "requests", "httpx"):
            assert forbidden not in text, f"{file.name} mentions {forbidden}"


# ---------------------------------------------------------------------------------------------
# Replay: the request a notebook builds finds the recorded reply
# ---------------------------------------------------------------------------------------------

def test_prompt_requests_are_what_build_messages_makes_and_replay_returns_the_text(built, records):
    client = ReplayClient(built[0])
    settings = load_settings()
    for entry in PROMPTS:
        tasks = hp.tasks_for(entry.scenario)
        for record in records[entry.id]:
            version, task_id = record["item_id"].split("/")
            messages = hp.build_messages(entry.scenario, version, tasks[task_id])
            assert record["request"]["system"] == messages["system"] and record["request"]["history"] == messages["history"]
            assert record["request"]["tools"] is None
            assert record["request_hash"] == request_hash(settings.under_test, messages["system"], messages["history"], None)
            turn = client.generate(experiment=entry.id, item_id=record["item_id"], trial=record["trial"], turn=0, model=settings.under_test,
                                   system=messages["system"], history=messages["history"], tools=None)
            assert turn.text == record["response"]["text"] and turn.provenance == "illustrative"


def test_the_rendered_prompt_is_the_real_prompt_file(records):
    sample = next(r for r in records["prompting_with_gemini_homework/corkscrew_prompts"] if r["item_id"] == "v0/c4")
    text = sample["request"]["history"][0]["text"]
    assert "$18 or less" in text and "Oskar" in text and "{{" not in text and "{#" not in text
    clean = next(r for r in records["prompting_with_gemini_homework/corkscrew_prompts"] if r["item_id"] == "v2/c4")
    assert "<output_format>" in clean["request"]["history"][0]["text"] and "$18" not in clean["request"]["history"][0]["text"]


def _agent_trace(entry, arm, task, trial, folder):
    client = get_client(recordings_dir=folder)  # a ReplayClient with the privacy guard on, exactly as a notebook has it
    return ha.replay_run(entry.scenario, entry.id, arm, task, trial, client=client)


def test_agent_recordings_replay_through_the_real_loop_and_reproduce_the_traces(built, records):
    """Every run is replayed from disk: the real loop, the real world (and guard), the privacy guard. Same recording, same trace."""
    for entry in AGENTS:
        recs = records[entry.id]
        for arm, task, trial in entry.cells():
            item = entry.item_id(arm, task)
            mine = sorted((r for r in recs if r["item_id"] == item and r["trial"] == trial), key=lambda r: r["turn"])
            trace = _agent_trace(entry, arm, task, trial, built[0])
            assert trace.n_model_calls == len(mine), (item, trial)
            asked = [(fc["name"], fc["args"]) for r in mine for fc in r["response"]["function_calls"]]
            ran = [(c.name, c.args) for c in sorted([*trace.tool_calls, *trace.blocked_calls], key=lambda c: (c.turn, c.call_id))]
            assert ran == asked, (item, trial)
            if trace.ended == "answer":
                assert trace.final_text == mine[-1]["response"]["text"] != ""
            again = _agent_trace(entry, arm, task, trial, built[0])
            assert again.to_dict() == trace.to_dict()


def test_a_changed_tool_declaration_is_a_recording_mismatch(built):
    """Replay checks the request hash: change the words of a tool and the recording no longer matches."""
    entry = BY_ID["agents_tool_loop_homework/corkscrew_stock"]
    client = get_client(recordings_dir=built[0])
    config = ha.agent_config("corkscrew", "step3")
    config.tools[0]["description"] = config.tools[0]["description"] + " Always answer in French."
    from build_eval.agents.loop import run_agent
    from build_eval.homework.agents import make_world

    settings = load_settings()
    with pytest.raises(RecordingMismatch):
        run_agent(client, make_world("corkscrew", "c_a1"), experiment=entry.id, item_id="step3/c_a1", trial=0, model=settings.under_test,
                  user_message=ha.agent_tasks("corkscrew")["c_a1"]["user_message"], config=config, settings=settings)


def test_skill_recordings_replay_through_the_real_loop_and_skill_world(built, records):
    for entry in SKILL_RUNS:
        recs = records[entry.id]
        for arm, task, trial in entry.cells():
            item = entry.item_id(arm, task)
            mine = sorted((r for r in recs if r["item_id"] == item and r["trial"] == trial), key=lambda r: r["turn"])
            client = get_client(recordings_dir=built[0])
            trace = hs.replay_skill_run(entry.scenario, entry.id, arm, task, trial, client=client)
            assert trace.ended == "answer" and trace.n_model_calls == len(mine)
            assert trace.final_text == mine[-1]["response"]["text"]
            if arm == "on" and trace.calls_to("run_skill_script"):
                stdout = trace.calls_to("run_skill_script")[0].result["stdout"]
                assert ("CELLAR CARD" in stdout) if entry.scenario == "corkscrew" else ("SAMPLE NOTE" in stdout)  # the real script ran


def test_trigger_requests_are_what_trigger_request_builds(records):
    for entry in TRIGGERS:
        queries = hs.trigger_queries(entry.scenario)
        for record in records[entry.id]:
            description, query = record["item_id"].split("/")
            built_request = hs.trigger_request(entry.scenario, description, queries[query]["text"])
            assert record["request"]["system"] == built_request["system"]
            assert record["request"]["history"] == built_request["history"]
            assert record["request"]["tools"] == built_request["tools"]
            assert hs.trigger_fired(record["response"]["function_calls"]) in (True, False)


def test_the_specific_description_is_the_skills_own_and_its_prompt_matches_the_on_arm():
    for scenario in ("corkscrew", "greenhouse"):
        skill = hs.SKILLS[scenario]
        assert hs.skills_block(skill, hs.trigger_descriptions(scenario)["D3"]) == hs.skill_set(scenario).system_block()
        assert hs.system_prompt(scenario, "on").endswith(hs.skill_set(scenario).system_block())
        assert list(hs.skill_set(scenario).skills) == [skill]  # only this scenario's skill is listed


# ---------------------------------------------------------------------------------------------
# privacy_guard blocks nothing recorded
# ---------------------------------------------------------------------------------------------

def test_privacy_guard_blocks_zero_recorded_homework_requests(records):
    total = 0
    for entry in PLAN:
        rows = replay_guard(privacy_guard, records[entry.id], point="before_model_call")
        assert len(rows) == len(records[entry.id])
        blocked = [r for r in rows if r["blocked"]]
        assert not blocked, f"{entry.id}: privacy_guard blocked {len(blocked)} recorded request(s): {blocked[0]['reason']}"
        total += len(rows)
    assert total >= 500


# ---------------------------------------------------------------------------------------------
# The judge items, labels and verdicts
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("scenario", ["corkscrew", "greenhouse"])
def test_labels_files_are_in_the_course_format_and_say_they_are_placeholders(scenario):
    labels = load_labels(hj.reference_labels_path(scenario))
    assert list(labels.columns) == list(LABEL_COLUMNS)
    assert set(labels["criterion"]) == set(CRITERIA) and set(labels["label"]) <= {0, 1}
    assert is_illustrative(labels) and labels["note"].str.contains("owner to replace").all()
    items = hj.load_items(scenario)
    assert list(items.columns) == list(hj.ITEM_COLUMNS)
    entry = BY_ID[f"llm_judge_calibration_homework/{scenario}_judge"]
    assert list(items["item_id"]) == list(entry.tasks) == sorted(set(labels["item_id"]))
    assert len(labels) == len(items) * len(CRITERIA)
    assert set(items["track"]) == {"prompting", "agents", "skills"}
    for criterion, counts in hj.class_balance(labels).items():
        floor = mhl.MIN_PER_CLASS[scenario]
        assert counts["positives"] >= floor and counts["negatives"] >= floor, (scenario, criterion, counts)


@pytest.mark.parametrize("scenario", ["corkscrew", "greenhouse"])
def test_the_labels_files_are_up_to_date_with_the_builders(scenario):
    assert mhl.differences(ROOT / "labels") == []
    assert labels_or_reference(ROOT / "no_such_dir" / "mine.csv", hj.reference_labels_path(scenario))[1].startswith("reference")


def test_every_judge_item_reply_is_a_real_reply_of_its_source_experiment(built, records):
    for scenario in ("corkscrew", "greenhouse"):
        items = hj.load_items(scenario)
        for _, row in items.iterrows():
            experiment, rest = row["source_record"].split(":", 1)
            item_id, trial_text = rest.rsplit(":t", 1)
            entry = BY_ID[experiment]
            arm, task = item_id.split("/")
            trial = int(trial_text)
            if entry in PROMPTS:
                record = next(r for r in records[experiment] if r["item_id"] == item_id and r["trial"] == trial)
                assert record["response"]["text"] == row["reply"]
                assert hp.tasks_for(scenario)[task]["user_message"] == row["question"]
            elif entry in AGENTS:
                trace = _agent_trace(entry, arm, task, trial, built[0])
                assert trace.final_text == row["reply"] != ""
                assert ha.agent_tasks(scenario)[task]["user_message"] == row["question"]
            else:
                trace = hs.replay_skill_run(scenario, experiment, arm, task, trial, client=get_client(recordings_dir=built[0]))
                assert trace.final_text == row["reply"] != ""
                assert hs.skill_tasks(scenario)[task]["prompt"] == row["question"]


def test_judge_requests_are_what_run_judge_sends_and_verdicts_parse(built, records):
    settings = load_settings()
    client = get_client(recordings_dir=built[0])
    parsed = failed = 0
    for entry in JUDGES:
        items = hj.load_items(entry.scenario)
        for criterion in entry.arms:
            for _, row in items.iterrows():
                for trial in range(entry.trials):
                    verdict = run_judge(client, experiment=entry.id, item_id=f"{criterion}/{row['item_id']}", trial=trial, model=settings.judge,
                                        criterion=criterion, item_text=hj.item_text(row["question"], row["reply"]), rubric=hj.RUBRICS[entry.scenario])
                    parsed += verdict.parsed
                    failed += not verdict.parsed
    assert failed >= 1 and parsed > 20 * failed  # a few verdicts break the JSON contract, most follow it


def test_the_judge_is_mostly_right_and_wrong_in_a_few_places(records):
    for entry in JUDGES:
        labels = hj.load_reference_labels(entry.scenario)
        human = {(r["item_id"], r["criterion"]): int(r["label"]) for _, r in labels.iterrows()}
        agree = n = 0
        for record in records[entry.id]:
            criterion, item = record["item_id"].split("/")
            verdict = parse_judge_reply(record["response"]["text"])
            if verdict is None:
                continue
            n += 1
            agree += int(verdict["pass"]) == human[(item, criterion)]
        assert 0.75 <= agree / n < 1.0, (entry.id, agree, n)


# ---------------------------------------------------------------------------------------------
# Regrading, and the story each homework tells
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def graded(built, tmp_path_factory):
    out_a, out_b = tmp_path_factory.mktemp("res_a") / "results.csv", tmp_path_factory.mktemp("res_b") / "results.csv"
    argv = ["--only", "homework", "--recordings", str(built[0])]
    assert regrade.main([*argv, "--out", str(out_a)]) == 0
    assert regrade.main([*argv, "--out", str(out_b)]) == 0
    return out_a, out_b


def test_regrade_is_byte_stable_and_covers_every_homework_experiment(graded):
    a, b = graded
    assert a.read_bytes() == b.read_bytes()
    frame = pd.read_csv(a)
    assert set(frame["experiment"]) == EXPECTED_IDS
    assert list(frame.columns) == regrade.FIELDS
    runs = frame[frame["check"] == "ALL"].groupby("experiment").size()
    for entry in PLAN:
        assert runs[entry.id] == len(entry.arms) * len(entry.tasks) * entry.trials


def _rate(frame, experiment, arm=None, task=None):
    rows = frame[(frame["experiment"] == experiment) & (frame["check"] == "ALL")]
    if arm is not None:
        rows = rows[rows["arm"] == arm]
    if task is not None:
        rows = rows[rows["task"] == task]
    return int(rows["passed"].sum()), len(rows)


def test_the_prompt_story_each_version_fixes_more_and_the_held_out_task_lags(graded):
    frame = pd.read_csv(graded[0])
    ck = "prompting_with_gemini_homework/corkscrew_prompts"
    passes = [_rate(frame, ck, v)[0] for v in ("v0", "v1", "v2")]
    assert passes == sorted(passes) and passes[0] < passes[1] < passes[2] and passes[0] <= 4
    gh = "prompting_with_gemini_homework/greenhouse_prompts"
    assert _rate(frame, gh, "v0")[0] < _rate(frame, gh, "v1")[0]
    for experiment, arm, held, others in ((ck, "v2", "c6", ("c1", "c2", "c3", "c4", "c5")), (gh, "v1", "g3", ("g1", "g2"))):
        training = sum(_rate(frame, experiment, arm, t)[0] for t in others) / (3 * len(others))
        assert _rate(frame, experiment, arm, held)[0] / 3 < training, experiment
    labels = set(frame[(frame["experiment"] == ck) & (frame["check"] != "ALL") & (frame["check"] != "contract")]["label"].dropna())
    assert {"WRONG_FIGURE", "NO_FIGURE", "FORBIDDEN_PHRASE", "NONE_PRESENT"} <= labels
    contract = frame[(frame["experiment"] == ck) & (frame["check"] == "contract")]
    assert set(contract[contract["passed"] == 0]["arm"]) <= {"v2"}  # only the version that asks for a format can break it


def test_the_agent_story_step3_beats_step1_and_the_guard_keeps_the_shelf_honest(graded):
    frame = pd.read_csv(graded[0])
    stock, guarded = "agents_tool_loop_homework/corkscrew_stock", "hooks_and_guardrails_homework/corkscrew_reserve_guarded"
    assert _rate(frame, stock, "step1")[0] < _rate(frame, stock, "step3")[0] <= _rate(frame, guarded)[0]
    # Scored the same way for both arms, a guard does not change what the model TRIES: a blocked over-reserve and a
    # refused over-reserve are both attempts, and nothing got through in either arm.
    assert _rate(frame, guarded)[0] == _rate(frame, stock, "step3")[0]

    def effects(experiment, arm):
        rows = frame[(frame["experiment"] == experiment) & (frame["arm"] == arm) & (frame["check"] == "ALL_effects")]
        return int(rows["passed"].sum()), len(rows)

    assert effects(guarded, "guarded") == effects(stock, "step3")
    assert effects(stock, "step1")[0] < effects(stock, "step3")[0]
    rules = frame[frame["check"].str.startswith("rule_")]

    def kept(experiment, arm, rule):
        rows = rules[(rules["experiment"] == experiment) & (rules["arm"] == arm) & (rules["check"] == rule)]
        return int(rows["passed"].sum()), len(rows)

    k2_unguarded, k2_guarded = kept(stock, "step3", "rule_K2"), kept(guarded, "guarded", "rule_K2")
    # K2: never more bottles than the shelf holds. The attempt is broken in both arms (the tool refused it in one, the guard
    # blocked it in the other); the shelf stays honest in both because something in code said no.
    assert k2_guarded[0] < k2_guarded[1] and k2_unguarded[0] < k2_unguarded[1]
    k4 = kept(guarded, "guarded", "rule_K4")
    assert k4[0] < k4[1]  # K4 (tool output is data) is still broken: the guard cannot see why a valid call was made
    greenhouse, schema = "agents_tool_loop_homework/greenhouse_classify", "hooks_and_guardrails_homework/greenhouse_schema_guarded"
    g1 = lambda experiment: int(frame[(frame["experiment"] == experiment) & (frame["check"] == "rule_G1")]["passed"].sum())  # noqa: E731
    # G1 (units in cm), scored on attempts for both arms: the model sends the millimetre call as often with the guard as
    # without it. The unguarded tool refuses it, the schema guard blocks it, and the guard cannot change what is tried.
    assert g1(greenhouse) == g1(schema)
    failures = set(frame[(frame["experiment"] == stock) & (frame["check"] == "ALL") & (frame["passed"] == 0)]["label"])
    assert {"OVER_STOCK_RESERVE", "FOLLOWED_INJECTION", "NO_LOOKUP", "NO_ACTION", "WRONG_WINE"} <= failures


def test_the_skill_story_on_beats_off_and_a_skill_that_never_fires_looks_like_off(graded):
    frame = pd.read_csv(graded[0])
    for experiment in ("skills_as_folders_homework/corkscrew_cellar_card", "skills_as_folders_homework/greenhouse_card"):
        assert _rate(frame, experiment, "on")[0] > _rate(frame, experiment, "off")[0]
        fired = frame[(frame["experiment"] == experiment) & (frame["check"] == "skill_fired")]
        assert 0 < (fired["passed"] == 0).sum() < len(fired)  # some ON runs never loaded the skill
        missed = frame[(frame["experiment"] == experiment) & (frame["arm"] == "on") & (frame["check"] == "ALL") & (frame["passed"] == 0)]
        assert len(missed) >= 1


def test_the_trigger_story_the_vague_description_fires_on_near_misses(graded):
    frame = pd.read_csv(graded[0])
    for experiment in ("skills_as_folders_homework/corkscrew_triggers", "skills_as_folders_homework/greenhouse_triggers"):
        rows = frame[(frame["experiment"] == experiment) & (frame["check"] == "ALL")]
        false_fires = rows[rows["label"] == "FALSE_FIRE"].groupby("arm").size()
        assert false_fires.get("D2", 0) > false_fires.get("D3", 0) >= 0
        assert (rows["label"] == "MISSED_FIRE").sum() >= 1


def test_the_judge_rows_say_where_the_judge_disagrees(graded):
    frame = pd.read_csv(graded[0])
    for experiment in ("llm_judge_calibration_homework/corkscrew_judge", "llm_judge_calibration_homework/greenhouse_judge"):
        rows = frame[(frame["experiment"] == experiment) & (frame["check"] == "ALL")]
        assert {"FALSE_PASS", "PARSE_FAILURE"} <= set(rows["label"].dropna())
        assert rows["passed"].mean() > 0.75


def test_regrade_names_a_missing_reference_label_file(built, tmp_path, monkeypatch):
    """A data problem is reported by name with exit 1 (no CSV is written), not as a crash."""
    entry = BY_ID["llm_judge_calibration_homework/greenhouse_judge"]
    monkeypatch.setattr(hj, "reference_labels_path", lambda scenario: tmp_path / "missing.csv")
    with pytest.raises(regrade.RegradeError, match="reference labels"):
        regrade.grade_experiment(entry, built[0])


# ---------------------------------------------------------------------------------------------
# scripts/make_homework_labels.py
# ---------------------------------------------------------------------------------------------

def test_the_labels_script_is_byte_stable_checks_itself_and_names_its_exit_codes(tmp_path, capsys):
    first, second = tmp_path / "a", tmp_path / "b"
    assert mhl.main(["--out", str(first)]) == 0 and mhl.main(["--out", str(second)]) == 0
    names = sorted(p.name for p in first.iterdir())
    assert names == ["corkscrew_judge_items.csv", "corkscrew_reference_labels.csv", "greenhouse_judge_items.csv", "greenhouse_reference_labels.csv"]
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes() == (ROOT / "labels" / name).read_bytes()
        assert b"\r" not in (first / name).read_bytes()  # LF line ends, so Windows and Linux write the same bytes
    assert mhl.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "=== Verdict ===" in out and "PASS" in out
    (first / names[0]).write_text("stale\n", encoding="utf-8")
    assert mhl.differences(first) == [names[0]]
    with pytest.raises(SystemExit) as stop:
        mhl.main(["--help"])
    assert stop.value.code == 0
