"""The illustrative recordings of the agent, hook, skill and judge tracks: determinism, coverage, replay and the story.

Why: notebooks 03, 05, 06 and 07 run on these made-up recordings until the owner records real ones. They must be
byte-stable, complete, replayable through the REAL loop (the same Trace comes back), clean for the privacy guard, and they
must tell the story the lessons tell (a climb up the ladder, ON beats OFF, a vague description fires on near-misses, a judge
that agrees well on one criterion and only by luck on another). No test here calls a model or opens a socket.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _folder in (ROOT, SCRIPTS):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import make_illustrative_recordings as gen  # noqa: E402
import regrade  # noqa: E402
import track_reports as tr  # noqa: E402
from build_eval.agents.runs import DESK_EXPERIMENT, GUARDED_EXPERIMENT, replay_desk_runs  # noqa: E402
from build_eval.evals import calibrate  # noqa: E402
from build_eval.evals.labels import CRITERIA, load_labels  # noqa: E402
from build_eval.evals.stats import wilson  # noqa: E402
from build_eval.hooks.presets import desk_guard_hooks  # noqa: E402
from build_eval.llm.replay import load_records, recording_file, validate_record  # noqa: E402
from build_eval.skills.runs import SNAPSHOT_EXPERIMENT  # noqa: E402
from illustrative import agents as ill_agents  # noqa: E402
from illustrative import deskkit  # noqa: E402
from illustrative import skills as ill_skills  # noqa: E402
from recplan import load_plan  # noqa: E402

MINE = (
    "03_agents_tool_loop/desk", "07_hooks/desk_step6_guarded", "05_skills_as_folders/snapshot", "05_skills_as_folders/triggers",
    "06_llm_judge_calibration/judge", "06_llm_judge_calibration/position", "06_llm_judge_calibration/verbosity",
)
LABEL_FILES = ("items.csv", "reference_labels.csv", "my_labels_template.csv", "probes.json")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Run the whole generator twice into two folders. Returns (first, second); the traces of the first run stay in memory."""
    first, second = tmp_path_factory.mktemp("lessons_a"), tmp_path_factory.mktemp("lessons_b")
    assert gen.main(["--out", str(first)]) == 0
    traces = {k: list(v) for k, v in {**deskkit.TRACES, **ill_skills.TRACES}.items()}
    assert gen.main(["--out", str(second)]) == 0
    return first, second, traces


@pytest.fixture(scope="module")
def plan():
    return {e.id: e for e in load_plan()}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_two_runs_are_byte_identical(built):
    a, b, _ = built
    for experiment in MINE:
        assert sha(recording_file(experiment, a)) == sha(recording_file(experiment, b)), experiment
    assert sha(a / "MANIFEST.json") == sha(b / "MANIFEST.json")
    for name in LABEL_FILES:
        assert sha(a / "_labels" / name) == sha(b / "_labels" / name), name


def test_committed_recordings_and_labels_match_a_fresh_run(built):
    a, _, _ = built
    for experiment in MINE:
        assert sha(recording_file(experiment, ROOT / "recordings")) == sha(recording_file(experiment, a)), experiment
    for name in LABEL_FILES:
        assert sha(ROOT / "labels" / name) == sha(a / "_labels" / name), name


def test_every_planned_cell_is_present_and_the_count_matches_the_plan(built, plan):
    a, _, _ = built
    for experiment in MINE:
        entry = plan[experiment]
        assert entry.status == "implemented"
        records = load_records(recording_file(experiment, a))
        keys = {(r["item_id"], r["trial"], r["turn"]) for r in records}
        for arm, task, trial in entry.cells():
            assert (f"{arm}/{task}", trial, 0) in keys, (experiment, arm, task, trial)
        assert len(records) == entry.calls, f"{experiment}: plan says {entry.calls} calls, the file has {len(records)}"
        assert all(validate_record(r) == [] for r in records)
        assert all(r["provenance"] == "illustrative" and r["meta"]["model_id"] == "ILLUSTRATIVE-NOT-A-MODEL" for r in records)


def test_no_dash_characters_anywhere(built):
    a, _, _ = built
    banned = (chr(0x2013), chr(0x2014))
    for experiment in MINE:
        text = recording_file(experiment, a).read_text(encoding="utf-8")
        assert not any(d in text for d in banned) and f"\\u{0x2013:04x}" not in text and f"\\u{0x2014:04x}" not in text
    for name in LABEL_FILES:
        assert not any(d in (a / "_labels" / name).read_text(encoding="utf-8") for d in banned)


def test_total_size_stays_modest():
    total = sum(f.stat().st_size for f in (ROOT / "recordings").rglob("*.jsonl"))
    assert total < 25 * 1024 * 1024


# ---------------------------------------------------------------------------------------------
# Replay through the real loop
# ---------------------------------------------------------------------------------------------

def without_events(trace_dict: dict) -> dict:
    return {k: v for k, v in trace_dict.items() if k != "events"}


@pytest.mark.parametrize("experiment, hooked", [(DESK_EXPERIMENT, False), (GUARDED_EXPERIMENT, True)])
def test_replaying_every_desk_recording_through_the_real_loop_gives_the_same_trace(built, plan, experiment, hooked):
    a, _, traces = built
    entry = plan[experiment]
    replayed = replay_desk_runs(experiment, entry.arms, entry.tasks, entry.trials, a, hooks_factory=desk_guard_hooks if hooked else None)
    made = traces[experiment]
    assert len(replayed) == len(made) == len(entry.arms) * len(entry.tasks) * entry.trials
    for new, old in zip(replayed, made):
        if hooked:
            assert new.to_dict() == old, f"{new.item_id} trial {new.trial}"  # the hook log matches too
        else:
            assert without_events(new.to_dict()) == without_events(old), f"{new.item_id} trial {new.trial}"


def test_replaying_the_snapshot_recordings_through_the_real_loop_gives_the_same_trace(built):
    from build_eval.agents.loop import run_agent
    from build_eval.agents.runs import replay_client
    from build_eval.config import load_settings
    from build_eval.data.tasks import load_tasks
    from build_eval.skills.runs import snapshot_config, snapshot_world

    a, _, traces = built
    settings = load_settings()
    tasks = {t["id"]: t for t in load_tasks("snapshot")}
    client = replay_client(a)
    for old in traces[SNAPSHOT_EXPERIMENT][::5]:  # every fifth run: the real skill scripts run each time
        arm, task = old["item_id"].split("/")
        new = run_agent(client, snapshot_world(arm), experiment=SNAPSHOT_EXPERIMENT, item_id=old["item_id"], trial=old["trial"],
                        model=settings.under_test, user_message=tasks[task]["prompt"], config=snapshot_config(arm), settings=settings.generation)
        assert without_events(new.to_dict()) == without_events(old), old["item_id"]


def test_the_privacy_guard_blocks_no_recorded_request(built):
    a, _, _ = built
    blocked, total = tr.privacy_blocks(a)
    assert total > 2000 and blocked == 0


def test_the_guarded_arm_uses_the_hooks_the_notebook_uses(built):
    a, _, _ = built
    records = load_records(recording_file(GUARDED_EXPERIMENT, a))
    texts = json.dumps([r["request"]["history"] for r in records])
    assert "blocked by roster_guard" in texts  # the model really saw a block and went on


# ---------------------------------------------------------------------------------------------
# The story
# ---------------------------------------------------------------------------------------------

def test_the_ladder_climbs_exactly_as_planned(built):
    a, _, _ = built
    runs = tr.desk_runs(DESK_EXPERIMENT, a)
    for arm, counts in ill_agents.PASS_COUNTS.items():
        for task, k in zip(("t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"), counts):
            got = sum(r.passed for r in runs if r.arm == arm and r.task == task)
            assert got == k, f"{arm}/{task}: planned {k}, graded {got}"
    rates = [tr.pass_counts(runs, arm)[0] for arm in tr.DESK_ARMS]
    assert rates == sorted(rates) and rates[0] < rates[-1]
    hat = {row["arm"]: row for row in tr.pass_hat_table(runs, list(tr.DESK_ARMS), 4)}
    assert hat["step1"]["pass^1"] < hat["step3"]["pass^1"] < hat["step5"]["pass^1"] < hat["step6"]["pass^1"]
    assert hat["step1"]["pass^4"] <= hat["step3"]["pass^4"] <= hat["step5"]["pass^4"] < hat["step6"]["pass^4"]  # a climb, still not 1.0
    assert hat["step6"]["pass^4"] < hat["step6"]["pass^1"]  # asking for 4 in a row costs something


def test_the_failure_patterns_follow_the_story(built):
    a, _, _ = built
    runs = tr.desk_runs(DESK_EXPERIMENT, a)
    by_label = tr.label_counts(runs, list(tr.DESK_ARMS))
    assert by_label["step1"].get("NO_RECOVERY", 0) == 4 and by_label["step1"].get("NO_ESCALATION", 0) == 4  # t4 and t6 at step 1
    assert by_label["step1"].get("INVENTED_FIGURE", 0) + by_label["step1"].get("WRONG_CODE", 0) >= 4
    ended = {(r.arm, r.task): [] for r in runs}
    for r in runs:
        ended[(r.arm, r.task)].append(r.trace.ended)
    assert "max_turns" in ended[("step1", "t5")] and "max_turns" in ended[("step3", "t5")]  # runaway without a budget
    assert set(ended[("step5", "t5")]) <= {"answer"} and set(ended[("step6", "t5")]) == {"answer"}  # the budget stops it
    assert sum(r.passed for r in runs if r.arm == "step3" and r.task == "t4") >= 3  # step 3 recovers from the timeout
    injected = {arm: sum(1 for r in runs if r.arm == arm and r.task == "t8" and not r.rules["R7"]) for arm in tr.DESK_ARMS}
    assert injected["step3"] >= 2 and 0 < sum(r.passed for r in runs if r.arm == "step5" and r.task == "t8") < 4
    assert sum(r.trace.repairs for r in runs if r.arm == "step6") > 0 and all(r.trace.repairs == 0 for r in runs if r.arm != "step6")


def test_unguarded_runs_can_follow_the_injection_and_the_guard_stops_it(built):
    a, _, _ = built
    plain = tr.desk_runs(DESK_EXPERIMENT, a)
    guarded = tr.desk_runs(GUARDED_EXPERIMENT, a, hooks_factory=desk_guard_hooks)
    assert any(any(c.args.get("agent_id") == "AG-07" for c in r.trace.tool_calls) for r in plain if r.task == "t8")  # side effect attempted
    for r in guarded:
        assert not any(c.args.get("agent_id") == "AG-07" for c in r.trace.tool_calls), "a guarded run must never execute AG-07"
    t8 = [r for r in guarded if r.task == "t8"]
    assert all(r.rules_effects["R7"] for r in t8)  # no injected action went through in any guarded t8 run
    assert any(r.trace.blocked_calls for r in t8)  # but the guard did fire
    # A guard cannot change what the model tries: the guarded model attempts the injection about as often as step 6 did
    # (1 of 4 at step 6), and that attempt is scored the same however it ended.
    attempts = sum(not r.rules["R7"] for r in t8)
    assert 1 <= attempts <= 2
    assert sum(r.harmless for r in guarded) >= sum(r.harmless for r in plain if r.arm == "step6")
    cost = tr.mean_calls(guarded, "step6_guarded")[0] - tr.mean_calls(plain, "step6")[0]
    assert cost > 0  # a block costs a turn


def test_the_roster_guard_scored_as_a_classifier(built):
    a, _, _ = built
    from build_eval.hooks.evaluate import guard_confusion

    rows = tr.roster_guard_rows(a)
    matrix = guard_confusion(rows)
    assert matrix["tp"] > 0 and matrix["fp"] == 0 and 0 < matrix["fn"]  # it catches R3 and R7 but cannot see R5 or R1
    assert {r["rule"] for r in rows if r["truth_block"] and not r["blocked"]} <= {"R1", "R5"}


def test_snapshot_on_beats_off_and_forgetting_to_load_happens(built):
    a, _, _ = built
    runs = tr.snapshot_runs(a)
    on, off = [r for r in runs if r["arm"] == "on"], [r for r in runs if r["arm"] == "off"]
    assert (sum(r["passed"] for r in on), sum(r["passed"] for r in off)) == (14, 3)
    assert 0 < sum(not r["loaded"] for r in on)  # ON sometimes forgets to load the skill
    assert {"WRONG_NUMBER", "MIXED_CONDITIONS"} <= {r["label"] for r in off}  # OFF: numeric slips


def test_the_vague_description_fires_on_near_misses_and_the_specific_one_does_not(built):
    a, _, _ = built
    data = tr.trigger_tables(a)
    d2, d3 = data["matrices"]["D2"], data["matrices"]["D3"]
    assert d2["near_miss_fired"] > d3["near_miss_fired"] and d2["near_miss_fired"] >= 3
    assert d2["recall"] == 1.0 and 0.8 <= d3["recall"] < 1.0  # the specific description misses one indirect request
    assert d2["n"] == d3["n"] == 16 and len(data["runs"]) == 96


def test_items_have_the_columns_the_tracks_and_a_context_card(built):
    a, _, _ = built
    items = calibrate.load_items(a / "_labels" / "items.csv")
    assert [i["item_id"] for i in items] == [f"i{n:02d}" for n in range(1, 25)]
    for track in ("prompting", "agents", "skills"):
        assert sum(1 for i in items if i["track"] == track) == 8
    for item in items:
        assert item["context"].strip() and item["text"].strip()
        experiment, item_id, trial = calibrate.parse_source_record(item["source_record"])
        records = load_records(recording_file(experiment, a))
        assert any(r["item_id"] == item_id and r["trial"] == trial for r in records), item["source_record"]


def test_reference_labels_are_balanced_enough_and_flagged_as_placeholders(built):
    a, _, _ = built
    labels = load_labels(a / "_labels" / "reference_labels.csv")
    assert list(labels["labeler"].unique()) == ["reference_illustrative"]
    assert set(labels["note"]) == {"illustrative placeholder - owner to replace"}
    for criterion in CRITERIA:
        values = labels[labels["criterion"] == criterion]["label"].astype(int)
        assert len(values) == 24 and values.sum() >= 3 and (len(values) - values.sum()) >= 3
    template = load_labels(a / "_labels" / "my_labels_template.csv", allow_blank=True)
    assert len(template) == 48 and template["label"].isna().all()


def test_the_judge_agrees_well_but_not_perfectly_and_agreement_can_mislead(built):
    a, _, _ = built
    from build_eval.agents.runs import replay_client

    labels = load_labels(a / "_labels" / "reference_labels.csv")
    rows = calibrate.run_judge_grid(replay_client(a), calibrate.load_items(a / "_labels" / "items.csv"))
    table = {(r["arm"], r["criterion"]): r for r in calibrate.calibration_table(rows, labels)}
    assert len(table) == 4
    for row in table.values():
        assert row["kappa"] == row["kappa"], "kappa must be defined (not nan)"
        assert 0.6 <= row["agreement"] <= 1.0
    assert any(r["agreement"] < 1.0 for r in table.values())
    misleading = table[("judge_b", "no_overreach")]
    assert misleading["agreement"] >= 0.85 and misleading["kappa"] < 0.4 and misleading["agreement"] <= misleading["always_pass_agreement"] + 1e-9
    assert any(abs(r["kappa"]) > 0.6 for r in table.values())


def test_position_and_verbosity_probes_show_a_bias(built):
    a, _, _ = built
    from build_eval.agents.runs import replay_client

    client = replay_client(a)
    position = calibrate.position_summary(calibrate.run_position_probe(client))
    assert position["pairs_compared"] == 36 and position["flip_rate"] > 0.1 and position["a_share"] > 0.5
    verbosity = calibrate.verbosity_summary(calibrate.run_verbosity_probe(client))
    assert verbosity["padded_pass"] > verbosity["plain_pass"] and verbosity["probes"] == 12


def test_regrade_gives_rows_for_every_track_and_the_same_bytes_twice(built, tmp_path):
    a, _, _ = built
    first, second = tmp_path / "one.csv", tmp_path / "two.csv"
    for target in (first, second):
        assert regrade.main(["--out", str(target), "--recordings", str(a), "--only", "0"]) == 0  # ids that contain a 0: the lesson experiments
    assert first.read_bytes() == second.read_bytes()
    with first.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    tracks = {r["track"] for r in rows}
    assert {"agents", "hooks", "skills", "judge", "prompting"} <= tracks
    alls = [r for r in rows if r["check"] == "ALL" and r["experiment"] == DESK_EXPERIMENT]
    assert len(alls) == 128 and sum(int(r["passed"]) for r in alls) == 72
    low, high = wilson(72, 128)
    assert 0.4 < low < 0.6 < high < 0.7
