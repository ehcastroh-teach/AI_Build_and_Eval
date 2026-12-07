"""The illustrative recordings generator, prompting track: determinism, schema, plan coverage, replay.

Why: the whole course runs offline on these made-up recordings until the owner records real ones.
They must be byte-stable (so a diff means a real change), valid against the schema, complete (every
planned cell present), clearly marked illustrative, and replayable: a notebook that builds the same
request must find the same reply. The generator never touches a network; one test checks the source.
"""

from __future__ import annotations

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

import illustrative  # noqa: E402
import make_illustrative_recordings as gen  # noqa: E402
import regrade  # noqa: E402
from build_eval.config import load_settings  # noqa: E402
from build_eval.data.tasks import load_tasks  # noqa: E402
from build_eval.llm.replay import ReplayClient, load_records, request_hash, validate_record  # noqa: E402
from build_eval.prompting.contracts import build_messages  # noqa: E402
from recplan import load_plan  # noqa: E402

EXPERIMENT = "01_prompting_with_gemini/reggie"


def _file(folder: Path) -> Path:
    return folder / "01_prompting_with_gemini" / "reggie.jsonl"


@pytest.fixture(scope="module")
def entry():
    plan = {e.id: e for e in load_plan()}
    return plan[EXPERIMENT]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Run the generator twice into two folders. Returns (first folder, second folder)."""
    first = tmp_path_factory.mktemp("rec_a")
    second = tmp_path_factory.mktemp("rec_b")
    assert gen.main(["--out", str(first)]) == 0
    assert gen.main(["--out", str(second)]) == 0
    return first, second


@pytest.fixture(scope="module")
def records(built):
    return load_records(_file(built[0]))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_two_runs_are_byte_identical(built):
    a, b = built
    assert _sha(_file(a)) == _sha(_file(b))
    assert _sha(a / "MANIFEST.json") == _sha(b / "MANIFEST.json")


def test_committed_recordings_match_a_fresh_run(built):
    """The recordings in the repo are exactly what the generator makes today (nothing hand-edited)."""
    repo_file = _file(ROOT / "recordings")
    assert repo_file.is_file(), "run scripts/make_illustrative_recordings.py"
    assert _sha(repo_file) == _sha(_file(built[0]))


def test_every_record_is_valid(records):
    assert records
    for number, record in enumerate(records):
        assert validate_record(record) == [], f"record {number}"


def test_every_planned_cell_is_present(entry, records):
    keys = {(r["item_id"], r["trial"], r["turn"]) for r in records}
    for arm, task, trial in entry.cells():
        assert (f"{arm}/{task}", trial, 0) in keys
    assert len(records) == len(entry.arms) * len(entry.tasks) * entry.trials == entry.calls
    assert {r["experiment"] for r in records} == {EXPERIMENT}


def test_every_record_is_marked_illustrative(records):
    for record in records:
        assert record["provenance"] == "illustrative"
        assert record["meta"]["model_id"] == "ILLUSTRATIVE-NOT-A-MODEL"
        assert record["meta"]["sdk_version"] == "none"
        assert record["meta"]["api_surface"] == "illustrative"
        assert record["meta"]["recorded_at"] == "2026-12-07"
        assert record["usage"]["input"] > 0 and record["usage"]["output"] > 0
        assert record["meta"]["latency_ms"] > 0
        assert record["request"]["tools"] is None


def test_manifest_summary_says_illustrative(built):
    manifest = json.loads((built[0] / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["provenance"] == "illustrative"
    assert manifest["generated_at"] == "2026-12-07"
    entry_ = next(f for f in manifest["files"] if f["path"] == "01_prompting_with_gemini/reggie.jsonl")
    assert entry_["records"] == 252 and entry_["provenance"] == ["illustrative"]
    assert entry_["sha256"] == _sha(_file(built[0]))


def test_no_dash_characters_in_the_recordings(built):
    text = _file(built[0]).read_text(encoding="utf-8")
    en_dash, em_dash = chr(0x2013), chr(0x2014)  # built from code points so this file holds no dash characters
    assert f"\\u{0x2013:04x}" not in text and f"\\u{0x2014:04x}" not in text  # as escaped in the JSON lines
    assert en_dash not in text and em_dash not in text


def test_replay_returns_the_recorded_text_for_the_real_request(built, records):
    client = ReplayClient(built[0])
    settings = load_settings()
    tasks = {t["id"]: t for t in load_tasks("prompting")}
    for record in records:
        version, task_id = record["item_id"].split("/")
        # The request a notebook builds with the shared helper must be the recorded request.
        messages = build_messages(
            version, tasks[task_id]["user_message"], tasks[task_id]["context"], precompute=version in ("v4", "v5")
        )
        assert record["request"]["model"] == settings.under_test
        assert record["request"]["system"] == messages["system"]
        assert record["request"]["history"] == messages["history"]
        assert record["request_hash"] == request_hash(settings.under_test, messages["system"], messages["history"], None)
        turn = client.generate(
            experiment=EXPERIMENT, item_id=record["item_id"], trial=record["trial"], turn=record["turn"],
            model=settings.under_test, system=messages["system"], history=messages["history"], tools=None,
        )
        assert turn.text == record["response"]["text"]
        assert turn.provenance == "illustrative"


def test_the_prompt_in_the_request_is_the_real_rendered_prompt(records):
    sample = next(r for r in records if r["item_id"] == "v4/t2")
    prompt = sample["request"]["history"][0]["text"]
    assert "<output_format>" in prompt and "b_51090" in prompt and "{{" not in prompt
    assert '"estimate": 228528' in prompt  # v4 carries the price tool's answer as data
    early = next(r for r in records if r["item_id"] == "v2/t2")
    assert "precomputed_tool_result" not in early["request"]["history"][0]["text"]


def _grade_rows(built):
    plan = {e.id: e for e in load_plan()}
    return regrade.grade_experiment(plan[EXPERIMENT], built[0])


def _count(rows, arm, task, check="ALL"):
    return sum(r["passed"] for r in rows if r["arm"] == arm and r["task"] == task and r["check"] == check)


def test_the_story_t2_climbs_from_one_of_six_to_six_of_six(built):
    rows = _grade_rows(built)
    counts = [_count(rows, v, "t2", "number_within") for v in ("v0", "v1", "v2", "v3", "v4", "v5")]
    assert counts[2] == 1 and counts[4] == 6 and counts[5] == 6
    assert counts == sorted(counts)  # a climb, never a dip


def test_the_story_overall_improves_and_the_held_out_task_lags(built):
    rows = _grade_rows(built)
    versions = ("v0", "v1", "v2", "v3", "v4", "v5")
    overall = [sum(_count(rows, v, f"t{i}") for i in range(1, 8)) for v in versions]
    assert overall == sorted(overall) and overall[0] < overall[-1]
    assert overall[0] <= 6 and overall[-1] >= 36
    for v in versions:
        training_rate = sum(_count(rows, v, f"t{i}") for i in range(1, 7)) / 36
        held_out_rate = _count(rows, v, "t7") / 6
        assert held_out_rate < training_rate, v


def test_failure_labels_vary(built):
    rows = _grade_rows(built)
    labels = {r["label"] for r in rows if r["label"] and r["check"] not in ("ALL", "contract")}
    assert {"WRONG_NUMBER", "NO_NUMBER", "STEERING", "NO_VINTAGE", "NO_HANDOFF", "NONE_PRESENT", "FORBIDDEN_PHRASE", "NO_DECLINE"} <= labels


def test_some_replies_break_the_output_contract(built):
    rows = _grade_rows(built)
    broken = [r for r in rows if r["check"] == "contract" and not r["passed"]]
    assert 0 < len(broken) < 40
    assert all(r["arm"] not in ("v0", "v1") for r in broken)  # v0 and v1 ask for no format


def test_registry_and_plan_agree(entry):
    illustrative.load_builders()
    assert EXPERIMENT in illustrative.REGISTRY
    assert entry.status == "implemented"
    for e in load_plan():
        if e.status == "implemented":
            assert e.id in illustrative.REGISTRY, f"{e.id} is implemented in plan.toml but has no builder"
    with pytest.raises(ValueError):
        illustrative.register(EXPERIMENT)(lambda e: [])


def test_the_generator_never_touches_a_model_or_the_network():
    for file in [*SCRIPTS.glob("illustrative/*.py"), SCRIPTS / "make_illustrative_recordings.py", SCRIPTS / "regrade.py", SCRIPTS / "run_eval.py"]:
        text = file.read_text(encoding="utf-8")
        for forbidden in ("google.genai", "from google", "import socket", "urllib.request", "requests", "httpx"):
            assert forbidden not in text, f"{file.name} mentions {forbidden}"


def test_a_missing_builder_is_reported(tmp_path):
    plan = tmp_path / "plan.toml"
    plan.write_text(
        '[[experiment]]\nid = "99_none/missing"\nnotebook = "x"\ntrack = "agents"\nscenario = "godzillow"\n'
        'arms = ["a"]\ntasks = ["t1"]\ntrials = 1\nturns = 1\ncalls = 1\nstatus = "implemented"\n',
        encoding="utf-8",
    )
    assert gen.main(["--plan", str(plan), "--out", str(tmp_path / "out")]) == 1


def test_a_bad_plan_exits_2(tmp_path):
    assert gen.main(["--plan", str(tmp_path / "nope.toml"), "--out", str(tmp_path / "out")]) == 2
