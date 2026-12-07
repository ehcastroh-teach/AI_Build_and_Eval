"""The pipeline end to end: it runs from a clean state, writes a self-contained dashboard, and the trace shows the hooks."""
from __future__ import annotations

import json
import re

from conftest import E2E

from build_eval.skills.lint import lint

ALLOWED_URLS = {
    "http://www.w3.org/2000/svg",                 # the SVG namespace name, never fetched
    "https://jse.amstat.org/v19n3/decock.pdf",    # documentation link in the footer (a plain <a href>)
}


def test_every_output_is_written_fresh(pipeline_out):
    for name in ("dashboard.html", "run.json", "evals.json", "bundle.json", "monday_dashboard.jsonl"):
        text = (pipeline_out / name).read_text(encoding="utf-8")
        assert "STALE" not in text, f"{name} still holds the stale text: the run did not start clean"
    assert len((pipeline_out / "monday_dashboard.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_dashboard_is_self_contained(outputs):
    html = outputs["html"]
    assert "__DASHBOARD_DATA__" not in html and "__DASHBOARD_TITLE__" not in html
    lowered = html.lower()
    assert "<script src" not in lowered and "<link" not in lowered and "@import" not in lowered
    for api in ("fetch(", "xmlhttprequest", "websocket", "new worker", "importscripts", "import("):
        assert api not in lowered, f"the page must not load anything at run time ({api})"
    assert not re.search(r"url\(\s*['\"]?https?:", lowered), "no CSS url() to the network"
    urls = set(re.findall(r"https?://[^\s\"'<>)]+", html))
    assert urls <= ALLOWED_URLS, f"unexpected external references: {sorted(urls - ALLOWED_URLS)}"
    assert re.findall(r"href=\"(https?://[^\"]+)\"", html) == [], "links are built only from the allow-list"


def test_dashboard_embeds_valid_data_and_marks_the_recording(outputs):
    html = outputs["html"]
    match = re.search(r'<script id="dashboard-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    data = json.loads(match.group(1))
    assert set(data) == {"bundle", "run", "evals"}
    assert data["run"]["meta"]["illustrative"] is True
    assert data["run"]["meta"]["note"] == "Model turns replayed from an illustrative recording, not a measured run."
    assert "ILLUSTRATIVE-NOT-A-MODEL" in data["run"]["meta"]["model_ids"]
    assert "Illustrative recording." in html  # the visible banner


def test_the_trace_shows_a_hook_block_and_a_recovery(outputs):
    trace = outputs["trace"]
    blocks = [e for e in trace["events"] if e["blocked"]]
    assert [(e["hook"], e["point"]) for e in blocks] == [("skill_script_allowlist", "before_tool_call")]
    assert "'..'" in blocks[0]["reason"]
    blocked = trace["blocked_calls"]
    assert len(blocked) == 1 and any(".." in a for a in blocked[0]["args"]["args"])
    later = [c for c in trace["tool_calls"] if c["turn"] > blocked[0]["turn"] and c["name"] == "run_skill_script"
             and c["args"]["script"] == blocked[0]["args"]["script"] and not c["is_error"]]
    assert later, "the agent must retry the blocked script call and succeed"
    privacy = [e for e in trace["events"] if e["hook"] == "privacy_guard"]
    assert len(privacy) == trace["n_model_calls"] and not any(e["blocked"] for e in privacy)
    assert trace["ended"] == "answer"


def test_progressive_disclosure_order(outputs):
    names = [c["name"] for c in outputs["trace"]["tool_calls"]]
    assert names[0] == "load_skill", "the skill body is loaded before anything else"
    assert "read_skill_file" in names and names.count("run_skill_script") == 2
    system = outputs["run"]["system_prompt"]
    assert "ames_market_dashboard" in system and "## Procedure" not in system, "only the description is in the prompt"


def test_the_planted_mistake_is_caught_and_nothing_else_fails(outputs):
    evals, run = outputs["evals"], outputs["run"]
    failed = [g["grader"].split(".")[-1] for g in evals["graders"] if not g["passed"]]
    assert failed == ["no_mixed_conditions"]
    bad = [c for c in run["claims"] if c["verdict"] != "verified"]
    assert len(bad) == 1 and bad[0]["metric"] == "median_price" and bad[0]["basis"] == "normal"
    hood = next(h for h in outputs["bundle"]["summary"]["neighborhoods"] if h["code"] == bad[0]["hood"])
    assert bad[0]["stated"] == hood["median_price_all"] != hood["median_price_normal"] == bad[0]["actual"]
    assert evals["passed"] is False and evals["verdict"].startswith("hold")
    assert evals["claims"]["k"] == evals["claims"]["n"] - 1


def test_committed_sample_output_is_up_to_date(pipeline_out):
    """end_to_end/out/ is committed so students can open it without running anything. It must match a fresh run."""
    for name in ("dashboard.html", "run.json", "evals.json", "bundle.json", "monday_dashboard.jsonl"):
        committed = (E2E / "out" / name).read_bytes()
        assert committed == (pipeline_out / name).read_bytes(), (
            f"out/{name} is stale. Fix: uv run python end_to_end/run.py, then commit end_to_end/out/")


def test_skill_passes_the_repo_linter():
    result = lint(E2E / "skills" / "ames_market_dashboard")
    assert result["ok"], result["errors"]
    assert not result["advisories"], result["advisories"]
