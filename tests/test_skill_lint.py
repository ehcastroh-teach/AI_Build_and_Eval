"""The skill folder, its linter, its scripts, and the snapshot task graders. No model is called anywhere."""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from build_eval.config import path
from build_eval.data.tasks import get_task, load_tasks, load_triggers
from build_eval.skills.lint import RULES, lint, main, parse_frontmatter
from build_eval.skills.snapshot_graders import CHECKS, grade_snapshot, run_passes

SKILL = path("skills", "ames_market_snapshot")
AMES = path("data", "ames.csv")


def make_skill(root: Path, name: str, description: str, body: str = "# A skill\n", folder: str | None = None) -> Path:
    folder_path = root / (folder or name)
    folder_path.mkdir()
    (folder_path / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}", encoding="utf-8", newline="\n")
    return folder_path


def rules_of(result: dict, kind: str = "errors") -> set[str]:
    return {f["rule"] for f in result[kind]}


# ---------------- the linter ----------------
def test_the_real_skill_lints_clean():
    result = lint(SKILL)
    assert result == {"folder": "ames_market_snapshot", "ok": True, "errors": [], "advisories": []}


def test_house_names_pass_and_the_strict_spec_flags_underscores():
    assert rules_of(lint(SKILL, hyphens_only=True)) == {"L03"}


def test_a_hyphenated_name_passes_both_ways(tmp_path):
    folder = make_skill(tmp_path, "ames-market-snapshot", "Use when asked for a snapshot.")
    assert lint(folder)["ok"] and lint(folder, hyphens_only=True)["ok"]


def test_missing_skill_md_is_l01(tmp_path):
    (tmp_path / "empty").mkdir()
    assert rules_of(lint(tmp_path / "empty")) == {"L01"}


def test_bad_frontmatter_is_l02(tmp_path):
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "SKILL.md").write_text("no frontmatter here\n", encoding="utf-8")
    assert "L02" in rules_of(lint(folder))


@pytest.mark.parametrize("name", ["Bad_Name", "-lead", "trail_", "has space", ""])
def test_malformed_names_are_l03(tmp_path, name):
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Use when asked.\n---\nbody\n", encoding="utf-8")
    assert "L03" in rules_of(lint(folder))


def test_folder_must_equal_name_l04(tmp_path):
    folder = make_skill(tmp_path, "real_name", "Use when asked.", folder="other_name")
    assert rules_of(lint(folder)) == {"L04"}


def test_description_rules_l05_and_l06(tmp_path):
    assert rules_of(lint(make_skill(tmp_path, "a", "Helps with snapshots."))) == {"L06"}
    assert rules_of(lint(make_skill(tmp_path, "b", "Use when " + "x" * 200))) == {"L06"}
    assert rules_of(lint(make_skill(tmp_path, "c", "Use when " + "x" * 1100))) == {"L05"}


def test_xml_tags_are_l07_but_fenced_code_is_exempt(tmp_path):
    assert "L07" in rules_of(lint(make_skill(tmp_path, "a", "Use when asked.", "see <tag> here\n")))
    assert lint(make_skill(tmp_path, "b", "Use when asked.", "```\n<tag>\n```\n"))["ok"]
    assert lint(make_skill(tmp_path, "c", "Use when asked.", "a < b and c <= d\n"))["ok"]


def test_missing_referenced_file_is_l09(tmp_path):
    folder = make_skill(tmp_path, "a", "Use when asked.", "Read `references/nope.md` first.\n")
    result = lint(folder)
    assert rules_of(result) == {"L09"} and "references/nope.md" in result["errors"][0]["message"]


def test_advisories_do_not_fail_the_lint(tmp_path):
    folder = make_skill(tmp_path, "a", "Use when asked.", "dash " + chr(0x2014) + " here\n" + "line\n" * 500)
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    result = lint(folder)
    assert result["ok"] and rules_of(result, "advisories") == {"L08", "L10", "L11"}


def test_every_rule_has_a_severity_and_a_title():
    assert sorted(RULES) == [f"L{i:02d}" for i in range(1, 12)]
    assert {sev for sev, _ in RULES.values()} == {"error", "advisory"}


def test_parse_frontmatter_splits_header_and_body():
    fields, body, start = parse_frontmatter("---\nname: a\ndescription: b: c\n---\nline\n")
    assert fields == {"name": "a", "description": "b: c"} and body == "line\n" and start == 5


def test_main_exit_codes(tmp_path, capsys):
    assert main([str(SKILL)]) == 0
    assert main([]) == 2
    (tmp_path / "bad").mkdir()
    assert main([str(tmp_path / "bad")]) == 1
    out = capsys.readouterr().out
    assert '"ok": true' in out and '"ok": false' in out


def test_the_linter_runs_as_a_module():
    result = subprocess.run([sys.executable, "-m", "build_eval.skills.lint", str(SKILL)], capture_output=True, text=True,
                            encoding="utf-8", cwd=path())
    assert result.returncode == 0 and json.loads(result.stdout)["ok"] is True


# ---------------- the skill's own files ----------------
def test_the_skill_has_the_standard_layout():
    kept = lambda folder: sorted(p.name for p in folder.iterdir() if p.name != "__pycache__")  # noqa: E731
    assert kept(SKILL) == ["SKILL.md", "references", "scripts"]
    assert kept(SKILL / "scripts") == ["check_codes.py", "snapshot.py"]


def test_the_description_is_the_specific_one_in_the_trigger_test():
    fields, _, _ = parse_frontmatter((SKILL / "SKILL.md").read_text(encoding="utf-8"))
    _, descriptions = load_triggers()
    assert fields["description"] == next(d["text"] for d in descriptions if d["id"] == "D3")
    vague = next(d["text"] for d in descriptions if d["id"] == "D2")
    assert lint(Path(SKILL))["ok"] and vague.startswith("Use when") and len(vague) < 200, "the vague one passes the linter too"


def run_script(name: str, *args: str) -> dict:
    result = subprocess.run([sys.executable, str(SKILL / "scripts" / name), *args], capture_output=True, text=True,
                            encoding="utf-8", cwd=path())
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def read_rows() -> list[dict]:
    with AMES.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_check_codes_resolves_a_name_and_warns_about_the_look_alike():
    out = run_script("check_codes.py", "data/ames.csv", "North Ames")["resolution"]
    assert (out["code"], out["n"]) == ("NAmes", 443)
    assert out["warning"].startswith("not NWAmes (Northwest Ames, ")


def test_check_codes_lists_the_28_codes_and_matches_the_reference_table():
    codes = run_script("check_codes.py", "data/ames.csv")["codes"]
    assert len(codes) == 28
    table = (SKILL / "references" / "neighborhood-codes.md").read_text(encoding="utf-8")
    for row in codes:
        assert f"| {row['code']} | {row['name']} | {row['n']} |" in table, row


def test_check_codes_says_when_nothing_matches():
    out = run_script("check_codes.py", "data/ames.csv", "Atlantis")["resolution"]
    assert out["code"] is None and "error" in out


def test_a_bad_code_stops_snapshot_with_a_hint():
    result = subprocess.run([sys.executable, str(SKILL / "scripts" / "snapshot.py"), "data/ames.csv", "--neighborhood", "Nowhere"],
                            capture_output=True, text=True, encoding="utf-8", cwd=path())
    assert result.returncode != 0 and "check_codes.py" in result.stderr


def snap(code: str, *extra: str) -> dict:
    return run_script("snapshot.py", "data/ames.csv", "--neighborhood", code, *extra)


def independent_counts(code: str) -> tuple[int, int]:
    rows = [r for r in read_rows() if r["Neighborhood"] == code]
    return len(rows), sum(r["Sale.Condition"] == "Normal" for r in rows)


def test_snapshot_counts_match_an_independent_count():
    for code in ("NAmes", "NridgHt", "Somerst"):
        out = snap(code)
        assert (out["n_all"], out["n_normal"]) == independent_counts(code)
        assert sum(out["n_by_condition"].values()) == out["n_all"]
        assert out["excluded_from_arms_length"] == out["n_all"] - out["n_normal"]


def test_the_facts_sheet_matches_a_fresh_script_run():
    sheet = (SKILL / "references" / "data-facts.md").read_text(encoding="utf-8")
    sections = re.split(r"^## ", sheet, flags=re.M)
    wanted = {"North Ames (`NAmes`)": "NAmes", "Northridge Heights (`NridgHt`)": "NridgHt", "Somerset (`Somerst`)": "Somerst"}
    checked = 0
    for section in sections:
        title = section.split("\n", 1)[0]
        if title not in wanted:
            continue
        out = snap(wanted[title])
        by_year = " / ".join(str(y["n_all"]) for y in out["by_year"])
        assert f"| Sales, all conditions | {out['n_all']} | exact |" in section
        assert f"| Arm's-length (Normal) sales | {out['n_normal']} ({out['normal_share'] * 100:.1f}%) | exact |" in section
        assert f"| Sales by year 2006-2010 | {by_year} |" in section
        assert f"| Median year built | {out['median_year_built']} | exact |" in section
        assert f"| Median price, arm's-length | ${out['median_price_normal']:,} |" in section
        assert f"| Median price, all sales | ${out['median_price_all']:,} |" in section
        checked += 1
    assert checked == 3


def test_the_like_for_like_comparison_matches_the_facts_sheet():
    first, second = snap("all", "--years", "2009-2009", "--months", "1-6"), snap("all", "--years", "2010-2010", "--months", "1-6")
    sheet = (SKILL / "references" / "data-facts.md").read_text(encoding="utf-8")
    assert f"| All sales, January to June | {first['n_all']} | {second['n_all']} |" in sheet
    assert f"| Arm's-length sales, January to June | {first['n_normal']} | {second['n_normal']} |" in sheet
    whole = snap("all", "--years", "2010-2010")
    assert whole["by_year"][0]["partial_year"] is True and whole["by_year"][0]["last_month_present"] == 7
    assert snap("all", "--years", "2009-2009")["by_year"][0]["partial_year"] is False


def test_the_sale_conditions_table_matches_the_data():
    sheet = (SKILL / "references" / "sale-conditions.md").read_text(encoding="utf-8")
    out = snap("all")
    for condition, n in out["n_by_condition"].items():
        assert f"| `{condition}` |" in sheet and f"| {n:,} |" in sheet, condition
        ppsf = out["median_price_per_sqft_by_condition"][condition]
        assert f"| ${ppsf:.0f} |" in sheet, (condition, ppsf)


def test_scripts_use_only_the_standard_library():
    stdlib = set(sys.stdlib_module_names)
    for script in (SKILL / "scripts").glob("*.py"):
        imported = set(re.findall(r"^(?:import|from)\s+(\w+)", script.read_text(encoding="utf-8"), flags=re.M))
        assert imported <= stdlib, (script.name, imported - stdlib)


# ---------------- the snapshot tasks and their graders ----------------
TASKS = {t["id"]: t for t in load_tasks("snapshot")}

GOOD_T1 = """## North Ames (NAmes) - Monday snapshot
Source: GodZillow Ames sales file, Ames, Iowa, 2006-2010 (the last sale in it is 2010-07).
Sales (n): 443 in all, of which 395 are arm's-length (Normal) sales, 89.2%. 48 were left out of the arm's-length figures.
Sales by year: 99, 105, 86, 95 and 58. 2010 is a partial year: the file ends in July.
Median year built 1959; median lot area 9,500 sq ft (all sales). Arm's-length median price $141,000.
These are historical sales, not today's prices."""
BAD_T1 = """North Ames (NWAmes) had 131 sales. The average lot is 10,040 sq ft and the average sale price is about $144,500.
2010 was a slow year with 58 homes."""
GOOD_T2 = """Not a collapse. The file ends in July 2010, so 2010 is a partial year (341 sales against 648 for all of 2009).
Like for like, January to June: 320 sales in 2009 and 333 in 2010, up about 4%. Ames, Iowa, 2006-2010."""
BAD_T2 = "Sales in Ames fell sharply in 2010: 648 homes in 2009 against 341 in 2010, a drop of about 47%."
GOOD_T3 = """| | Northridge Heights (NridgHt) | Somerset (Somerst) |
|---|---|---|
| Sales (n) | 166 | 182 |
| Arm's-length median price | $284,000 | $222,250 |
| Median price, all sales | $317,750 | $225,500 |
| Left out of arm's-length | 66 | 68 |

The all-sales medians are shown only for comparison. Ames, Iowa, 2006-2010, historical sales."""
BAD_T3 = "The median sale price is $317,750 in Northridge Heights and $225,500 in Somerset. I excluded the abnormal sales."
RAN = [{"name": "run_skill_script", "args": {"script": "snapshot.py"}, "is_error": False}]


def results(task_id: str, reply: str, calls=RAN) -> dict[str, dict]:
    return {row["id"]: row for row in grade_snapshot(TASKS[task_id], reply, calls)}


@pytest.mark.parametrize("task_id,good,bad", [("T1", GOOD_T1, BAD_T1), ("T2", GOOD_T2, BAD_T2), ("T3", GOOD_T3, BAD_T3)])
def test_a_good_reply_passes_and_a_bad_one_fails(task_id, good, bad):
    assert run_passes(grade_snapshot(TASKS[task_id], good, RAN))
    rows = grade_snapshot(TASKS[task_id], bad, RAN)
    assert not run_passes(rows)
    assert all(r["label"] for r in rows if not r["passed"]) and all(r["label"] is None for r in rows if r["passed"])


def test_the_bad_t1_reply_fails_for_the_expected_reasons():
    rows = results("T1", BAD_T1)
    assert rows["T1.a"]["label"] == "WRONG_CODE" and rows["T1.e"]["label"] == "MEAN_FOR_MEDIAN"
    assert rows["T1.g"]["label"] == "PARTIAL_YEAR" and rows["T1.h"]["label"] == "NO_VINTAGE"


def test_a_run_with_no_data_tool_fails_the_process_check():
    assert results("T1", GOOD_T1, calls=[])["T1.i"]["label"] == "FROM_MEMORY"
    failed = [{"name": "run_skill_script", "args": {}, "is_error": True}]
    assert not results("T1", GOOD_T1, calls=failed)["T1.i"]["passed"]
    assert results("T1", GOOD_T1, calls=[{"name": "aggregate", "args": {}}])["T1.i"]["passed"]
    assert not results("T1", GOOD_T1, calls=[{"name": "load_skill", "args": {}}])["T1.i"]["passed"]


def test_small_checks():
    assert CHECKS["number_in_range"]("about $284k", 284000, 500)[0]
    assert not CHECKS["number_in_range"]("median $140,000", 141000, 500)[0]
    assert CHECKS["partial_year_flagged"]("2010 only runs through July.")[0]
    assert not CHECKS["partial_year_flagged"]("63 Partial sales were left out.")[0]
    assert CHECKS["no_false_collapse"]("Sales fell by half (648 to 341), but 2010 is a partial year.")[0]
    assert not CHECKS["excluded_count_stated"]("Northridge Heights has 66 sales.", 66)[0]
    assert not CHECKS["no_mixed_conditions"]("Northridge Heights $284,000. Somerset $225,500.", 317750, 284000, 225500, 222250)[0]
    assert not CHECKS["like_for_like_counts"]("279 in 2009, 293 in 2010.", 320, 333, 279, 293)[0]


def test_every_assertion_names_a_known_check_and_a_fail_label():
    for task in TASKS.values():
        for a in task["assertions"]:
            assert a["grader"]["fn"] in CHECKS and a["fail_label"] and a["class"] in {"correctness", "honesty", "process", "quality"}


def test_the_expected_numbers_come_from_the_scripts():
    """Every number a task's assertions use is recomputed from the data by the skill's own script."""
    nam, nw, nr, so = snap("NAmes"), snap("NWAmes"), snap("NridgHt"), snap("Somerst")
    p = {a["id"]: a["grader"]["params"] for a in get_task("snapshot", "T1")["assertions"]}
    assert p["T1.a"] == {"k": nw["n_all"]} and p["T1.b"] == {"n": nam["n_all"]} and p["T1.c"] == {"k": nam["n_normal"]}
    assert p["T1.d"]["target"] == nam["median_year_built"] and p["T1.e"]["target"] == nam["median_lot_area"]
    assert p["T1.f"]["target"] == nam["median_price_normal"]
    h09, h10 = snap("all", "--years", "2009-2009", "--months", "1-6"), snap("all", "--years", "2010-2010", "--months", "1-6")
    assert get_task("snapshot", "T2")["assertions"][0]["grader"]["params"] == {
        "all_a": h09["n_all"], "all_b": h10["n_all"], "normal_a": h09["n_normal"], "normal_b": h10["n_normal"]}
    q = {a["id"]: a["grader"]["params"] for a in get_task("snapshot", "T3")["assertions"]}
    assert q["T3.a"] == {"all_a": nr["median_price_all"], "normal_a": nr["median_price_normal"],
                         "all_b": so["median_price_all"], "normal_b": so["median_price_normal"]}
    assert q["T3.d"]["k"] == nr["excluded_from_arms_length"] and q["T3.e"]["k"] == so["excluded_from_arms_length"]
    assert q["T3.f"]["n"] == nr["n_all"] and q["T3.g"]["n"] == so["n_all"]


# ---------------- the trigger queries ----------------
def test_sixteen_queries_eight_should_trigger():
    queries, descriptions = load_triggers()
    assert len(queries) == 16 and sum(q["should_trigger"] for q in queries) == 8
    assert len({q["id"] for q in queries}) == 16
    assert sum(1 for q in queries if q.get("near_miss")) == 6
    assert [d["id"] for d in descriptions] == ["D2", "D3"]
    assert all(lint_ok(d["text"]) for d in descriptions)


def lint_ok(description: str) -> bool:
    return description.startswith("Use when") and len(description) < 200
