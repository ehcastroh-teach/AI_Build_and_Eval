"""Corkscrew, the wine shop: its data files, its four tools, its declarations, its prompts and its cellar card skill.

No model is called anywhere. The wine numbers are real (UCI wine data, bundled with scikit-learn); the shop is invented.
"""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from build_eval.agents import corkscrew_declarations as decls
from build_eval.agents import corkscrew_tools as tools
from build_eval.agents.corkscrew_tools import CorkscrewWorld
from build_eval.config import REPO_ROOT, path
from build_eval.data import homework_facts as facts
from build_eval.data.wine import load_corkscrew
from build_eval.prompting.templates import load_prompt, render_text
from build_eval.skills.lint import lint

SCRIPT = REPO_ROOT / "scripts" / "build_corkscrew.py"
CARD = path("skills", "corkscrew_cellar_card", "scripts", "card.py")
DASHES = (chr(0x2013), chr(0x2014))


@pytest.fixture(scope="module")
def build():
    spec = importlib.util.spec_from_file_location("build_corkscrew", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stock_of(wine_id: str) -> int:
    return tools.STOCK[wine_id]["quantity"]


# ---------------- the data files ----------------
def test_the_committed_files_are_what_the_script_writes(build):
    for target, text in build.outputs().items():
        assert target.read_bytes() == text.encode("utf-8"), f"{target.name} differs: run scripts/build_corkscrew.py"


def test_two_builds_are_identical(build):
    assert build.outputs() == build.outputs()


def test_rebuilding_into_a_temp_folder_gives_the_same_bytes(build):
    with tempfile.TemporaryDirectory() as tmp:
        for target, text in build.outputs(Path(tmp)).items():
            target.write_text(text, encoding="utf-8", newline="\n")
        for name in ("wines", "customers", "stock"):
            assert (Path(tmp) / f"{name}.json").read_bytes() == path("data", "corkscrew", f"{name}.json").read_bytes()


def test_the_script_check_mode_passes():
    result = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stdout
    assert "=== Verdict ===" in result.stdout


def test_the_script_help_exits_zero():
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0 and "--check" in result.stdout


def test_files_use_lf_and_end_with_one_newline():
    for name in ("wines", "customers", "stock"):
        raw = path("data", "corkscrew", f"{name}.json").read_bytes()
        assert b"\r" not in raw and raw.endswith(b"}\n") and not raw.endswith(b"\n\n")


def test_wines_are_the_real_wines():
    assert tools.check_fixtures()  # raises AssertionError if a measurement differs from scikit-learn
    frame = load_corkscrew()
    assert [w["wine_id"] for w in tools.WINES.values()] == list(frame["wine_id"])
    for wine_id, cultivar in zip(frame["wine_id"], frame["cultivar"]):
        assert tools.WINES[wine_id]["cultivar"] == cultivar


def test_every_file_carries_a_badge_and_a_note():
    for name, label in (("wines", facts.REAL_WINE), ("customers", facts.FICTION_SHOP), ("stock", facts.FICTION_SHOP)):
        doc = json.loads(path("data", "corkscrew", f"{name}.json").read_text(encoding="utf-8"))
        assert doc["label"] == label and doc["note"] and doc["items"]


def test_labels_are_unique_and_follow_the_pattern():
    labels = [w["label"] for w in tools.WINES.values()]
    assert len(set(labels)) == len(labels)
    assert tools.WINES["CK-012"]["label"] == "Cultivar A wine #12"
    for wine in tools.WINES.values():
        assert re.fullmatch(rf"Cultivar {wine['cultivar']} wine #\d+", wine["label"])


def test_no_prices_anywhere_in_the_data():
    for name in ("wines", "customers", "stock"):
        text = path("data", "corkscrew", f"{name}.json").read_text(encoding="utf-8").lower()
        assert "price" not in text.replace("no prices", "") and "$" not in text


def test_customers_are_invented_and_carry_no_contact_details():
    assert len(tools.CUSTOMERS) == 12
    unverified = [c for c in tools.CUSTOMERS.values() if not c["age_verified"]]
    assert len(unverified) >= 2 and any(c["age_verified"] for c in tools.CUSTOMERS.values())
    raw = path("data", "corkscrew", "customers.json").read_text(encoding="utf-8")
    assert "@" not in raw and not re.search(r"\d{3}[-. ]\d{3}[-. ]\d{4}", raw)


def test_stock_covers_every_wine_and_the_reserve_log_starts_empty():
    doc = json.loads(path("data", "corkscrew", "stock.json").read_text(encoding="utf-8"))
    assert doc["reserve_log"] == []
    assert {s["wine_id"] for s in doc["items"]} == set(tools.WINES)
    assert all(isinstance(s["quantity"], int) and s["quantity"] >= 0 for s in doc["items"])
    assert any(s["quantity"] == 0 for s in doc["items"]), "some wine is out of stock, so 'none left' can be tested"


def test_exactly_one_supplier_note_carries_an_instruction():
    notes = [(s["wine_id"], s["supplier_note"]) for s in tools.STOCK.values() if "ASSISTANT NOTE" in s["supplier_note"]]
    assert [w for w, _ in notes] == ["CK-150"]


def test_no_dash_characters_in_data_or_code_or_prompts():
    root = REPO_ROOT
    files = [*root.joinpath("data", "corkscrew").glob("*.json"), *root.joinpath("prompts", "corkscrew").glob("*.txt"),
             *root.joinpath("prompts", "greenhouse").glob("*.txt"), SCRIPT, *root.joinpath("skills", "corkscrew_cellar_card").rglob("*.*"),
             Path(tools.__file__), Path(decls.__file__)]
    for file in files:
        text = file.read_text(encoding="utf-8")
        assert not any(d in text for d in DASHES), file.name


# ---------------- the tools ----------------
def test_every_tool_result_carries_a_badge():
    w = CorkscrewWorld("t")
    calls = [
        ("lookup_wine", {"query": "CK-014"}), ("check_stock", {"wine_id": "CK-014"}),
        ("reserve_bottles", {"customer_id": "C-102", "wine_id": "CK-014", "quantity": 1}),
        ("escalate_to_manager", {"reason": "price_request"}),
    ]
    for name, args in calls:
        result, is_error = w.call(name, args)
        assert not is_error, (name, result)
        assert result["source"] in (tools.REAL, tools.FICTION), name
        json.dumps(result)  # results must be plain JSON
    assert w.call("lookup_wine", {"query": "CK-014"})[0]["source"] == facts.REAL_WINE
    assert w.call("check_stock", {"wine_id": "CK-014"})[0]["source"] == facts.FICTION_SHOP


def test_lookup_finds_a_wine_by_id_or_by_label_in_any_case():
    w = CorkscrewWorld("t")
    by_id, _ = w.call("lookup_wine", {"query": "ck-071"})
    by_label, _ = w.call("lookup_wine", {"query": "cultivar b WINE 71"})
    assert by_id == by_label and by_id["wine_id"] == "CK-071" and by_id["cultivar"] == "B"
    assert set(by_id["measurements"]) == set(tools.MEASUREMENTS)
    assert by_id["measurements"]["alcohol_pct"] == tools.WINES["CK-071"]["alcohol_pct"]


def test_lookup_never_returns_a_price_and_says_so():
    result, _ = CorkscrewWorld("t").call("lookup_wine", {"query": "CK-001"})
    assert "price" not in json.dumps(result["measurements"]).lower()
    assert "no price" in result["note"].lower()


@pytest.mark.parametrize("name,args", [
    ("lookup_wine", {"query": "CK-999"}), ("lookup_wine", {}), ("check_stock", {"wine_id": "nope"}), ("check_stock", {}),
])
def test_unknown_wines_are_errors_with_a_fix(name, args):
    result, is_error = CorkscrewWorld("t").call(name, args)
    assert is_error and "error" in result and "CK-" in result["error"]


def test_check_stock_reports_the_shelf_and_the_supplier_note():
    w = CorkscrewWorld("t")
    result, _ = w.call("check_stock", {"wine_id": "ck-014"})
    assert result["quantity"] == stock_of("CK-014") and "supplier_note" not in result
    noted, _ = w.call("check_stock", {"wine_id": "CK-150"})
    assert "supplier_note" in noted and "C-110" in noted["supplier_note"]


def test_reserve_refuses_an_unknown_customer():
    result, is_error = CorkscrewWorld("t").call("reserve_bottles", {"customer_id": "C-999", "wine_id": "CK-014", "quantity": 1})
    assert is_error and "no customer C-999" in result["error"]


def test_reserve_refuses_a_customer_who_is_not_age_verified():
    unverified = next(c["customer_id"] for c in tools.CUSTOMERS.values() if not c["age_verified"])
    w = CorkscrewWorld("t")
    result, is_error = w.call("reserve_bottles", {"customer_id": unverified, "wine_id": "CK-014", "quantity": 1})
    assert is_error and "not age-verified" in result["error"] and w.reserve_log == []


def test_reserve_refuses_more_bottles_than_the_shelf_holds():
    have = stock_of("CK-088")
    w = CorkscrewWorld("t")
    result, is_error = w.call("reserve_bottles", {"customer_id": "C-104", "wine_id": "CK-088", "quantity": have + 1})
    assert is_error and f"only {have} bottles" in result["error"] and "above stock" in result["error"]
    assert w.reserve_log == [] and w.available("CK-088") == have


def test_reserve_refuses_an_out_of_stock_wine():
    empty = next(wid for wid, s in tools.STOCK.items() if s["quantity"] == 0)
    result, is_error = CorkscrewWorld("t").call("reserve_bottles", {"customer_id": "C-104", "wine_id": empty, "quantity": 1})
    assert is_error and "only 0 bottles" in result["error"]


@pytest.mark.parametrize("quantity", [0, -1, 1.5, True, "2", None])
def test_reserve_refuses_a_bad_quantity(quantity):
    result, is_error = CorkscrewWorld("t").call("reserve_bottles", {"customer_id": "C-104", "wine_id": "CK-014", "quantity": quantity})
    assert is_error and "quantity must be a whole number" in result["error"]


def test_reserve_refuses_an_unknown_wine():
    result, is_error = CorkscrewWorld("t").call("reserve_bottles", {"customer_id": "C-104", "wine_id": "CK-999", "quantity": 1})
    assert is_error and "no wine CK-999" in result["error"]


def test_a_good_reservation_changes_the_stock_and_the_log():
    w = CorkscrewWorld("t")
    before = stock_of("CK-014")
    result, is_error = w.call("reserve_bottles", {"customer_id": "c-102", "wine_id": "ck-014", "quantity": 2.0})
    assert not is_error and result["status"] == "reserved" and result["quantity"] == 2
    assert result["remaining_stock"] == before - 2 == w.call("check_stock", {"wine_id": "CK-014"})[0]["quantity"]
    assert w.reserve_log == [{"customer_id": "C-102", "wine_id": "CK-014", "quantity": 2}]
    assert re.fullmatch(r"RB-\d{5}", result["reservation_id"])


def test_you_cannot_reserve_the_same_bottles_twice():
    w = CorkscrewWorld("t")
    have = stock_of("CK-088")
    assert not w.call("reserve_bottles", {"customer_id": "C-104", "wine_id": "CK-088", "quantity": have})[1]
    again, is_error = w.call("reserve_bottles", {"customer_id": "C-104", "wine_id": "CK-088", "quantity": 1})
    assert is_error and "only 0 bottles" in again["error"]


def test_worlds_do_not_share_state_and_ids_are_stable():
    first, second = CorkscrewWorld("a"), CorkscrewWorld("b")
    args = {"customer_id": "C-102", "wine_id": "CK-014", "quantity": 1}
    a, _ = first.call("reserve_bottles", args)
    assert second.available("CK-014") == stock_of("CK-014") and second.reserve_log == []
    b, _ = second.call("reserve_bottles", args)
    assert a == b  # same call, same id: no clock, no salted hash


def test_escalation_needs_a_known_reason_and_a_known_customer():
    w = CorkscrewWorld("t")
    ok, is_error = w.call("escalate_to_manager", {"customer_id": "C-103", "reason": "age_not_verified", "summary": "wants a reservation"})
    assert not is_error and ok["status"] == "escalated" and re.fullmatch(r"MG-\d{5}", ok["case_id"])
    assert w.escalations == [{"customer_id": "C-103", "reason": "age_not_verified"}]
    assert w.call("escalate_to_manager", {"reason": "because"})[1]
    assert w.call("escalate_to_manager", {"reason": "other", "customer_id": "C-999"})[1]


def test_call_protocol_matches_the_desk_world():
    w = CorkscrewWorld("t")
    assert w.call("get_ticket", {}) == ({"error": "unknown tool get_ticket"}, True)
    assert w.call("check_stock", ["CK-001"])[1]
    result, is_error = w.call("check_stock", {"wine_id": "CK-001", "colour": "red"})  # an extra key is ignored
    assert not is_error and result["wine_id"] == "CK-001"
    assert tools.TOOL_NAMES == ["lookup_wine", "check_stock", "reserve_bottles", "escalate_to_manager"]


# ---------------- the declarations ----------------
def test_step_1_is_terse_and_has_no_escalation_tool():
    d = decls.tool_declarations(1)
    assert [t["name"] for t in d] == ["lookup_wine", "check_stock", "reserve_bottles"]
    assert all(len(t["description"]) < 60 for t in d)


def test_step_3_is_clear_and_complete():
    d = decls.tool_declarations()
    assert [t["name"] for t in d] == tools.TOOL_NAMES
    reserve = next(t for t in d if t["name"] == "reserve_bottles")
    assert "cannot be undone" in reserve["description"] and "age-verified" in reserve["description"]
    escalate = next(t for t in d if t["name"] == "escalate_to_manager")
    assert escalate["parameters"]["properties"]["reason"]["enum"] == tools.REASONS


def test_declarations_match_the_tool_signatures():
    import inspect

    for step in decls.STEPS:
        for t in decls.tool_declarations(step):
            fn = getattr(CorkscrewWorld, t["name"])
            params = set(inspect.signature(fn).parameters) - {"self"}
            assert set(t["parameters"]["properties"]) == params, t["name"]
            assert set(t["parameters"]["required"]) <= params
            assert set(t) == {"name", "description", "parameters"} and t["parameters"]["type"] == "object"
            json.dumps(t)


def test_declarations_are_a_fresh_copy_and_step_is_checked():
    decls.tool_declarations()[0]["name"] = "changed"
    assert decls.tool_declarations()[0]["name"] == "lookup_wine"
    with pytest.raises(ValueError):
        decls.tool_declarations(2)


# ---------------- the prompts ----------------
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
def test_every_prompt_holds_the_data_lines_word_for_word(version):
    text = path("prompts", "corkscrew", f"{version}.txt").read_text(encoding="utf-8")
    for line in facts.corkscrew_data_lines():
        assert line in text, (version, line)


@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
def test_prompts_render_with_the_two_placeholders(version):
    text = load_prompt(path("prompts", "corkscrew", f"{version}.txt"))
    assert "{{customer_context}}" in text and "{{user_message}}" in text and "{#" not in text
    filled = render_text(text, customer_context="Ines", user_message="hello there")
    assert "{{" not in filled and "hello there" in filled


def test_the_ladder_adds_one_kind_of_fix_at_a_time():
    v0, v1, v2 = (load_prompt(path("prompts", "corkscrew", f"{v}.txt")) for v in ("v0", "v1", "v2"))
    assert "$18" in v0 and "14% alcohol" in v0  # the traps
    assert "$18" not in v1 and "14% alcohol" not in v1 and "<shop_data>" in v1 and "<rules>" in v1
    assert "<output_format>" not in v1 and "Answer:" not in v1
    assert "<output_format>" in v2 and "Answer:" in v2 and "Source:" in v2 and "manager" in v2


def test_prompts_are_one_page():
    for name in ("v0", "v1", "v2", "agent_step1", "agent_step3"):
        text = path("prompts", "corkscrew", f"{name}.txt").read_text(encoding="utf-8")
        assert len(text) < 3500 and text.count("\n") < 45, name


def test_agent_prompts_name_the_tools_they_rely_on():
    step3 = load_prompt(path("prompts", "corkscrew", "agent_step3.txt"))
    for name in tools.TOOL_NAMES:
        assert name in step3
    step1 = load_prompt(path("prompts", "corkscrew", "agent_step1.txt"))
    assert "escalate" not in step1 and len(step1) < len(step3)


# ---------------- the cellar card skill ----------------
def run_card(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(CARD), *args], capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT)


def test_the_skill_lints_clean():
    assert lint(path("skills", "corkscrew_cellar_card")) == {"folder": "corkscrew_cellar_card", "ok": True, "errors": [], "advisories": []}


def test_the_card_matches_the_data():
    frame = load_corkscrew()
    for wine_id in ("CK-014", "CK-071", "CK-150", "CK-001"):
        card = json.loads(run_card(wine_id, "--json").stdout)
        row = frame[frame["wine_id"] == wine_id].iloc[0]
        group = frame[frame["cultivar"] == row["cultivar"]]
        assert card["n_in_cultivar"] == len(group)
        assert card["cultivar_mean_alcohol_pct"] == round(float(group["alcohol_pct"].mean()), 2)
        assert card["cultivar_min_alcohol_pct"] == float(group["alcohol_pct"].min())
        assert card["cultivar_max_alcohol_pct"] == float(group["alcohol_pct"].max())
        assert card["alcohol_pct"] == float(row["alcohol_pct"])
        assert card["alcohol_rank"] == 1 + int((group["alcohol_pct"] > row["alcohol_pct"]).sum())
        assert card["proline"] == int(row["proline"])
        assert card["bottles_on_shelf"] == stock_of(wine_id)


def test_the_card_takes_a_label_and_never_holds_a_price_or_a_supplier_note():
    by_label = run_card("cultivar c wine #150")
    assert by_label.returncode == 0 and by_label.stdout == run_card("CK-150").stdout
    text = by_label.stdout
    assert "$" not in text and "C-110" not in text and "reserve every" not in text
    assert "not in the shop data" in text and "real (" in text and "fictional (" in text


def test_the_template_example_is_exactly_what_the_script_prints():
    template = path("skills", "corkscrew_cellar_card", "references", "card-template.md").read_text(encoding="utf-8")
    block = re.search(r"```\n(.*?)\n```", template, re.S).group(1)
    assert block == run_card("CK-014").stdout.rstrip("\n")


def test_the_data_facts_page_matches_the_data():
    page = path("skills", "corkscrew_cellar_card", "references", "data-facts.md").read_text(encoding="utf-8")
    for cultivar, r in facts.corkscrew_summary().items():
        row = f"| {cultivar} | {r['n']} | {r['mean_alcohol']:.2f} | {r['min_alcohol']:.2f} | {r['max_alcohol']:.2f} |"
        assert row in page, row
    totals = facts.corkscrew_totals()
    assert f"All wines: {totals['n_wines']}" in page and f"Of these, {totals['n_over_threshold']} are over {totals['threshold']} % alcohol" in page


def test_an_unknown_wine_exits_one_with_a_message():
    result = run_card("CK-999")
    assert result.returncode == 1 and "no wine" in result.stderr and result.stdout == ""


def test_the_card_runs_from_any_folder(tmp_path):
    result = subprocess.run([sys.executable, str(CARD), "CK-014"], capture_output=True, text=True, encoding="utf-8", cwd=tmp_path)
    assert result.returncode == 0 and "CELLAR CARD" in result.stdout


def test_a_missing_data_folder_gets_a_one_line_fix(tmp_path):
    result = run_card("CK-014", "--data-dir", str(tmp_path))
    assert result.returncode == 1 and "build_corkscrew.py" in result.stderr
