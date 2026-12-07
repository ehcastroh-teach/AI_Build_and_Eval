"""The illustrative stand-in model: a script that plays Reggie, so the example runs offline with no key.

READ THIS FIRST. Nothing in this file is a model. It is a small, fixed policy that decides the next step from
the conversation so far, the way a model would, and writes the final summary by filling a template with the
numbers the REAL scripts returned. make_recording.py runs it inside the real loop, with the real hooks and the
real skill scripts, and saves every turn as a recording (provenance "illustrative"). run.py then replays that
recording. Because the summary is filled from the scripts' own output, its numbers cannot drift from the data:
if the data or a script changes, re-run make_recording.py and the test suite tells you when you forgot.

What it does, turn by turn (a plausible small-model run, including two realistic mistakes):
  1. load_skill                         reads the skill's instructions (progressive disclosure, layer 2)
  2. run resolve.py with "../data/..."  MISTAKE 1: a path relative to the skill folder. The
                                        skill_script_allowlist guard blocks it before it runs.
  3. run resolve.py again, right path   it reads the error and recovers
  4. run analyze.py                     every number, computed by the script
  5. read_skill_file                    the reply contract (layer 3)
  6. the final reply                    narrative plus claims. MISTAKE 2: for the most expensive neighborhood
                                        it copies the ALL-sales median and calls it arm's-length. The
                                        graders and the dashboard's claims check catch it. This is the classic
                                        snapshot error from lesson 05, left in on purpose so you can watch
                                        verification work.
"""
from __future__ import annotations

import csv
import json
import re

from build_eval.llm.replay import request_hash
from pipeline import paths

MODEL_ID = "ILLUSTRATIVE-NOT-A-MODEL"
RECORDED_AT = "2026-12-07"  # fixed, so the generator writes the same bytes every time
PLANTED_ERROR = True

NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def _names() -> dict[str, str]:
    with (paths.SKILL_DIR / "references" / "neighborhood-names.csv").open(encoding="utf-8", newline="") as f:
        return {row["name"]: row["code"] for row in csv.DictReader(f)}


def requested_names(prompt: str) -> list[str]:
    """The neighborhood names the request mentions, in the order it mentions them (longest name wins)."""
    found = []
    for name in sorted(_names(), key=len, reverse=True):
        for m in re.finditer(re.escape(name), prompt):
            if not any(m.start() < end and start < m.end() for start, end, _ in found):
                found.append((m.start(), m.end(), name))
    return [name for _, _, name in sorted(found)]


def requested_home(prompt: str) -> tuple[int, int] | None:
    m = re.search(r"([\d,]+)\s*sq\.?\s*ft[^.]*?quality\s*(\d+)", prompt, re.IGNORECASE)
    return (int(m.group(1).replace(",", "")), int(m.group(2))) if m else None


def _tool_results(history: list[dict]) -> list[dict]:
    """Every tool result so far, unwrapped from <tool_output> tags."""
    out = []
    for message in history:
        for r in message.get("results", []) if message["role"] == "tool" else []:
            shown = r["result"]
            if isinstance(shown, str) and shown.startswith("<tool_output>"):
                shown = json.loads(shown[len("<tool_output>"):-len("</tool_output>")])
            out.append({"name": r["name"], "result": shown, "is_error": r["is_error"]})
    return out


def _script_json(results: list[dict], script: str) -> dict:
    for r in reversed(results):
        if r["name"] == "run_skill_script" and not r["is_error"] and isinstance(r["result"], dict):
            stdout = r["result"].get("stdout", "")
            data = json.loads(stdout)
            if script == "resolve" and "resolved" in data or script == "analyze" and "price_model" in data:
                return data
    raise ValueError(f"no successful {script}.py result yet")


def _usage(call: dict, text: str, calls: list[dict]) -> dict:
    """Token counts are not measured here: a rough 4 characters per token, marked illustrative everywhere."""
    request = json.dumps({"s": call["system"], "h": call["history"], "t": call["tools"]}, sort_keys=True)
    return {"input": len(request) // 4, "output": max(1, len(text + json.dumps(calls)) // 4), "thinking": None}


def _turn(call: dict, text: str = "", calls: list[dict] | None = None) -> dict:
    calls = calls or []
    return {"text": text, "function_calls": calls, "usage": _usage(call, text, calls),
            "model_id": MODEL_ID, "latency_ms": None}


def policy(call: dict) -> dict:
    """Decide the next turn from the conversation so far. `call` is what ScriptedClient passes in."""
    history = call["history"]
    prompt = history[0]["text"]
    results = _tool_results(history)
    names = requested_names(prompt)
    data = paths.rel(paths.DATA_FILE)
    skill = paths.SKILL_NAME
    if not results:
        return _turn(call, calls=[{"name": "load_skill", "args": {"name": skill}}])
    if len(results) == 1:
        guessed = "../data/" + paths.DATA_FILE.name  # relative to the skill folder: a natural guess, and wrong
        return _turn(call, calls=[{"name": "run_skill_script",
                                   "args": {"name": skill, "script": "resolve.py", "args": [guessed, *names]}}])
    if len(results) == 2:
        return _turn(call, calls=[{"name": "run_skill_script",
                                   "args": {"name": skill, "script": "resolve.py", "args": [data, *names]}}])
    if len(results) == 3:
        codes = _script_json(results, "resolve")["codes"]
        args = [data, "--hoods", codes]
        home = requested_home(prompt)
        if home:
            args += ["--home", str(home[0]), str(home[1])]
        args += ["--out", paths.rel(paths.WORK_DIR / paths.BUNDLE_NAME)]
        return _turn(call, calls=[{"name": "run_skill_script", "args": {"name": skill, "script": "analyze.py", "args": args}}])
    if len(results) == 4:
        return _turn(call, calls=[{"name": "read_skill_file",
                                   "args": {"name": skill, "path": "references/narrative-contract.md"}}])
    return _turn(call, text=final_reply(_script_json(results, "analyze")))


# ---------------------------------------------------------------- the final reply

def _money(x) -> str:
    return f"${x:,}"


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def final_reply(s: dict) -> str:
    """Fill the summary template with the script's numbers, and list one claim per checkable statement."""
    hoods = s["neighborhoods"]
    by = {h["code"]: h for h in hoods}
    count = NUMBER_WORDS.get(len(hoods), str(len(hoods)))
    model = s["price_model"]
    paragraphs: list[str] = []
    claims: list[dict] = []

    def claim(text: str, metric: str, **fields) -> str:
        claims.append({"id": f"c{len(claims) + 1}", "text": text, "metric": metric, **fields})
        return text

    year, month = s["source"]["last_sale"].split("-")
    p = [f"Here is the Monday market dashboard for {_and([h['name'] for h in hoods])}.",
         "These are historical sales from the Ames, Iowa file, 2006 to 2010, not today's prices."]
    p.append(claim(f"{year} is a partial year: the file stops in July", "last_month", year=int(year), value=int(month))
             + ", so its counts cover about half a year.")
    paragraphs.append(" ".join(p))

    busy = max(hoods, key=lambda h: h["n_all"])
    lo, hi = busy["median_price_normal_ci95"]
    p = [claim(f"{busy['name']} is the busiest of the {count}", "highest", hood=busy["code"], of="n_sales", basis="all")
         + ": " + claim(f"{busy['n_all']:,} sales", "n_sales", hood=busy["code"], basis="all", value=busy["n_all"])
         + ", " + claim(f"{busy['n_normal']:,} of them arm's-length", "n_sales", hood=busy["code"], basis="normal",
                        value=busy["n_normal"]) + ".",
         claim(f"Its arm's-length median price is {_money(busy['median_price_normal'])}", "median_price",
               hood=busy["code"], basis="normal", value=busy["median_price_normal"])
         + " (" + claim(f"95% interval {_money(lo)} to {_money(hi)}", "median_price_ci", hood=busy["code"],
                        basis="normal", value=[lo, hi]) + ")."]
    paragraphs.append(" ".join(p))

    top = by[s["highest_median_normal"]]
    low = by[s["lowest_median_normal"]]
    # MISTAKE 2 (on purpose): the all-sales median, labeled arm's-length. See the module docstring.
    stated_top = top["median_price_all"] if PLANTED_ERROR else top["median_price_normal"]
    p = [claim(f"{top['name']} has the highest median of the group", "highest", hood=top["code"],
               of="median_price", basis="normal")
         + ": " + claim(f"{_money(stated_top)} for arm's-length sales", "median_price", hood=top["code"],
                        basis="normal", value=stated_top) + "."]
    cheapest_sqft = min(hoods, key=lambda h: h["median_price_per_sqft_normal"])
    sentence = claim(f"{low['name']} has the lowest", "lowest", hood=low["code"], of="median_price", basis="normal") \
        + ": " + claim(f"{_money(low['median_price_normal'])} arm's-length", "median_price", hood=low["code"],
                       basis="normal", value=low["median_price_normal"])
    if cheapest_sqft is low:
        sentence += ", and " + claim("the lowest price per square foot", "lowest", hood=low["code"],
                                     of="median_price_per_sqft", basis="normal") \
            + ", " + claim(f"${low['median_price_per_sqft_normal']:.2f}", "median_price_per_sqft",
                           hood=low["code"], basis="normal", value=low["median_price_per_sqft_normal"])
    p.append(sentence + ".")
    rest = [h for h in hoods if h["code"] not in (busy["code"], top["code"], low["code"])]
    if rest:
        parts = [claim(f"{h['name']} {_money(h['median_price_normal'])}", "median_price", hood=h["code"],
                       basis="normal", value=h["median_price_normal"]) for h in rest]
        p.append("Arm's-length medians for the rest: " + _and(parts) + ".")
    paragraphs.append(" ".join(p))

    p = ["Size and quality explain most of the spread in prices: "
         + claim(f"R-squared is {model['r_squared']}", "r_squared", value=model["r_squared"]) + ".",
         claim(f"The typical error is {_money(model['typical_error'])}", "typical_error", value=model["typical_error"])
         + ", so read any single estimate as a range.",
         "At the same quality, " + claim(f"100 more square feet adds about {_money(model['per_100_sqft'])}",
                                         "per_100_sqft", value=model["per_100_sqft"]) + ".",
         "At the same size, " + claim(f"one more quality point adds about {_money(model['per_quality_point'])}",
                                      "per_quality_point", value=model["per_quality_point"]) + "."]
    paragraphs.append(" ".join(p))

    home = model.get("home")
    if home:
        plo, phi = home["prediction_interval_95"]
        paragraphs.append(
            claim(f"A {home['area']:,} sq ft home of quality {home['quality']} is estimated at {_money(home['estimate'])}",
                  "estimate", area=home["area"], quality=home["quality"], value=home["estimate"])
            + ", " + claim(f"with a 95% prediction interval of {_money(plo)} to {_money(phi)}", "prediction_interval",
                           area=home["area"], quality=home["quality"], value=[plo, phi])
            + ". One home varies a lot, so the range is wide.")

    thin = sorted(hoods, key=lambda h: h["n_normal"])[:2]
    widths = {h["code"]: h["median_price_normal_ci95"][1] - h["median_price_normal_ci95"][0] for h in hoods}
    widest = sorted(widths, key=widths.get, reverse=True)[:2]
    if len(hoods) > 2 and sorted(widest) == sorted(h["code"] for h in thin):
        a = claim(f"{thin[0]['name']} ({thin[0]['n_normal']:,} arm's-length sales)", "n_sales",
                  hood=thin[0]["code"], basis="normal", value=thin[0]["n_normal"])
        b = claim(f"{thin[1]['name']} ({thin[1]['n_normal']:,})", "n_sales", hood=thin[1]["code"], basis="normal",
                  value=thin[1]["n_normal"])
        paragraphs.append(f"{a} and {b} have the fewest sales behind their medians, so their intervals are the widest.")

    body = "\n\n".join(paragraphs)
    lines = ",\n".join(json.dumps(c, ensure_ascii=True) for c in claims)
    return f"<narrative>\n{body}\n</narrative>\n<claims>\n[\n{lines}\n]\n</claims>"


def fingerprint(records: list[dict]) -> str:
    """One hash over every request in a recording: changes if a prompt, a tool result or a tool list changes."""
    return request_hash("recording", "", [{"h": r["request_hash"]} for r in records], None)
