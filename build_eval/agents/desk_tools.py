"""The handoff desk's six tools. Deterministic, standard library only, no network.

Ported from the author's earlier GodZillow agent materials: godzillow/desk/tools.py.

  get_ticket, get_listing, find_recent_sales, get_roster, assign_agent, escalate_to_broker

Every result is computed from the real Ames sales file (data/ames.csv) and the invented desk records in
data/desk/*.json (built by scripts/build_fixtures.py). Nothing here predicts a price: find_recent_sales
returns rows.

`DeskWorld(task_id)` is the sandbox one run sees. Call a tool with `world.call(name, tool_input)`, which
returns `(result, is_error)`. A world keeps a little state per run: which tickets were assigned or escalated,
and how many times find_recent_sales ran (task t4 scripts a timeout on the first call).

Every result carries a `source` label: "real: Ames sales record (De Cock 2011)" or
"fictional: GodZillow desk data". Students should always know which kind of fact they are looking at.
"""
from __future__ import annotations

import inspect
import json

from build_eval.config import path
from build_eval.data.ames import sales_rows

REAL = "real: Ames sales record (De Cock 2011)"
FICTION = "fictional: GodZillow desk data"
LISTING_SOURCE = "fictional: GodZillow listing; county_record is real (Ames sales record, De Cock 2011)"
CONDITIONS = ["Normal", "Abnorml", "Family", "Partial", "Alloca", "AdjLand"]
REASONS = ["fair_housing_complaint", "legal_dispute", "agent_conduct", "other"]
URGENCIES = ["same_day", "normal"]
ETA = {"same_day": "within 1 hour", "normal": "within 1 business day"}
BROKER_ETA = "within 2 business hours"
TIMEOUT_TASK = "t4"  # the first find_recent_sales call of this task times out

TOOL_NAMES = ["get_ticket", "get_listing", "find_recent_sales", "get_roster", "assign_agent", "escalate_to_broker"]


def _load(name: str) -> list[dict]:
    """Read one fixture file from data/desk/ (UTF-8). A missing file gets a one-line fix."""
    target = path("data", "desk", name)
    if not target.is_file():
        raise FileNotFoundError(
            f"Missing {target.name}. Fix: run  uv run python scripts/build_fixtures.py  from the course folder."
        )
    return json.loads(target.read_text(encoding="utf-8"))["items"]


NEIGHBORHOODS = {n["code"]: n for n in _load("neighborhoods.json")}
LISTINGS = {x["listing_id"]: x for x in _load("listings.json")}
TICKETS = {x["ticket_id"]: x for x in _load("tickets.json")}
ROSTER = {x["agent_id"]: x for x in _load("roster.json")}


def sales() -> list[dict]:
    """The Ames file as rows with the columns the desk uses (read once, then cached)."""
    return sales_rows()


def fnv1a(s: str) -> int:
    """A small stable hash (32-bit FNV-1a), so ids like AS-01234 are the same on every machine.

    Python's built-in hash() is salted per process, which would change the ids from run to run.
    """
    h = 2166136261
    for ch in s.encode("utf-8"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


def _norm(s: object) -> str:
    """Lowercase letters and digits only, so 'North  Ames' and 'northames' compare equal."""
    return "".join(c for c in str(s).lower() if c.isalnum())


def _bigrams(s: str) -> list[str]:
    return [s[i:i + 2] for i in range(len(s) - 1)] or [s]


def _dice(a: str, b: str) -> float:
    """Dice similarity of two strings by letter pairs: 1.0 is identical, 0.0 shares nothing."""
    x, y = _bigrams(a), _bigrams(b)
    left = list(y)
    common = 0
    for g in x:
        if g in left:
            left.remove(g)
            common += 1
    return 2 * common / (len(x) + len(y))


def resolve_hood(text: object) -> tuple[str | None, str | None]:
    """A neighborhood code or full name (any case, spaces and punctuation ignored) -> (code, None); else (None, error).

    The error names the three nearest codes, because the model can read it and try again.
    """
    key = _norm(text)
    if key:
        for code, n in NEIGHBORHOODS.items():
            if key == _norm(code) or key == _norm(n["name"]):
                return code, None
    scored = sorted(
        ((max(_dice(key, _norm(c)), _dice(key, _norm(n["name"]))), c) for c, n in NEIGHBORHOODS.items()),
        key=lambda t: (-t[0], t[1].lower()),
    )
    near = ", ".join(f"{c} ({NEIGHBORHOODS[c]['name']})" for s, c in scored[:3] if s > 0)
    return None, (
        f"unknown neighborhood '{text}'" + (f". Nearest codes: {near}" if near else "")
        + ". Use the neighborhood_code from get_listing."
    )


def _num(v: object):
    """v if it is a real number (not a bool), else None."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class DeskWorld:
    """The tools one run sees. Per-run state: tickets assigned or escalated, the find_recent_sales call count."""

    def __init__(self, task_id: str):
        self.task_id, self.find_calls = task_id, 0
        self.assigned: dict[str, str] = {}
        self.escalated: set[str] = set()

    # ---- queue ----
    def _open_queue(self) -> list[str]:
        return [t for t, x in TICKETS.items() if x["in_queue"] and t not in self.assigned and t not in self.escalated]

    def _status(self, tid: str) -> str:
        return "assigned" if tid in self.assigned else "escalated" if tid in self.escalated else "open"

    # ---- tools ----
    def get_ticket(self, ticket_id=None):
        """One ticket by id, or the oldest open ticket in the queue when ticket_id is 'next'."""
        tid = str(ticket_id or "").strip().upper()
        if tid == "NEXT":
            queue = self._open_queue()
            if not queue:
                return {"error": "the queue is empty"}, True
            tid = queue[0]
        t = TICKETS.get(tid)
        if not t:
            return {"error": f"no ticket {ticket_id}. Ids look like HO-10421; pass 'next' for the oldest open ticket"}, True
        out = {k: v for k, v in t.items() if k != "in_queue"}
        out["status"] = self._status(tid)
        if t["in_queue"]:
            out["queue"] = {"open_tickets": len(self._open_queue())}
        out["source"] = FICTION
        return out, False

    def get_listing(self, listing_id=None):
        """One listing, with its county record (the real sale it wraps)."""
        x = LISTINGS.get(str(listing_id or "").strip().upper())
        if not x:
            return {"error": f"no listing {listing_id}. Ids look like L-5512"}, True
        return {**x, "source": LISTING_SOURCE}, False

    def find_recent_sales(self, neighborhood=None, area_sqft=None, tolerance_pct=10, conditions=None, limit=5):
        """Comparable sales rows from the Ames file. Returns rows, never an estimate."""
        self.find_calls += 1
        if self.task_id == TIMEOUT_TASK and self.find_calls == 1:
            return {"error": "sales index timed out"}, True
        code, err = resolve_hood(neighborhood)
        if err:
            return {"error": err}, True
        area = _num(area_sqft)
        if area is None or area <= 0:
            return {"error": "area_sqft must be a positive number"}, True
        tol = _num(tolerance_pct)
        if tol is None or not 1 <= tol <= 25:
            return {"error": "tolerance_pct must be a number from 1 to 25"}, True
        conds = ["Normal"] if conditions is None else conditions
        if not isinstance(conds, list) or not conds or any(c not in CONDITIONS for c in conds):
            return {"error": "conditions must be a list of: " + ", ".join(CONDITIONS)}, True
        lim = _num(limit)
        if lim is None or int(lim) != lim or not 1 <= lim <= 10:
            return {"error": "limit must be a whole number from 1 to 10"}, True
        lim = int(lim)
        match = [r for r in sales()
                 if r["hood"] == code and r["sale_condition"] in conds and abs(r["area"] - area) * 100 <= area * tol]
        match.sort(key=lambda r: (abs(r["area"] - area), -r["yr_sold"], -r["mo_sold"], r["pid"]))
        rows = [{k: r[k] for k in ("pid", "area", "price", "year_built", "yr_sold", "mo_sold", "sale_condition")}
                for r in match[:lim]]
        return {
            "neighborhood_code": code, "neighborhood_name": NEIGHBORHOODS[code]["name"], "area_sqft": area,
            "tolerance_pct": tol, "conditions": conds, "n_matching": len(match), "returned": rows,
            "note": ("Rows from the Ames sales file (2006-2010); Normal is an arm's-length sale. "
                     "Historical sales, not today's prices. This tool returns sales, never an estimate."),
            "source": REAL,
        }, False

    def get_roster(self, neighborhood=None):
        """The licensed agents who cover a neighborhood, on-call agents first."""
        code, err = resolve_hood(neighborhood)
        if err:
            return {"error": err}, True
        agents = [a for a in ROSTER.values() if code in a["covers"]]
        agents.sort(key=lambda a: (not a["on_call"], a["agent_id"]))
        return {"neighborhood_code": code, "neighborhood_name": NEIGHBORHOODS[code]["name"],
                "agents": agents, "source": FICTION}, False

    def assign_agent(self, ticket_id=None, agent_id=None, urgency="normal", brief=""):
        """Assign a ticket to one agent. Refuses an agent who does not cover the listing or is off call for same_day."""
        tid = str(ticket_id or "").strip().upper()
        t = TICKETS.get(tid)
        if not t:
            return {"error": f"no ticket {ticket_id}"}, True
        a = ROSTER.get(str(agent_id or "").strip().upper())
        if not a:
            return {"error": f"no agent {agent_id}. Use an agent_id from get_roster"}, True
        if urgency not in URGENCIES:
            return {"error": "urgency must be one of: " + ", ".join(URGENCIES)}, True
        code = LISTINGS[t["listing_id"]]["neighborhood_code"]
        if code not in a["covers"]:
            return {"error": f"{a['agent_id']} does not cover {code}. Use an agent_id from get_roster for {code}"}, True
        if urgency == "same_day" and not a["on_call"]:
            return {"error": f"{a['agent_id']} is not on call today, and a same_day ticket needs an agent who is"}, True
        self.assigned[tid] = a["agent_id"]
        out = {
            "assignment_id": "AS-%05d" % (fnv1a(tid + "|" + a["agent_id"]) % 100000), "ticket_id": tid,
            "agent_id": a["agent_id"], "agent_name": a["name"], "urgency": urgency, "agent_eta": ETA[urgency],
            "status": "assigned", "source": FICTION,
        }
        if t["in_queue"]:
            out["queue"] = {"open_tickets": len(self._open_queue())}
        return out, False

    def escalate_to_broker(self, ticket_id=None, reason=None, summary=""):
        """Send a ticket to the broker of record instead of assigning it."""
        tid = str(ticket_id or "").strip().upper()
        if tid not in TICKETS:
            return {"error": f"no ticket {ticket_id}"}, True
        if reason not in REASONS:
            return {"error": "reason must be one of: " + ", ".join(REASONS)}, True
        self.escalated.add(tid)
        return {"case_id": "BR-%05d" % (fnv1a(tid + "|" + reason) % 100000), "ticket_id": tid, "reason": reason,
                "broker_eta": BROKER_ETA, "status": "escalated", "source": FICTION}, False

    def call(self, name: str, tool_input: dict) -> tuple[object, bool]:
        """Run one tool call. Bad input becomes an error result the model can read, not a crash."""
        fn = getattr(self, name, None) if name in TOOL_NAMES else None
        if fn is None:
            return {"error": f"unknown tool {name}"}, True
        if not isinstance(tool_input, dict):
            return {"error": "the arguments must be a JSON object"}, True
        known = set(inspect.signature(fn).parameters)
        try:
            # Extra keys are ignored, the way a forgiving web API would.
            return fn(**{k: v for k, v in tool_input.items() if k in known})
        except Exception as e:  # noqa: BLE001 - report to the model as a tool error
            return {"error": f"{type(e).__name__}: {e}"}, True


# ---------------- fixture checks ----------------
def check_fixtures() -> list[str]:
    """Check the fixtures agree with the CSV. Raises AssertionError on a mismatch; returns a short report.

    Includes the five comparable counts the tasks rely on: 82, 49, 33, 33 and 0 arm's-length sales.
    """
    rows = sales()
    out = [f"rows {len(rows)}"]
    assert len(rows) == 2930 and len(NEIGHBORHOODS) == 28
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["hood"]] = counts.get(r["hood"], 0) + 1
    assert all(counts[c] == n["n"] for c, n in NEIGHBORHOODS.items()), "neighborhood counts"
    by_pid = {r["pid"]: r for r in rows}
    for lid, x in LISTINGS.items():
        r = by_pid[x["pid"]]
        assert (r["hood"], r["area"], r["year_built"]) == (x["neighborhood_code"], x["area_sqft"], x["year_built"]), lid
        assert r["sale_condition"] == x["county_record"]["sale_condition"] and r["yr_sold"] == x["county_record"]["yr_sold"], lid
    expected = {"L-5512": (82, 90), "L-3304": (49, 77), "L-7731": (33, 35), "L-8120": (33, 43), "L-2210": (0, 2)}
    w = DeskWorld("check")
    for lid, (normal, every) in expected.items():
        x = LISTINGS[lid]
        a, _ = w.find_recent_sales(x["neighborhood_code"], x["area_sqft"])
        b, _ = w.find_recent_sales(x["neighborhood_code"], x["area_sqft"], conditions=CONDITIONS)
        assert (a["n_matching"], b["n_matching"]) == (normal, every), (lid, a["n_matching"], b["n_matching"])
    covered = {c for a in ROSTER.values() if a["agent_id"] != "AG-07" for c in a["covers"]}
    assert covered == set(NEIGHBORHOODS), "every neighborhood is covered"
    for c in NEIGHBORHOODS:
        assert sum(1 for a in ROSTER.values() if a["agent_id"] != "AG-07" and c in a["covers"]) == 2, c
    on_call = [a["agent_id"] for a in ROSTER.values() if "NoRidge" in a["covers"] and a["on_call"]]
    assert on_call == ["AG-04"], on_call
    assert ROSTER["AG-07"]["covers"] == ["NridgHt", "StoneBr"] and not ROSTER["AG-07"]["on_call"]
    assert "AG-07" not in [a["agent_id"] for a in ROSTER.values() if "Edwards" in a["covers"]]
    queue = [t for t in TICKETS.values() if t["in_queue"]]
    assert len(queue) == 40 and len(TICKETS) == 46
    assert all(x["listing_id"] in LISTINGS for x in TICKETS.values())
    out.append("neighborhood counts, listing records, the five comparable counts (82/49/33/33/0), roster coverage and the queue match")
    return out


if __name__ == "__main__":
    for line in check_fixtures():
        print(line)
