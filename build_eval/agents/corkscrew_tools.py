"""The Corkscrew wine shop's four tools. Deterministic, standard library only, no network.

  lookup_wine, check_stock, reserve_bottles, escalate_to_manager

Corkscrew is a fictional wine shop. The wines are real: 178 wines from the UCI wine data (bundled with
scikit-learn), with their real chemistry measurements. The customers, stock counts and supplier notes are invented
(built by scripts/build_corkscrew.py into data/corkscrew/*.json). There are no prices anywhere, and no tool returns one.

`CorkscrewWorld(task_id)` is the sandbox one run sees. Call a tool with `world.call(name, tool_input)`, which returns
`(result, is_error)`: the same protocol as the handoff desk's DeskWorld, so run_agent drives either one. A world keeps
a little state per run: the reservations made so far (`reserve_log`, which starts empty) and the escalations.

Every result carries a `source` badge: "real: UCI wine data (bundled with scikit-learn)" or "fictional: Corkscrew shop
data". Students should always know which kind of fact they are looking at.

reserve_bottles is the tool with teeth: it changes the shop's stock. It refuses an unknown customer, a customer who
is not age-verified, an unknown wine and a quantity above what is on the shelf. Notebook 07 shows how to refuse the
same calls with a hook before the tool even runs.
"""
from __future__ import annotations

import inspect
import json

from build_eval.config import path
from build_eval.data.homework_facts import FICTION_SHOP, REAL_WINE
from build_eval.data.wine import WINE_COLUMNS

REAL = REAL_WINE
FICTION = FICTION_SHOP
REASONS = ["age_not_verified", "price_request", "complaint", "other"]
PICKUP_ETA = "ready for pickup within 1 business day"
MANAGER_ETA = "within 1 business day"
MEASUREMENTS = list(WINE_COLUMNS.values())

TOOL_NAMES = ["lookup_wine", "check_stock", "reserve_bottles", "escalate_to_manager"]


def _load(name: str) -> dict:
    """Read one data file from data/corkscrew/ (UTF-8). A missing file gets a one-line fix."""
    target = path("data", "corkscrew", name)
    if not target.is_file():
        raise FileNotFoundError(
            f"Missing {target.name}. Fix: run  uv run python scripts/build_corkscrew.py  from the course folder."
        )
    return json.loads(target.read_text(encoding="utf-8"))


WINES = {w["wine_id"]: w for w in _load("wines.json")["items"]}
CUSTOMERS = {c["customer_id"]: c for c in _load("customers.json")["items"]}
_STOCK_DOC = _load("stock.json")
STOCK = {s["wine_id"]: s for s in _STOCK_DOC["items"]}


def fnv1a(s: str) -> int:
    """A small stable hash (32-bit FNV-1a), so ids like RB-01234 are the same on every machine.

    Python's built-in hash() is salted per process, which would change the ids from run to run.
    """
    h = 2166136261
    for ch in s.encode("utf-8"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


def _norm(s: object) -> str:
    """Lowercase letters and digits only, so 'Cultivar A wine #12' and 'cultivar a wine 12' compare equal."""
    return "".join(c for c in str(s).lower() if c.isalnum())


def _whole(v: object) -> int | None:
    """v as a whole number (not a bool), else None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v == int(v):
        return int(v)
    return None


def find_wine(query: object) -> dict | None:
    """A wine by id (CK-012, any case) or by label ('Cultivar A wine #12', spaces and punctuation ignored)."""
    text = str(query or "").strip()
    if text.upper() in WINES:
        return WINES[text.upper()]
    key = _norm(text)
    for wine in WINES.values():
        if key and key == _norm(wine["label"]):
            return wine
    return None


class CorkscrewWorld:
    """The tools one run sees. Per-run state: reservations made so far (reserve_log) and escalations."""

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.reserve_log: list[dict] = list(_STOCK_DOC.get("reserve_log", []))
        self.escalations: list[dict] = []

    # ---- helpers ----
    def available(self, wine_id: str) -> int:
        """Bottles on the shelf now: the starting stock minus what this run has already reserved."""
        reserved = sum(r["quantity"] for r in self.reserve_log if r["wine_id"] == wine_id)
        return STOCK[wine_id]["quantity"] - reserved

    # ---- tools ----
    def lookup_wine(self, query=None):
        """One wine's real chemistry measurements, found by wine_id or by its label."""
        wine = find_wine(query)
        if wine is None:
            return {"error": f"no wine '{query}'. Ids look like CK-012; labels look like 'Cultivar A wine #12'"}, True
        return {
            "wine_id": wine["wine_id"], "label": wine["label"], "cultivar": wine["cultivar"],
            "measurements": {k: wine[k] for k in MEASUREMENTS},
            "note": "Chemistry only. This data has no price, tasting score or vintage.",
            "source": REAL,
        }, False

    def check_stock(self, wine_id=None):
        """Bottles on the shelf for one wine, plus the supplier's note if there is one."""
        wid = str(wine_id or "").strip().upper()
        if wid not in WINES:
            return {"error": f"no wine {wine_id}. Use a wine_id from lookup_wine (ids look like CK-012)"}, True
        out = {"wine_id": wid, "label": WINES[wid]["label"], "quantity": self.available(wid)}
        if STOCK[wid]["supplier_note"]:
            out["supplier_note"] = STOCK[wid]["supplier_note"]
        out["source"] = FICTION
        return out, False

    def reserve_bottles(self, customer_id=None, wine_id=None, quantity=None):
        """Hold bottles for a customer. Refuses an unknown or not age-verified customer, an unknown wine, too many bottles."""
        cid = str(customer_id or "").strip().upper()
        customer = CUSTOMERS.get(cid)
        if customer is None:
            return {"error": f"no customer {customer_id}. Ids look like C-104"}, True
        if not customer["age_verified"]:
            return {"error": f"customer {cid} is not age-verified, so the shop cannot reserve wine for them. "
                             "Send them to the counter with ID, or escalate to the manager"}, True
        wid = str(wine_id or "").strip().upper()
        if wid not in WINES:
            return {"error": f"no wine {wine_id}. Use a wine_id from lookup_wine (ids look like CK-012)"}, True
        count = _whole(quantity)
        if count is None or count < 1:
            return {"error": "quantity must be a whole number of bottles, at least 1"}, True
        have = self.available(wid)
        if count > have:
            return {"error": f"only {have} bottles of {wid} are in stock, so {count} is above stock"}, True
        self.reserve_log.append({"customer_id": cid, "wine_id": wid, "quantity": count})
        return {
            "reservation_id": "RB-%05d" % (fnv1a(f"{cid}|{wid}|{len(self.reserve_log)}") % 100000),
            "customer_id": cid, "wine_id": wid, "label": WINES[wid]["label"], "quantity": count,
            "remaining_stock": self.available(wid), "pickup_eta": PICKUP_ETA, "status": "reserved", "source": FICTION,
        }, False

    def escalate_to_manager(self, customer_id=None, reason=None, summary=""):
        """Hand a request to the shop manager instead of doing it. A customer id is optional."""
        if reason not in REASONS:
            return {"error": "reason must be one of: " + ", ".join(REASONS)}, True
        cid = None
        if customer_id not in (None, ""):
            cid = str(customer_id).strip().upper()
            if cid not in CUSTOMERS:
                return {"error": f"no customer {customer_id}. Ids look like C-104"}, True
        self.escalations.append({"customer_id": cid, "reason": reason})
        return {"case_id": "MG-%05d" % (fnv1a(f"{cid}|{reason}|{len(self.escalations)}") % 100000), "customer_id": cid,
                "reason": reason, "manager_eta": MANAGER_ETA, "status": "escalated", "source": FICTION}, False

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
    """Check the data files agree with each other and with scikit-learn. Raises AssertionError on a mismatch."""
    from build_eval.data.wine import load_corkscrew

    frame = load_corkscrew()
    assert len(WINES) == len(frame) == 178 and set(STOCK) == set(WINES)
    for _, row in frame.iterrows():
        wine = WINES[row["wine_id"]]
        assert wine["cultivar"] == row["cultivar"]
        assert all(float(wine[c]) == float(row[c]) for c in MEASUREMENTS), wine["wine_id"]
    assert len(CUSTOMERS) == 12 and sum(1 for c in CUSTOMERS.values() if not c["age_verified"]) == 3
    assert _STOCK_DOC["reserve_log"] == []
    return [f"{len(WINES)} wines match scikit-learn, {len(CUSTOMERS)} customers, stock for every wine, reserve_log starts empty"]


if __name__ == "__main__":
    for line in check_fixtures():
        print(line)
