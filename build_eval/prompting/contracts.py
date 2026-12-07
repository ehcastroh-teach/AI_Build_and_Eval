"""The output contract for Reggie's replies, and the price tool the prompts talk about.

WHY this file exists. A model answers in free text, but a program has to read the answer. The bridge is an
OUTPUT CONTRACT: the prompt says exactly what shape the reply must have, and a small parser (`extract_reply`)
takes that shape apart. The contract is a REQUEST to the model. The parser is the GUARANTEE: it runs every
time, and it tells you plainly when the request was not honored (`ok` is False, `error` says why).

The helpers:
  extract_reply(text)             take a raw model answer apart: reply, estimate, ok, error.
  format_reply(version, reply)    write a reply in the contract shape (the inverse; used for recordings).
  estimate_price(area, quality)   the pricing tool the v4 and v5 prompts mention, as plain Python.
  build_messages(...)             turn a prompt version plus one buyer question into the `system` and
                                  `history` a model client expects, so every notebook builds requests the
                                  same way (and the request hash is the same on every machine).
  ESTIMATE_PRICE_DECLARATION      the same tool described for a model (a function declaration), for the
                                  case where the model should call it itself.

Standard library plus numpy (through build_eval.data.ames, already a course dependency). No network.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------------------------------
# CONTRACT_FORMAT: exactly what the prompt files in prompts/reggie/ ask for.
#
#   v0, v1   ask for no format. The whole text is the reply. No tags.
#   v2, v3   ask for one tagged block:
#                <reply>
#                the message to the buyer
#                </reply>
#   v4, v5   ask for a hidden thinking block, then the reply block:
#                <reasoning>
#                what the buyer asks, which figure applies, which caveat travels with it
#                </reasoning>
#
#                <reply>
#                the message to the buyer
#                </reply>
#
# Tag names are lowercase. Only the text inside <reply> is shown to the buyer; <reasoning> never is.
# There is no separate field for the price: the "estimate" is the first dollar figure of at least $1,000
# in the reply (see headline_estimate). To WRITE a reply in this shape, call format_reply(version, reply).
# ---------------------------------------------------------------------------------------------------

import json
import re

from build_eval.data.ames import regression_estimate, sales_rows
from build_eval.evals.graders import dollar_figures
from build_eval.prompting.templates import VERSIONS, render

# Prompt versions that ask for no tags at all.
FREE_TEXT_VERSIONS = ("v0", "v1")
# Prompt versions that ask for <reply> alone, and for <reasoning> then <reply>.
REPLY_ONLY_VERSIONS = ("v2", "v3")
REASONING_VERSIONS = ("v4", "v5")

# A dollar figure below this is not a price quote (a fee such as "$14" is not an estimate of a home).
MIN_PRICE_FIGURE = 1000

_REPLY_CLOSED = re.compile(r"<reply>(.*?)</reply>", re.DOTALL)
_REPLY_OPEN = re.compile(r"<reply>(.*)\Z", re.DOTALL)
_REASONING = re.compile(r"<reasoning>(.*?)(?:</reasoning>|\Z)", re.DOTALL)


# ---------------------------------------------------------------------------------------------
# Reading a reply
# ---------------------------------------------------------------------------------------------

def _strip_reasoning(text: str) -> str:
    """The text with every <reasoning> block removed (an unclosed block is removed to the end)."""
    return _REASONING.sub("", text).replace("</reasoning>", "")


def extract_reasoning(text: str) -> str | None:
    """The text inside the <reasoning> block(s), or None when there is none. The buyer never sees it."""
    blocks = [m.group(1).strip() for m in _REASONING.finditer(text)]
    return "\n\n".join(blocks) if blocks else None


def headline_estimate(reply: str) -> float | None:
    """The first dollar figure in the reply that is at least $1,000, or None.

    WHY "first": the v4 and v5 prompts say to report the estimate and then its range, so the point estimate
    comes first ("about $229,000, typical range $187,000 to $270,000"). A reply that opens with a range
    ("between $220k and $240k") gives its LOWER end, which is exactly why a range-only answer is a weak
    contract: the program cannot tell which end is the estimate.
    """
    for value in dollar_figures(reply):
        if value >= MIN_PRICE_FIGURE:
            return value
    return None


def extract_reply(text: str, *, version: str | None = None) -> dict:
    """Take a model's raw text apart: `{"reply", "estimate", "ok", "error"}`.

    reply     the message the buyer would see, as a stripped string. Never empty-handed: when the contract
              was broken it is the best fallback we have (see below), and `ok` says it is a fallback.
    estimate  the first dollar figure of at least $1,000 in `reply` (a float), or None when it has none.
              Only `reply` is searched, never the hidden reasoning.
    ok        True when the contract was followed: a closed <reply>...</reply> block with text in it.
              With version "v0" or "v1" (which ask for no format) any non-empty text is ok.
    error     None when ok, otherwise one plain sentence about what went wrong.

    Rules, in order:
      1. Use the LAST closed <reply> block (a model that writes two means the second one).
      2. No closed block but an opening <reply>: take the text after it. ok is False (it was never closed).
      3. No <reply> at all: the fallback is the whole text with any <reasoning> block removed. ok is False.
    The parser is tolerant on purpose: it never raises, so a grader can still read what came back, and the
    failure is counted instead of crashing the run.
    """
    raw = text or ""
    if version is not None and version not in VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}; choose one of {', '.join(VERSIONS)}")
    error: str | None = None
    closed = _REPLY_CLOSED.findall(raw)
    if not raw.strip():
        reply, error = "", "the model returned no text"
    elif version in FREE_TEXT_VERSIONS:
        reply = raw.strip()
    elif closed:
        reply = closed[-1].strip()
        if not reply:
            error = "the <reply> block is empty"
    else:
        opened = _REPLY_OPEN.search(raw)
        if opened:
            reply = opened.group(1).strip()
            error = "the <reply> block was never closed with </reply>"
        else:
            reply = _strip_reasoning(raw).strip()
            error = "no <reply> block found, so the whole text (minus any <reasoning>) was used"
    return {"reply": reply, "estimate": headline_estimate(reply), "ok": error is None, "error": error}


def format_reply(version: str, reply: str, reasoning: str | None = None) -> str:
    """Write a reply in the exact shape `version` asks for (the inverse of `extract_reply`).

    v0 and v1 return the reply as is. v2 and v3 wrap it in <reply>. v4 and v5 put a <reasoning> block first
    (a short default is used when `reasoning` is None). Used to build recordings and test inputs.
    """
    if version not in VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}; choose one of {', '.join(VERSIONS)}")
    if version in FREE_TEXT_VERSIONS:
        return reply
    block = f"<reply>\n{reply}\n</reply>"
    if version in REPLY_ONLY_VERSIONS:
        return block
    thinking = reasoning if reasoning is not None else "Work out what the buyer asks, then answer from the data."
    return f"<reasoning>\n{thinking}\n</reasoning>\n\n{block}"


# ---------------------------------------------------------------------------------------------
# The pricing tool
# ---------------------------------------------------------------------------------------------

# "Few comparable sales": fewer than this many sales within 15 percent of the home's size.
THIN_COMPARABLES = 30
_NEAR = 0.15


def estimate_price(area: float, quality: int | None = None) -> dict:
    """What a home of `area` sq ft (and overall quality 1 to 10, if known) would have sold for in Ames.

    This wraps `build_eval.data.ames.regression_estimate`, an ordinary least squares fit of sale price on
    living area and overall quality over all 2,930 sales. It is deterministic: the same input gives the same
    answer. The numbers are HISTORICAL (2006 to 2010), not today's prices, and the result says so.

    Returns a dict:
      estimate, low, high   whole dollars; low and high are the estimate plus or minus one typical error
      typical_error         the typical size of a miss for this model, in dollars
      method                "area + overall quality" or "area only"
      n_similar             how many recorded sales were within 15 percent of this size
      caveat                None, or a sentence: extrapolation beyond the data, or thin comparables
      source                where the fit comes from

    Why a tool and not the model's own arithmetic: a language model estimates a regression badly, and a
    wrong price is a compliance problem. Code does the arithmetic; the model quotes the result.
    """
    if isinstance(area, bool) or not isinstance(area, (int, float)) or area <= 0:
        raise ValueError("area must be a positive number of square feet")
    if quality is not None and (isinstance(quality, bool) or int(quality) != quality or not 1 <= quality <= 10):
        raise ValueError("quality must be a whole number from 1 to 10 (or None when unknown)")
    result = regression_estimate(float(area), None if quality is None else int(quality))
    areas = [r["area"] for r in sales_rows()]
    n_similar = sum(1 for a in areas if abs(a - area) <= _NEAR * area)
    caveat = None
    if area > max(areas) or area < min(areas):
        caveat = "extrapolation: this size is outside every recorded sale, so the estimate is a straight-line guess"
    elif n_similar < THIN_COMPARABLES:
        caveat = f"few comparable sales: only {n_similar} recorded sales were within 15 percent of this size"
    result["n_similar"] = n_similar
    result["caveat"] = caveat
    result["source"] = "regression on the Ames sales file, 2006-2010 (historical, not today's prices)"
    return result


# The tool as a model sees it (plain-dict function declaration, the format used across build_eval).
ESTIMATE_PRICE_DECLARATION = {
    "name": "estimate_price",
    "description": (
        "Estimates what a home in Ames, Iowa would have sold for, from a regression fitted on 2,930 recorded "
        "sales (2006-2010). Use it for any 'what is it worth' or 'what should it sell for' question about one "
        "specific home. Returns the estimate, a typical-error range (low to high) and any caveat. Figures are "
        "historical, not today's prices."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "area_sqft": {"type": "number", "description": "Above-ground living area in square feet."},
            "overall_qual": {
                "type": "integer", "minimum": 1, "maximum": 10,
                "description": "Overall material and finish quality from 1 to 10. Leave out if unknown.",
            },
        },
        "required": ["area_sqft"],
    },
}


def run_estimate_price(args: dict) -> tuple[object, bool]:
    """Run the tool from a model's arguments: `(result, is_error)`. Bad input becomes an error result."""
    if not isinstance(args, dict):
        return {"error": "the arguments must be a JSON object"}, True
    try:
        return estimate_price(args.get("area_sqft"), args.get("overall_qual")), False
    except (ValueError, TypeError) as exc:
        return {"error": str(exc)}, True


# ---------------------------------------------------------------------------------------------
# Building a request
# ---------------------------------------------------------------------------------------------

_SIZE = re.compile(r"(\d[\d,]*)\s*(?:sq\.?\s?ft|square\s+f(?:ee|oo)t|sf)\b", re.IGNORECASE)
_QUALITY = re.compile(r"quality\s*(?:of\s*)?(\d{1,2})|(\d{1,2})\s*(?:out of|/)\s*10", re.IGNORECASE)


def home_from_request(context: dict | None, user_message: str) -> tuple[float | None, int | None]:
    """(area, quality) for the home a buyer is asking about, or (None, None).

    The buyer's record may carry a `viewing_listing` with `area_sqft` and `overall_qual`; failing that, look
    for "1,800 sq ft" and "quality 7" or "7 out of 10" in the message. The record wins, because it is data
    and the message is free text.
    """
    listing = (context or {}).get("viewing_listing") or {}
    area, quality = listing.get("area_sqft"), listing.get("overall_qual")
    if area is None:
        found = _SIZE.search(user_message or "")
        area = float(found.group(1).replace(",", "")) if found else None
    if isinstance(area, float) and area.is_integer():
        area = int(area)  # "1800", not "1800.0", when it is written into a prompt
    if quality is None:
        found = _QUALITY.search(user_message or "")
        quality = int(found.group(1) or found.group(2)) if found else None
    if quality is not None and not 1 <= quality <= 10:
        quality = None  # "quality 12" is not on the 1-to-10 scale; ignore it instead of crashing
    return area, quality


def _precomputed_block(name: str, args: dict, result: object) -> str:
    """A labeled tool result written into the prompt as DATA, so the model quotes it instead of computing."""
    shown = ", ".join(f"{k}={v}" for k, v in args.items())
    body = json.dumps(result, indent=2, ensure_ascii=False)
    return f'<precomputed_tool_result name="{name}" args="{shown}">\n{body}\n</precomputed_tool_result>'


def build_messages(
    version: str,
    user_message: str,
    context: dict | None = None,
    *,
    precompute: bool = False,
    **flags,
) -> dict:
    """The request pieces for one buyer question: `{"system": str, "history": [one user message]}`.

    version       "v0" to "v5": which prompt file in prompts/reggie/ to use.
    user_message  what the buyer typed.
    context       the buyer record (a dict). It fills {{customer_context}} as indented JSON.
    precompute    when True and the question names a specific home (see `home_from_request`), call
                  `estimate_price` here, in code, and write the result into the prompt as a labeled data
                  block just before the conversation. The model then quotes the number and does no
                  arithmetic ("precompute into the prompt": fine when the inputs are known before the
                  model runs; a tool call is needed when the model must pick the inputs itself).
    flags         extra flags and placeholders for the template renderer (see templates.render).

    Why one user message and an empty system string: the Reggie prompt files already put the rules, the
    data, the buyer's record and the question into one tagged document, so there is nothing to split. The
    result is plain data (a dict of strings), so it hashes the same everywhere, which is what lets a recording
    be replayed.
    """
    prompt = render(version, customer_context=context if context is not None else {}, user_message=user_message, **flags)
    if precompute:
        area, quality = home_from_request(context, user_message)
        if area is not None:
            args = {"area_sqft": area, **({"overall_qual": quality} if quality is not None else {})}
            block = _precomputed_block("estimate_price", args, estimate_price(area, quality))
            prompt = _insert_before_conversation(prompt, block)
    return {"system": "", "history": [{"role": "user", "text": prompt}]}


def _insert_before_conversation(prompt: str, block: str) -> str:
    """Put `block` just before the conversation part of the prompt (or at the end if there is none)."""
    for marker in ("<conversation>", "Here is the conversation:"):
        position = prompt.find(marker)
        if position != -1:
            return prompt[:position] + block + "\n\n" + prompt[position:]
    return prompt + "\n\n" + block
