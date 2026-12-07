"""The ONLY file that talks to the Gemini SDK (google-genai).

WHY: the SDK changes faster than a course can. Keeping every SDK name in one
file means a spec change touches one file, and replay mode never imports the SDK.

STATUS: this file has NEVER been run in this build (no key, no network). Every SDK
field name below was written from these pages, read 2026-12-07:
  https://aistudio.google.com/docs/interactions-overview.md
  https://aistudio.google.com/docs/function-calling
and cross-read against the type definitions in the locked google-genai release
(see uv.lock). Anything the pages did not confirm is marked `# TODO: verify 2026-12-07`.
The owner settles all of it with `scripts/record_runs.py --spike` (3 calls).

Two backends live here, picked by the module constant BACKEND:
  "interactions"      client.interactions.create(..., store=False)   (default; Google's recommended API)
  "generate_content"  client.models.generate_content(...) with automatic function calling off (fallback)

`google.genai` is imported only inside functions, never at the top, so importing this
module is safe and the pure payload builders can be unit-tested without the SDK.
"""

from __future__ import annotations

import json
import time
from importlib import metadata

from build_eval.llm.keys import get_api_key
from build_eval.llm.types import FunctionCall, LLMCallError, ModelTurn, Usage

BACKEND = "interactions"  # or "generate_content"; swap here if the owner's spike says so
API_SURFACE = {"interactions": "interactions.create", "generate_content": "models.generate_content"}

# Generation settings we pass through. Anything else is a typo and fails loudly.
GENERATION_KEYS = ("max_output_tokens", "temperature", "seed", "stop_sequences", "thinking_level")


def sdk_version() -> str:
    """Installed google-genai version, read from package metadata (does not import the SDK)."""
    try:
        return metadata.version("google-genai")
    except metadata.PackageNotFoundError:
        return "not installed"


def api_surface() -> str:
    return API_SURFACE[BACKEND]


def _generation_config(settings: dict | None) -> dict:
    cfg = dict(settings or {})
    unknown = sorted(set(cfg) - set(GENERATION_KEYS))
    if unknown:
        raise ValueError(f"Unknown generation setting(s): {', '.join(unknown)}. Allowed: {', '.join(GENERATION_KEYS)}.")
    return cfg


# ---------------------------------------------------------------------------
# Interactions backend: pure payload builders (no SDK needed)
# ---------------------------------------------------------------------------

def _text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def history_to_steps(history: list[dict]) -> list[dict]:
    """Turn our plain-dict history into Interactions API input steps (stateless, store=False).

    A model message that carries `raw_parts` is sent back exactly as received, because
    the docs say stateless callers must return model steps unchanged (thought signatures).
    """
    steps: list[dict] = []
    for message in history:
        role = message["role"]
        if role == "user":
            steps.append({"type": "user_input", "content": [_text_block(message["text"])]})  # TODO: verify 2026-12-07
        elif role == "model":
            if message.get("raw_parts"):
                steps.extend(message["raw_parts"])
                continue
            if message.get("text"):
                steps.append({"type": "model_output", "content": [_text_block(message["text"])]})  # TODO: verify 2026-12-07
            for call in message.get("function_calls") or []:
                steps.append(
                    {
                        "type": "function_call",
                        "id": call["call_id"],
                        "name": call["name"],
                        "arguments": call["args"],
                    }  # TODO: verify 2026-12-07 (rebuilding a call without its raw step)
                )
        elif role == "tool":
            for res in message["results"]:
                step = {
                    "type": "function_result",
                    "name": res["name"],
                    "call_id": res["call_id"],
                    "result": [_text_block(json.dumps(res["result"], ensure_ascii=True))],
                }
                if res.get("is_error"):
                    step["is_error"] = True  # TODO: verify 2026-12-07 (field exists in the SDK type; docs silent)
                steps.append(step)
        else:
            raise ValueError(f"Unknown history role: {role!r}")
    return steps


def declarations_to_tools(tools: list[dict] | None) -> list[dict] | None:
    """Our declarations {"name","description","parameters"} -> {"type": "function", ...}."""
    if not tools:
        return None
    return [{"type": "function", **decl} for decl in tools]  # shape confirmed by function-calling page


def build_interactions_request(model: str, system: str, history: list[dict], tools: list[dict] | None, settings: dict | None) -> dict:
    """The keyword arguments for client.interactions.create (pure, testable)."""
    request: dict = {
        "model": model,
        "input": history_to_steps(history),
        "store": False,  # no server-side copy; we resend the full history ourselves
    }
    if system:
        request["system_instruction"] = system
    declared = declarations_to_tools(tools)
    if declared:
        request["tools"] = declared
    cfg = _generation_config(settings)
    if cfg:
        request["generation_config"] = cfg  # TODO: verify 2026-12-07 (key names inside generation_config)
    return request


def _dump(step) -> dict:
    """Plain-dict copy of an SDK step object (docs: step.model_dump())."""
    if isinstance(step, dict):
        return step
    return step.model_dump(mode="json", exclude_none=True)  # TODO: verify 2026-12-07 (mode/exclude args)


def parse_interaction(interaction, model: str, latency_ms: int) -> ModelTurn:
    """Read an Interactions response into a ModelTurn."""
    text_parts: list[str] = []
    calls: list[FunctionCall] = []
    raw: list[dict] = []
    for step in getattr(interaction, "steps", None) or []:  # TODO: verify 2026-12-07 (response.steps)
        dumped = _dump(step)
        kind = dumped.get("type")
        if kind in ("model_output", "function_call", "thought"):
            raw.append(dumped)
        if kind == "model_output":
            for block in dumped.get("content") or []:
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
        elif kind == "function_call":
            calls.append(FunctionCall(name=dumped["name"], args=dict(dumped.get("arguments") or {}), call_id=str(dumped.get("id", ""))))
    status = getattr(interaction, "status", None)  # TODO: verify 2026-12-07 (no finer finish reason found in docs)
    if status in ("failed", "cancelled"):
        raise LLMCallError(f"The model call ended with status '{status}'.")
    usage = getattr(interaction, "usage", None)

    def count(name: str) -> int | None:
        value = getattr(usage, name, None) if usage is not None else None
        return None if value is None else int(value)

    return ModelTurn(
        text="".join(text_parts),
        function_calls=calls,
        raw_parts=raw,
        finish_reason=str(status or "unknown"),
        usage=Usage(
            input=count("total_input_tokens") or 0,  # TODO: verify 2026-12-07 (usage field names)
            output=count("total_output_tokens") or 0,  # TODO: verify 2026-12-07
            thinking=count("total_thought_tokens"),  # TODO: verify 2026-12-07
        ),
        latency_ms=latency_ms,
        model_id=str(getattr(interaction, "model", None) or model),
        provenance="real",
    )


# ---------------------------------------------------------------------------
# generate_content fallback backend
# ---------------------------------------------------------------------------

def _generate_content_call(client, model: str, system: str, history: list[dict], tools: list[dict] | None, settings: dict | None) -> ModelTurn:
    from google.genai import types  # imported here so replay never loads the SDK

    contents = []
    for message in history:
        role = message["role"]
        if role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=message["text"])]))
        elif role == "model":
            parts = []
            if message.get("text"):
                parts.append(types.Part(text=message["text"]))
            for call in message.get("function_calls") or []:
                parts.append(types.Part.from_function_call(name=call["name"], args=call["args"]))
            contents.append(types.Content(role="model", parts=parts))  # TODO: verify 2026-12-07 (thought signatures are not replayed here)
        elif role == "tool":
            parts = [
                types.Part.from_function_response(name=res["name"], response={"result": res["result"]})  # TODO: verify 2026-12-07 (response shape)
                for res in message["results"]
            ]
            contents.append(types.Content(role="user", parts=parts))  # TODO: verify 2026-12-07 (role for tool results)
    cfg = _generation_config(settings)
    config = types.GenerateContentConfig(
        system_instruction=system or None,
        tools=[types.Tool(function_declarations=[types.FunctionDeclaration(name=d["name"], description=d["description"], parameters_json_schema=d["parameters"]) for d in tools])] if tools else None,  # TODO: verify 2026-12-07 (parameters_json_schema)
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        max_output_tokens=cfg.get("max_output_tokens"),
        temperature=cfg.get("temperature"),
        seed=cfg.get("seed"),
        stop_sequences=cfg.get("stop_sequences"),
    )
    started = time.perf_counter()
    response = client.models.generate_content(model=model, contents=contents, config=config)
    latency_ms = int((time.perf_counter() - started) * 1000)
    candidate = response.candidates[0]
    text_parts, calls = [], []
    for index, part in enumerate(candidate.content.parts or []):
        if getattr(part, "text", None) and not getattr(part, "thought", False):
            text_parts.append(part.text)
        if getattr(part, "function_call", None):
            fc = part.function_call
            calls.append(FunctionCall(name=fc.name, args=dict(fc.args or {}), call_id=str(getattr(fc, "id", None) or f"call_{index}")))
    meta = response.usage_metadata
    return ModelTurn(
        text="".join(text_parts),
        function_calls=calls,
        raw_parts=[],
        finish_reason=str(getattr(candidate.finish_reason, "name", candidate.finish_reason)),
        usage=Usage(
            input=int(getattr(meta, "prompt_token_count", 0) or 0),
            output=int(getattr(meta, "candidates_token_count", 0) or 0),
            thinking=getattr(meta, "thoughts_token_count", None),
        ),
        latency_ms=latency_ms,
        model_id=model,
        provenance="real",
    )


# ---------------------------------------------------------------------------
# The one public function
# ---------------------------------------------------------------------------

def _wrap_sdk_error(exc: Exception) -> LLMCallError:
    """Map an SDK exception to LLMCallError. Never includes the API key in the message."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)  # TODO: verify 2026-12-07 (attribute name)
    retryable = isinstance(code, int) and (code == 429 or 500 <= code < 600)
    return LLMCallError(f"{type(exc).__name__} from the Gemini SDK (HTTP status {code}).", status_code=code if isinstance(code, int) else None, retryable=retryable)


def call_model(model: str, system: str, history: list[dict], tools: list[dict] | None, settings: dict | None) -> ModelTurn:
    """Make ONE model call and return it as a ModelTurn. Raises LLMCallError on failure."""
    key = get_api_key()
    if not key:
        raise LLMCallError("No API key found. Set GEMINI_API_KEY (see the Live mode section of README.md).")
    from google import genai  # the only import of the SDK in the whole repo

    try:
        client = genai.Client(api_key=key)
        if BACKEND == "interactions":
            request = build_interactions_request(model, system, history, tools, settings)
            started = time.perf_counter()
            interaction = client.interactions.create(**request)
            latency_ms = int((time.perf_counter() - started) * 1000)
            return parse_interaction(interaction, model, latency_ms)
        return _generate_content_call(client, model, system, history, tools, settings)
    except LLMCallError:
        raise
    except ValueError:
        raise
    except Exception as exc:  # SDK errors vary by version; we map them in one place
        raise _wrap_sdk_error(exc) from None
