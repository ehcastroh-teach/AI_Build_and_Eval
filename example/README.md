# End to end: one request, one checked dashboard

**Never type personal or private information into anything in this repository. On the free tier Google may use what you send to improve its products, and humans may read it. Use only the Ames data and the fictional records here.**

This folder ties the whole course together in one run. A colleague's request, written in plain English, goes in. An interactive dashboard of the Ames housing market comes out, together with a verdict on whether to trust it.

```
prompt.txt ──> agent loop ──> skill ──────────────> scripts ─────────> reply ──> evals ──> dashboard.html
 (a request)   (with hooks)   (description,         (resolve.py,       (summary   (graders,   (one file,
                               then SKILL.md,        analyze.py:        + claims)  claims      opens offline,
                               then one reference)   every number)                 check)      re-checks claims)
```

GodZillow, a home marketplace, and Reggie, its analyst assistant, are fictional. The sales are real: 2,930 homes sold in Ames, Iowa, from 2006 to 2010.

## Run it

From the repository folder, on Windows, macOS or Linux:

```
uv run python example/run.py
```

Then open `example/out/dashboard.html` in any browser (double-click it). Add `--open` to open it for you. It runs offline: no key, no account, no network. It takes a few seconds.

If you have already activated the course environment (the `.venv` that `uv sync` makes), `python example/run.py` does the same.

Do not want to run anything yet? Open the hosted copy of the finished sample: <https://ehcastroh-teach.github.io/AI_Build_and_Eval/>. The same dashboard is already in `example/out/dashboard.html`. That sample is safe: a run builds its files in a scratch folder (`example/out/work/stage/`) and copies them into `example/out/` only when the whole run succeeded, so an edited request, a privacy block or a crash cannot delete it. If you ever lose or overwrite it, `uv run python example/run.py` rebuilds it byte for byte (a test checks that).

## What you will see

The dashboard has five parts, linked to each other.

- **Summary.** Reggie's summary, word for word. Every number it states is underlined: green if your browser could confirm it from the raw sales, red if the data say otherwise. A verdict says whether to share it.
- **Explore.** Price against living area for every sale, with the model's line and its 95% prediction band; sales by year; and the neighborhoods side by side with 95% intervals. Drag a box on the scatter plot (or type an area range) and every panel follows. Pick a neighborhood and it lights up everywhere.
- **Verify claims.** Each claim the agent made, re-computed in your browser from the 2,930 raw sales in JavaScript, with arithmetic independent of the Python script. The rows themselves come from `analyze.py`'s read of the CSV, so a mistake in how the CSV was read would not be caught here. "Show me" jumps to the chart that settles it.
- **How it was made.** The request, every model call, tool call and hook firing in order, and which hook blocked what.
- **Evals.** Every deterministic grader with its function name, two Wilson intervals, and placeholders for the two eval kinds this run did not use: human labels and an LLM judge.

## What happens when you run it

| Step | What runs | Lesson |
|---|---|---|
| 1. The request | `prompt.txt` becomes the first user message. `prompts/system.txt` tells Reggie how to work. | 01 Prompting |
| 2. The agent loop | The course's own loop, `build_eval/agents/loop.py` (`run_agent`): ask the model, run the tools it asks for, show it the results, repeat. | 03 Agents |
| 3. The hooks | Code the loop runs on every call, with no model judgment: `privacy_guard` and `budget_guard` before each model call, `skill_script_allowlist` and `validate_tool_args` before each tool call, `trace_logger` when the run stops. | 07 Hooks |
| 4. The skill | The system prompt lists only the skill's name and description. The agent loads `SKILL.md`, runs the scripts it names, and reads one reference file. That is progressive disclosure, through the course's loader, `build_eval/skills/loader.py`. | 05 Skills |
| 5. The scripts | `resolve.py` turns names into codes ("North Ames" is `NAmes`, not `NWAmes`). `analyze.py` computes every number. The model does no arithmetic. | 05 Skills |
| 6. The reply | A summary plus a list of claims, in the shape `references/narrative-contract.md` asks for. `pipeline/contract.py` checks the shape. | 01 Prompting |
| 7. The evals | The course's graders: text graders, the Monday snapshot graders, trace graders, hook checks, a claims check, and each script re-run three times. | 02, 03, 05, 07 |
| 8. The dashboard | The skill's `build_dashboard.py` writes one HTML file with the data inside it. | this folder |

In replay mode (the default) the model's replies come from `recorded/monday_dashboard.jsonl`. **That recording is illustrative: a script wrote it, not a model** (see `recorded/README.md`). Everything else is real and runs every time: the loop, the hooks, the scripts, the graders. So every number on the dashboard is computed from the CSV when you run it.

## Two mistakes, left in on purpose

The recording includes two staged, plausible small-model mistakes (a script wrote them, not a model), so you can watch the course's tools catch them.

1. **A path the guard refuses.** The agent passes `../data/ames.csv` to a script. The `skill_script_allowlist` hook blocks the call before it runs, the agent reads the error, and fixes the path. The prompt asked the agent to behave; the hook made sure. That is the difference between a request and a guarantee.
2. **A number with the wrong label.** For the most expensive neighborhood, the agent quotes the all-sales median and calls it arm's-length. The number is real, so "every figure came from a tool" still passes. But the snapshot grader `no_mixed_conditions` fails, and the claims check turns the sentence red. The verdict is "hold: fix before sharing". Nothing forced the agent to label numbers correctly; only checking after the run caught it.

## The statistics, in plain words

- **Median.** The middle price: half the homes sold for less, half for more. A few huge sales barely move it.
- **Arm's-length sale.** A sale between strangers on the open market (`Sale.Condition` is Normal). Family sales, foreclosures and homes sold before they were finished are left out of arm's-length medians.
- **95% interval for a median.** Our sales are one sample of what could have sold. The interval is the range of medians that fit this sample: if we could repeat the sampling, at least 95 of 100 such intervals would contain the true median (an order-statistic interval is a little conservative). Fewer sales make it wider. Here it comes from order statistics, so it assumes nothing about the shape of prices.
- **Regression.** A straight-line rule, price = a + b × area + c × quality, fit by ordinary least squares on all 2,930 sales.
- **R-squared.** The share of the spread in prices the rule explains, from 0 to 1.
- **Typical error.** The usual size of the rule's miss, in dollars. Read any single estimate as plus or minus about that much.
- **Prediction interval.** A range for one home's price. It is much wider than a median's interval, because one home varies more than an average of many. The dashboard checks it live: move the quality slider and see what share of those homes really fall inside.
- **Wilson interval.** A range for a true pass rate, given k passes in n tries. Six out of six sounds perfect, but its interval reaches down to about 61%.

**Why verify at all?** An agent's sentence is a claim about the data, not a fact. You would not hand in a regression without checking the residuals; do not hand on an agent's summary without checking its claims. The dashboard does that check in front of you, with a second implementation that shares no code with the first.

## Edit the request

The request is `example/prompt.txt`. This is the shipped text:

> Hi Reggie, happy Monday. Can you build the market dashboard for this week's sales meeting?
>
> Please compare North Ames, College Creek, Old Town, Somerset and Northridge Heights. I need what homes sold for in each one, how size and quality relate to price, and how sure we can be about each number. Use arm's-length sales for the medians.
>
> The team also keeps asking what a typical 1,800 sq ft home of quality 7 would have sold for, so please include that.
>
> Keep the summary short enough to read out loud, and make every number checkable.

The recording answers exactly this request. If you change it and run in replay mode, the run stops with a plain message ("there is no recording for this request") instead of a wrong answer, and nothing in `example/out/` changes. To answer your own request, go live (next section). You can also keep the original untouched and point at your own file: `uv run python example/run.py --live --prompt my_request.txt`.

Try putting an email address in your request: the privacy guard stops the run before anything is sent, and the committed sample stays as it was.

## Go live (optional)

Live mode sends the request to Gemini with your own free key. It is optional; nothing in the course needs it.

1. Get a key in Google AI Studio and set it for this terminal. PowerShell: `$env:GEMINI_API_KEY = "your key"`. macOS or Linux: `export GEMINI_API_KEY="your key"`. Never paste it into a file in this repository. (See the repository README for making it permanent.)
2. Run `uv run python example/run.py --live --open`.

What changes, and what does not:

- The model is the one in `config/settings.toml` (`under_test`). It is called through the course's adapter and live client: a disk cache in `cache/live/` (you never pay twice for the same request), a rate limit, retries, and a per-session call cap.
- The same hooks run: the privacy guard before every call, and the budget guard caps the run at 8 model calls, 8 tool calls and 60,000 tokens. One run is about 6 calls.
- The output goes to `example/out/live/`, so the shipped sample is never overwritten. Your run is also saved as a recording in `example/out/live/recording/`. Replay it later, offline, with `uv run python example/run.py --recordings example/out/live/recording`.
- A real model may not follow the reply contract, may skip a step, or may make different mistakes. The graders and the claims check will say so. That is the point.

Live mode has not been run by the author of this folder (no key was used to build it). The course adapter it relies on is marked "never run" until the owner's first live check.

## Check it

```
uv run pytest example/tests
```

The tests run the whole pipeline from a clean folder and check that the dashboard is one self-contained file, that its numbers match an independent numpy and scipy recomputation, that the trace holds the hook block and the recovery, that the whole run works with network sockets blocked (and, on Linux, inside a namespace with no network at all), that the recording is up to date, and that the committed sample in `out/` matches a fresh run.

## Files

| Path | What it is |
|---|---|
| `prompt.txt` | the request: edit this |
| `run.py` | the one command |
| `make_recording.py` | rebuilds the illustrative recording; `--check` verifies it |
| `prompts/system.txt` | Reggie's standing instructions |
| `skills/ames_market_dashboard/` | the skill: `SKILL.md`, `scripts/` (resolve, analyze, build_dashboard), `references/`, `assets/dashboard_template.html` |
| `pipeline/` | the glue: wires the course's loop, hooks, loader and graders; checks claims; builds the scorecard and timeline |
| `recorded/` | the illustrative recording and its README |
| `data/` | a copy of `ames.csv` and its `DATA_NOTICE.md` |
| `out/` | the committed sample: `dashboard.html`, `bundle.json` (the numbers and rows), `run.json` (what the run did), `evals.json` (the scorecard), `monday_dashboard.jsonl` (the trace) |
| `tests/` | offline tests |

## Limits

- One run is a demo, not a measurement. To say how often an agent gets this right, run it many times and report k of n with a Wilson interval (lesson 02).
- The claims check verifies what the agent says it claimed. A sentence with a number but no claim, or a claim tied to the wrong words, needs a human reader. That is what the human-label placeholder is for (lesson 04).
- The dashboard was checked in Chrome on Linux at desktop and phone widths, in light and dark. It uses only standard HTML, SVG and canvas, but it has not been opened on Windows or macOS by the author.
- The Ames data's redistribution license is an open item (see `data/DATA_NOTICE.md`).
