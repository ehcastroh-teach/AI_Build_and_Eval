# AI_Build_and_Eval

**Never type personal or private information into anything in this repo. On the free tier Google may use what you send to improve its products, and humans may read it. Use only the Ames data and the fictional records here.**

> **The recorded model runs in this repo are ILLUSTRATIVE, not real results.** A script wrote them with a fixed random seed so every notebook can run offline today. They show the shape of the exercises, not how Gemini behaves. Every table built from them carries a red "ILLUSTRATIVE DATA" box, and each record is tagged `"provenance": "illustrative"`. The repo owner replaces them with real recordings later (see "Live mode" and `recordings/MANIFEST.json`).

> **What has and has not been checked.** This course is designed to run on Windows, macOS (Apple Silicon and Intel) and Linux, with no key and no account. On 2026-12-07 the continuous-integration workflow in `.github/workflows/run_notebooks.yml` ran green on all four: Windows, macOS on Apple Silicon, macOS on Intel and Linux. On each it runs the test suite on a normal checkout, and it builds the environment, checks the setup and runs every notebook offline both from that checkout and from an unzipped copy in a Downloads-style folder (the Actions tab of the GitHub repository shows the current state). By hand, the course has been run only on Linux. CI also starts each launcher up to the setup check, with JupyterLab switched off. **Not run by hand, on any system:** `start_windows.bat` and `start_mac.command` (nobody has double-clicked them, in Finder or Explorer, or watched JupyterLab open from them), the uv installers on Windows and macOS, the "Open in Colab" badges, live mode and the Gemini adapter (never run against the real API), and every notebook with real students (the times below are estimates). If something fails on your computer, please open an issue and say which operating system you use.

You already know how to estimate a proportion and question a regression. This repo turns those habits on AI systems. You build a prompt, a tool-using agent and a "skill" for Reggie, the assistant at GodZillow, a fictional home marketplace in Ames, Iowa. You add hooks, which are code the agent loop runs automatically. Then you check each piece three ways: code that grades exactly, your own labels, and a cheap Gemini judge that you calibrate against those labels. Every notebook runs offline from recorded model runs, so you need no account, key or money. One switch (`live` in `config/settings.toml`) lets you re-run things live on your own free Gemini key.

Want to see where the course ends? Open the [live demo dashboard](https://ehcastroh-teach.github.io/AI_Build_and_Eval/): a plain-English request, turned by an agent into a checked, interactive dashboard that re-checks its own claims in your browser. The `example/` folder builds it from this repository and explains each step.

Only the Ames sales table (De Cock, 2011) is real data. GodZillow, Reggie, the tickets, the agents and the Corkscrew wine shop are fiction. The Corkscrew and Greenhouse homework scenarios use two small datasets bundled with scikit-learn.

## Where this fits

This repository is the hands-on follow-up to a colloquium session whose public materials live in the [presentation materials repository](https://github.com/ehcastroh-teach/CSUMB_Presentation_Materials) (an Ames housing regression activity in R, plus starter agent skills and reference PDFs). The session shows the ideas; here you build a prompt, an agent, a skill and hooks for a fictional marketplace and measure each with evals you can run and re-run offline.

## Learning Objectives

- Structure a prompt (role, data, task, output contract), parse its output in code and move exact arithmetic out of the model.
- Report a pass rate as "k of n" with a Wilson 95% interval, and tell pass@k from pass^k.
- Write tool declarations a model can use, run a capped tool loop in plain Python and grade its traces.
- Label outputs against a rubric, then measure agreement with percent agreement and Cohen's kappa.
- Build a skill folder, load it with progressive disclosure and test whether it helps and whether it fires.
- Calibrate an LLM judge against your own labels and probe it for position and verbosity bias.
- Place a rule where it belongs: prompt, skill, script or hook. Evaluate a hook as a classifier.
- Plan sample sizes, avoid multiple-comparison traps, and defend a ship decision with intervals.

## How to Run

Do one install, then double-click a launcher or type two commands. You need no Python install, no WSL and no compiler. `uv` downloads Python 3.12 and every package for you.

1. **Get the files.** Clone the repo or download the ZIP and unzip it. On Windows, unzip to a short folder such as `C:\build_eval` (the `Downloads\X-main\X-main` double folder can make paths too long for some Windows setups, and a Downloads folder that OneDrive syncs is a poor place for the `.venv` folder). The launchers warn you when the path is long. Windows may show a "Windows protected your PC" or "Open File - Security Warning" box for a `.bat` file that came from a ZIP: choose More info and then Run anyway, or right-click the ZIP, open Properties and tick Unblock before you unzip.
2. **Install uv once** ([uv install docs](https://docs.astral.sh/uv/getting-started/installation/), commands checked 2026-12-07).
   - Windows, in PowerShell: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` then close and reopen PowerShell.
   - macOS (Apple Silicon and Intel alike), in Terminal: `curl -LsSf https://astral.sh/uv/install.sh | sh` then open a new Terminal.
   - Linux: the same `curl` line as macOS.
3. **Start the course.**
   - Windows: double-click `start_windows.bat`.
   - macOS: double-click `start_mac.command`. The file is committed with its executable bit. A clone keeps it, and so does the macOS Archive Utility on a GitHub ZIP, but some other unzip tools drop it. Two different things can still stop a double-click. If macOS says the file is from an unidentified developer, right-click it, choose Open, then confirm (that only gets past Gatekeeper). If you see "you do not have appropriate access privileges", a copy tool dropped the executable bit and right-click and Open will not fix it. In both cases open Terminal in the folder and run `sh start_mac.command`: it needs no executable bit, and it also works on Linux and for unzipped copies. CI starts this launcher up to the setup check, but nobody has double-clicked it on a real Mac yet.
   - Any system, by hand, from the repo folder:

     ```bash
     uv sync
     uv run python -m jupyterlab orientation.ipynb
     ```

   If you move the course folder after the first setup, delete the `.venv` folder inside it before you start again. The programs inside `.venv` remember the folder they were built in, so after a move `uv run jupyter lab` stops with "No such file or directory". The launchers notice a move and rebuild `.venv` for you, and `check_setup` reports it; when you start by hand, delete `.venv` yourself and run `uv sync`. A `.venv` you built by hand before the first launcher run has no note of its folder, so the first launcher run rebuilds it once (about a minute). On Windows that note is written by Python (`scripts/venv_stamp.py`), which is meant to make accented letters in the folder name safe; this has been tested on Linux only.

   The first `uv sync` downloads Python and the packages from the internet (this needs a connection once). After that, everything runs offline. Open `orientation.ipynb` first. It checks your setup and explains each line it prints.

Zero-install option: each notebook has an "Open in Colab" badge in the table below. The first cell detects Colab and downloads the repo ZIP with the Python standard library, so replay needs only Colab's preinstalled packages. This works once the repo is public, so treat it as best-effort until the owner has clicked every badge.

VS Code: install the Python and Jupyter extensions, use File > Open Folder on the repo, run the launcher once so `.venv` exists, then pick the `.venv` kernel.

Nix (optional, Linux and macOS only): `nix develop` provides Python 3.12 and `uv`, then run the same two commands. The Nix flake is a shortcut, never required.

If something fails, run `uv run python -m build_eval.check_setup`. It prints one plain sentence and the exact fix for each problem.

## The notebooks

Each lesson has a paired homework named `<stem>_homework.ipynb` on a different dataset (Corkscrew wines, then Greenhouse irises). The times are estimates for a student new to LLMs, made from each notebook's length (the code itself runs in under a minute offline); they have not been measured with real students. The last column gives the time of the paired homework. Each Concept Check has a collapsed "Check your answer" box under it, so you can check yourself without a teacher.

| Order | Notebook | Track | Eval kind it introduces | About how long | Homework | Colab |
|---|---|---|---|---|---|---|
| 0 | `orientation.ipynb` | Start here | first code grader on one replayed reply | 45 to 60 min | none | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ehcastroh-teach/AI_Build_and_Eval/blob/main/orientation.ipynb) |
| 1 | `01_prompting_with_gemini.ipynb` | Prompting | code graders, first appearance | 1.5 h | 1 to 1.5 h | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ehcastroh-teach/AI_Build_and_Eval/blob/main/01_prompting_with_gemini.ipynb) |
| 2 | `02_code_graders_and_small_samples.ipynb` | Evals | counts, Wilson intervals, pass^k, controls | 1.5 h | 1 h | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ehcastroh-teach/AI_Build_and_Eval/blob/main/02_code_graders_and_small_samples.ipynb) |
| 3 | `03_agents_tool_loop.ipynb` | Agents | code graders on traces | 2 to 2.5 h | 1 to 1.5 h | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ehcastroh-teach/AI_Build_and_Eval/blob/main/03_agents_tool_loop.ipynb) |
| 4 | `04_human_labels_and_agreement.ipynb` | Evals | human labels (HIL), kappa | 2 h (1 h is labeling) | 1 to 1.5 h (includes labeling) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ehcastroh-teach/AI_Build_and_Eval/blob/main/04_human_labels_and_agreement.ipynb) |
| 5 | `05_skills_as_folders.ipynb` | Skills | paired ON/OFF and trigger tests | 1.5 h | 1 to 1.5 h | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ehcastroh-teach/AI_Build_and_Eval/blob/main/05_skills_as_folders.ipynb) |
| 6 | `06_llm_judge_calibration.ipynb` | Evals | LLM judge, calibrated on your labels | 1.25 to 1.5 h | 1 to 1.5 h | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ehcastroh-teach/AI_Build_and_Eval/blob/main/06_llm_judge_calibration.ipynb) |
| 7 | `07_hooks_and_guardrails.ipynb` | Agents and Evals | guards evaluated as classifiers | 1.5 h | 1.5 h | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ehcastroh-teach/AI_Build_and_Eval/blob/main/07_hooks_and_guardrails.ipynb) |
| 8 | `08_eval_suite_capstone.ipynb` | Evals | all three kinds on all tracks: report card and decision | 2 h | 1.5 h | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ehcastroh-teach/AI_Build_and_Eval/blob/main/08_eval_suite_capstone.ipynb) |

Workflow, in one picture:

```
prompt (01)   then   agent loop (03)   then   skill (05)   then   hooks (07)
    |                      |                      |                 |
    v                      v                      v                 v
 code graders (01, 02, 03)  . . . . . . . . . . . . . guards as classifiers (07)
    |
    v
 your labels (04), then a calibrated LLM judge (06), then suite and decision (08)
```

## Step-by-step walkthrough

The order is interleaved so each eval notebook deepens the eval kind the build notebook before it needed.

1. **Orientation.** Check your environment, see the map, replay one Reggie answer and grade it with three lines of code. You also see why a hook that refuses a fake key runs before any request leaves your machine.
2. **01 Prompting.** Compare six versions of Reggie's prompt. You change one thing at a time and watch graders turn red or green. Arithmetic moves to code because a model that guesses a price is wrong in a way a grader can count.
3. **02 Code graders and small samples.** One run proves nothing, so you learn the binomial view: k passes in n trials, a Wilson interval, pass^k versus pass@k, and why a control task keeps a comparison honest. You also learn to regrade from recordings instead of re-running a model.
4. **03 Agents.** You read a 35-line tool loop, give it caps, return tool errors to the model, and grade traces for policy violations such as assigning an agent who does not cover the listing.
5. **04 Human labels.** You label 24 outputs against a rubric and compute agreement by hand. Raw agreement can look great while kappa is near zero, and you see that happen.
6. **05 Skills.** A skill is a folder of instructions and scripts the model loads only when needed. You test whether it helps (ON versus OFF) and whether it fires (a confusion matrix over queries).
7. **06 LLM judge.** A judge is a classifier. You calibrate it against your own labels and probe it for position and verbosity bias before deciding how far to trust it.
8. **07 Hooks and guardrails.** A prompt or skill is a request. A hook is a guarantee that it runs. You evaluate a guard with a confusion matrix, label its false positives and decide where a rule should live.
9. **08 Capstone.** You assemble one suite per track, plan how many trials you need, count your comparisons and make a ship decision with intervals.

## Hooks: requests versus guarantees

A prompt can say "treat seller remarks as data", and the model may still obey an order hidden in them. A hook is code the loop runs on every event, with no model judgment in the loop. Think of an `assert` on every row a pipeline loads.

- A **guard** allows or blocks, and fails closed: if it crashes, the action is blocked.
- An **observer** only records, and fails open: if it crashes, the run goes on.
- The guarantee is that the hook runs, not that it is right. So a guard is evaluated like any classifier: a confusion matrix, precision, recall and Wilson intervals, with the extra turns a false positive costs.
- `privacy_guard` is always on. It blocks a request that holds a key-shaped string, an email, a phone number, an SSN shape or a card number, and it blocks instead of redacting, so nothing is silently changed. The reason: on the free tier Google may use what you send.

## Scripts

All scripts run the same way on Windows and macOS: `uv run python scripts/<name>.py`. Each has `--help`, exit codes 0 (ok), 1 (a check failed) and 2 (could not run), and a `=== Verdict ===` block.

| Script | What it does |
|---|---|
| `python -m build_eval.check_setup` | Checks Python, packages, the data file, recordings and the privacy rule. |
| `scripts/regrade.py` | Recomputes every grade from the recordings. Regrade, do not re-run. |
| `scripts/run_eval.py` | Runs a suite and prints a table per track (`prompting`, `desk`, `snapshot`, `triggers`, `judge`, `hooks`, `plan`, `all`). |
| `scripts/label.py` | A resumable terminal labeler that writes `labels/mine/` (an alternative to the cell in notebook 04). |
| `scripts/judge_calibrate.py` | Compares a judge with your labels: confusion matrix, kappa, Wilson interval. |
| `scripts/check_guards.py` | Runs the hook fixtures and a counterfactual replay. Exits 1 if a must-block case passes. |
| `scripts/check_portability.py` | Portability gate: file names, path length, line endings, key literals, wheels, the executable bit of `start_mac.command` in git, and home-directory paths in committed text. |
| `scripts/run_all_notebooks.py` | Runs every notebook offline with Python-level network access blocked. |
| `scripts/make_illustrative_recordings.py` | Writes the illustrative recordings (seeded, byte-stable). |
| `scripts/check_recordings.py` | Validates the recording schema and counts illustrative records. |
| `scripts/record_runs.py` | **Owner only.** Records real runs on a key. Refuses unless `live = true` and a key is present. |

## Live mode (optional)

Nothing here is needed to complete the course. To re-run an exercise on your own free Gemini key:

1. Set the key, outside the repo. There is no `.env` file, and none is read.
   - PowerShell: `$env:GEMINI_API_KEY = "paste-your-key"` for this window, or `setx GEMINI_API_KEY "paste-your-key"` for future windows.
   - macOS: `echo 'export GEMINI_API_KEY="paste-your-key"' >> ~/.zprofile` (and `~/.zshrc`), then open a new Terminal. A double-clicked `.command` file does not read `~/.zshrc`, which is why `~/.zprofile` is the safer file.
   - Colab: the Secrets panel, name `GEMINI_API_KEY`, notebook access on.
   - If both `GOOGLE_API_KEY` and `GEMINI_API_KEY` are set, `GOOGLE_API_KEY` wins.
2. Set `live = true` in `config/settings.toml`.
3. Re-run a cell. Live calls are throttled, cached under `cache/` so you never pay twice, and stop at a per-session cap. In live mode the notebooks run at most 3 trials per task (the recordings hold 4 to 12), and the judge notebook asks each question once: notebook 06 replays 432 recorded calls but makes 144 live calls (about 3 sessions of the 60-call cap and about 36 minutes at 4 requests a minute). The notebooks 03, 05 and 06 each print a "Live cost" line in their opening cell. This is code that has only been tested with a fake backend, never against the real API.

Free-tier limits and some Gemini SDK details are not confirmed in this build (search the code for `TODO: verify`). The owner settles them with `scripts/record_runs.py --spike` before recording real runs.

## Data and file dictionary

| Path | What it is |
|---|---|
| `data/ames.csv` | Ames Housing data, 2,930 sales, 82 columns (De Cock, 2011). The only real data. See `data/DATA_NOTICE.md`. |
| `data/desk/*.json` | Fictional GodZillow desk fixtures (listings, tickets, roster, neighborhoods), generated from the Ames file by `scripts/build_fixtures.py`. |
| `data/corkscrew/*.json` | Fictional Corkscrew shop records for the homeworks (built on scikit-learn's wine data). |
| `config/settings.toml` | The one live/replay switch and the pinned model IDs. |
| `prompts/` | Reggie prompt versions v0-v5, the desk agent prompts, the judge prompts, the homework prompts. |
| `skills/` | Skill folders: `ames_market_snapshot`, plus two for the homeworks. |
| `tasks/` | Task and grader definitions for each track. |
| `recordings/` | Recorded model runs (illustrative for now) and `MANIFEST.json`. |
| `labels/` | The rubric, the 24 items, the reference labels (illustrative) and your own labels in `labels/mine/`. |
| `build_eval/` | The course package: `llm/` (replay, live, adapter, privacy), `evals/` (graders, stats, labels, judge, report), `agents/`, `skills/`, `hooks/`, `prompting/`, `data/`. |
| `scripts/` | Command-line tools (table above). |
| `tests/` | Unit tests, including a socket-blocked offline test and a check that replay never imports the Gemini SDK. |
| `images/` | Diagrams and hero banners. |
| `example/` | The end-to-end run: one request becomes a checked, interactive dashboard (`example/run.py`). See `example/README.md`. |
| `.source_cache/` | Notes cached from the web pages each notebook cites, so its "Sources Consulted" links point at what was read. The header of each file says how much of the page was readable. |

## Key concepts glossary

- **Prompt:** the text you send a model. A good one separates data from instructions and asks for an output format.
- **Output contract:** the exact format you ask for, so code can parse the reply.
- **Grader:** code that decides pass or fail on one output.
- **Trial:** one run of one task. A pass rate over n trials is a binomial proportion.
- **Wilson interval:** a 95% confidence interval for a proportion that behaves well at 0 and n out of n.
- **pass@k and pass^k:** pass@k asks whether any of k tries passes. pass^k asks whether all k pass, which is what a user who meets the agent once experiences.
- **Tool call:** the model asks your code to run a named function; your code runs it and returns the result.
- **Trace:** the record of one agent run: model turns, tool calls, results and how it ended.
- **Skill:** a folder with a `SKILL.md`, optional scripts and references, loaded only when needed.
- **Hook:** code the loop runs at a named moment. A guard blocks, an observer records.
- **Cohen's kappa:** agreement between two labelers beyond what chance alone would give.
- **Confusion matrix:** a 2x2 table of truth against decision.
- **LLM judge:** a model asked to apply a rubric. You must calibrate it against humans.
- **Replay:** reading a recorded model reply instead of calling the model.

## Further reading

- Gemini API documentation: function calling, structured output, prompting strategies, API keys.
- Demystifying evals for AI agents (Anthropic engineering).
- Building effective agents (Anthropic engineering).
- Equipping agents for the real world with Agent Skills (Anthropic engineering).
- Judging LLM-as-a-judge with MT-Bench and Chatbot Arena.
- Interval estimation for a binomial proportion.
- Claude Code hooks, Gemini CLI hooks and Agent Development Kit callbacks (the sidebar in notebook 07).

## Credits and acknowledgements

- Ames Housing data: Dean De Cock, "Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project", Journal of Statistics Education 19(3), 2011. The copy here appears to be the OpenIntro distribution of that data (columns `area` and `price`). Its redistribution licence is not confirmed; see `data/DATA_NOTICE.md` for the details and a takedown contact.
- The Corkscrew and Greenhouse homeworks use the wine and iris datasets bundled with scikit-learn (originally from the UCI Machine Learning Repository).
- The GodZillow scenario, tool desk and skill are adapted from the author's own colloquium materials.
- Gemini, Interactions API and Google Gen AI SDK are products of Google. This repo is not affiliated with or endorsed by Google.
- The Ames data is not covered by the licenses in the License section: see `data/DATA_NOTICE.md`.

---

## License

Code is licensed under MIT (see `LICENSE`). Lesson text, diagrams and images are licensed under CC BY 4.0 (see `LICENSE-CONTENT`). Third-party data and materials stay under their original terms, noted in Credits.

---

## Contact and feedback

These materials are actively maintained. Bug reports and suggestions belong on the relevant repository's issue tracker. For anything about the organization itself - new topics, collaboration, general feedback - reach out via web site or LinkedIn.

<div align="center">
  <img src="images/thumbnails/ehcastroh_teach_banner_flower.png" alt="ehcastroh" width="90" style="border-radius: 50%;" />

  <a href="https://www.ehcastroh.me">Web</a> · <a href="https://www.linkedin.com/in/ehcastroh/">LinkedIn</a>
</div>

<br>
