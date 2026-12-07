#!/bin/sh
# start_mac.command - one double-click start for macOS (also works on Linux).
#
# What it does, in order:
#   1. Moves to the folder this file lives in.
#   2. Warns if the folder path is long (very long paths can break the
#      Python environment). If the folder was moved since the last run it
#      deletes the old .venv so the environment is rebuilt for the new place
#      (the scripts inside .venv remember the folder they were built in).
#   3. Finds uv (the tool that installs Python and the packages). If uv is
#      missing it asks you Y or N and then runs the OFFICIAL uv installer.
#   4. uv sync --frozen        installs the exact packages in uv.lock.
#   5. python -m build_eval.check_setup   checks that everything works.
#   6. python -m jupyterlab orientation.ipynb   opens the first notebook.
# No key and no account are needed. The course runs offline from recordings.
#
# Two different things can stop a double-click on a Mac:
#   - Gatekeeper: a file that came from a ZIP download or a browser is
#     "quarantined" and macOS may refuse it with a message about an
#     unidentified developer. Right-click (or Control-click) this file, choose
#     Open, then click Open in the dialog. You only have to do this once.
#   - The executable bit: this file is committed with it. A clone keeps it, and
#     so does macOS Archive Utility on a GitHub ZIP; some other unzip tools
#     drop it. If yours did, you see "you
#     do not have appropriate access privileges", and right-click > Open does
#     NOT fix that. Use the fallback below, which needs no executable bit.
# The fallback that always works:
#   Open Terminal, type   sh   then a space, drag this file into the Terminal
#   window, and press Return. Or cd to this folder and run:
#       sh start_mac.command
# CI ran this up to the setup check on 2026-12-07, but nobody has double-clicked it on a real Mac yet (see the README).
#
# The uv installer command below was checked against
# https://docs.astral.sh/uv/getting-started/installation/ on 2026-12-07.
# Re-check it there if the install step ever fails.
#
# Line endings must stay LF and the script must stay plain POSIX sh (no
# bash-only features), because macOS runs it with sh.

# Pause so a double-clicked Terminal window does not vanish before you can
# read the message. Always called with a message and an exit code.
finish() {
    printf '\n%s\n' "$1"
    printf 'Press Return to close this window.'
    read _ignored
    exit "$2"
}

# Folder of this script. cd -P resolves a symlinked path to the real folder.
SCRIPT_DIR=$(cd "$(dirname "$0")" 2>/dev/null && pwd -P) || finish "Could not find the folder this script is in." 1
cd "$SCRIPT_DIR" || finish "Could not open the folder $SCRIPT_DIR." 1

echo "Starting AI Build and Eval from: $SCRIPT_DIR"

# Long paths can break the Python environment. 80 characters is the warning line.
if [ "${#SCRIPT_DIR}" -gt 80 ]; then
    echo ""
    echo "WARNING: this folder path is ${#SCRIPT_DIR} characters long (more than 80)."
    echo "A long path can cause strange errors. If setup fails, move this folder to"
    echo "a short place such as your home folder (for example ~/build_eval) and run this"
    echo "file again from there. The old .venv folder is rebuilt for the new place"
    echo "automatically; if you start by hand instead, delete .venv first."
fi

# The scripts inside .venv (jupyter, pytest) hold the absolute path of the folder
# they were built in, so a moved folder leaves them broken. Remember the folder
# in .venv/course_folder.txt and rebuild the environment when it changes.
STAMP=".venv/course_folder.txt"
if [ -d .venv ]; then
    if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$SCRIPT_DIR" ]; then
        echo ""
        echo "The Python environment (.venv) was built for another folder or by hand,"
        echo "so it is being rebuilt for this one. This takes a minute."
        rm -rf .venv || finish "Could not delete the old .venv folder. Close JupyterLab, delete the .venv folder yourself and run this file again." 1
    fi
fi

# Common places where the uv installer puts uv, in case the PATH is not set up
# (a double-clicked .command file does not read ~/.zshrc).
PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PATH

if ! command -v uv >/dev/null 2>&1; then
    echo ""
    echo "uv is not installed. uv is the tool that installs Python 3.12 and the"
    echo "packages this course needs. It is safe, free and installs in your home"
    echo "folder (no administrator password)."
    printf 'Install uv now from astral.sh? [Y/N] '
    read answer
    case "$answer" in
        [Yy]*) ;;
        *) finish "uv was not installed, so setup stopped. Install it from https://docs.astral.sh/uv/getting-started/installation/ and run this file again." 1 ;;
    esac
    # Official standalone installer for macOS and Linux (checked 2026-12-07).
    curl -LsSf https://astral.sh/uv/install.sh | sh
    if ! command -v uv >/dev/null 2>&1; then
        finish "The uv install did not finish. Open a new Terminal window and run this file again, or follow https://docs.astral.sh/uv/getting-started/installation/" 1
    fi
fi

echo ""
echo "Using $(uv --version)"

echo ""
echo "Step 1 of 3: installing the course packages (first run takes a few minutes)..."
uv sync --frozen || finish "uv sync failed. Read the message above. If it mentions a network error, check your internet connection and run this file again." 1
if [ -d .venv ]; then
    printf '%s\n' "$SCRIPT_DIR" > "$STAMP"
fi

echo ""
echo "Step 2 of 3: checking your setup..."
uv run python -m build_eval.check_setup || finish "The setup check found a problem. Read the message above, fix it, and run this file again." 1

# CI sets COURSE_SKIP_JUPYTER so a test can run steps 1 and 2 without opening JupyterLab.
if [ -n "$COURSE_SKIP_JUPYTER" ]; then
    echo "COURSE_SKIP_JUPYTER is set: stopping after the setup check."
    exit 0
fi

echo ""
echo "Step 3 of 3: opening JupyterLab on orientation.ipynb. Leave this window open"
echo "while you work. Press Control-C in this window to stop JupyterLab."
uv run python -m jupyterlab orientation.ipynb || finish "JupyterLab stopped with an error. Read the message above." 1
