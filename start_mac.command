#!/bin/sh
# start_mac.command - one double-click start for macOS (also works on Linux).
#
# What it does, in order:
#   1. Moves to the folder this file lives in.
#   2. Warns if the folder path is long (very long paths can break the
#      Python environment).
#   3. Finds uv (the tool that installs Python and the packages). If uv is
#      missing it asks you Y or N and then runs the OFFICIAL uv installer.
#   4. uv sync --frozen        installs the exact packages in uv.lock.
#   5. python -m build_eval.check_setup   checks that everything works.
#   6. jupyter lab orientation.ipynb   opens the first notebook.
# No key and no account are needed. The course runs offline from recordings.
#
# macOS Gatekeeper: a file that came from a ZIP download or a browser is
# "quarantined" and a double-click may be refused with a message about an
# unidentified developer, or the file may not be executable at all. Three
# ways to start it anyway:
#   a) Right-click (or Control-click) this file, choose Open, then click Open
#      in the dialog. You only have to do this the first time.
#   b) Open Terminal, type   sh   then a space, drag this file into the
#      Terminal window, and press Return. No executable bit is needed.
#   c) In Terminal, cd to this folder and run:   sh start_mac.command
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

echo "Starting AI Prompts, Agents, Skills and Evals from: $SCRIPT_DIR"

# Long paths can break the Python environment. 80 characters is the warning line.
if [ "${#SCRIPT_DIR}" -gt 80 ]; then
    echo ""
    echo "WARNING: this folder path is ${#SCRIPT_DIR} characters long (more than 80)."
    echo "A long path can cause strange errors. If setup fails, move this folder to"
    echo "a short place such as your home folder (for example ~/build_eval) and run this"
    echo "file again from there."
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

echo ""
echo "Step 2 of 3: checking your setup..."
uv run python -m build_eval.check_setup || finish "The setup check found a problem. Read the message above, fix it, and run this file again." 1

echo ""
echo "Step 3 of 3: opening JupyterLab on orientation.ipynb. Leave this window open"
echo "while you work. Press Control-C in this window to stop JupyterLab."
uv run jupyter lab orientation.ipynb || finish "JupyterLab stopped with an error. Read the message above." 1
