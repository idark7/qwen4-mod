#!/bin/sh
# Qwen 4 Mod: one command to install and start, on macOS, Linux and Android (Termux).
#
#   ./install.sh                 install (the first time) or start (afterwards)
#   ./install.sh --reconfigure   change the setup
#   ./install.sh --help          all options
#
# Without a copy of the app next to it (for example piped from curl), it downloads the app
# into ~/Qwen4-Mod first, from the latest release. Set QWEN4_MOD_DIR or QWEN4_MOD_REPO to change where from or to.
set -eu

REPO="${QWEN4_MOD_REPO:-https://github.com/idark7/qwen4-mod.git}"
DEST="${QWEN4_MOD_DIR:-$HOME/Qwen4-Mod}"

say() { printf '%s\n' "$*"; }
fail() { say "$*" >&2; exit 1; }

# Questions read from the keyboard even when this script itself arrives through a pipe.
if (: </dev/tty) 2>/dev/null; then TTY=/dev/tty; else TTY=; fi
ask_yes() {
  [ -n "$TTY" ] || return 0
  printf '%s [Y/n] ' "$1" >"$TTY"
  read -r answer <"$TTY" || answer=
  case "$answer" in [nN]*) return 1 ;; *) return 0 ;; esac
}

# 1. Find the app folder, or download the app.
APP=
case "$0" in
  */*) [ -f "$0" ] && APP=$(cd "$(dirname "$0")" && pwd) ;;
  *) [ -f "./$0" ] && APP=$(pwd) ;;
esac
if [ -z "$APP" ] || [ ! -f "$APP/installer.py" ]; then
  if [ -f "$DEST/installer.py" ]; then
    APP="$DEST"
    if command -v git >/dev/null 2>&1 && [ -d "$DEST/.git" ]; then
      git -C "$DEST" pull --ff-only --quiet 2>/dev/null || say "Could not update $DEST. Using the copy you have."
    fi
  else
    say "Downloading Qwen 4 Mod into $DEST…"
    # The latest release first (each download is counted on the release page), then the main branch.
    BASE="${REPO%.git}"
    mkdir -p "$DEST"
    fetched=
    for ARCHIVE in "$BASE/releases/latest/download/qwen4-mod.tar.gz" "$BASE/archive/refs/heads/main.tar.gz"; do
      if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$ARCHIVE" | tar -xz -C "$DEST" --strip-components 1 2>/dev/null && fetched=1 && break
      elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$ARCHIVE" | tar -xz -C "$DEST" --strip-components 1 2>/dev/null && fetched=1 && break
      else
        fail "curl or wget is needed to download Qwen 4 Mod."
      fi
    done
    [ -n "$fetched" ] && [ -f "$DEST/installer.py" ] || fail "Could not download Qwen 4 Mod from $BASE."
    APP="$DEST"
  fi
fi
cd "$APP"

# 2. Find Python 3.10 or later, and offer to install it if there is none.
find_python() {
  for candidate in python3.13 python3.12 python3.11 python3.10 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
      command -v "$candidate"; return 0
    fi
  done
  return 1
}

install_python() {
  if [ -n "${PREFIX:-}" ] && case "$PREFIX" in *com.termux*) true ;; *) false ;; esac; then
    ask_yes "Python 3.10+ is needed. Install it with pkg?" && pkg install -y python git && return 0
  elif [ "$(uname -s)" = Darwin ]; then
    if command -v brew >/dev/null 2>&1; then
      ask_yes "Python 3.10+ is needed. Install it with Homebrew?" && brew install python@3.12 && return 0
    else
      say "Python 3.10 or later is needed. Opening the download page: https://www.python.org/downloads/macos/"
      open "https://www.python.org/downloads/macos/" 2>/dev/null || true
      fail "Install Python, then run this again."
    fi
  else
    if command -v apt-get >/dev/null 2>&1; then set -- sudo apt-get install -y python3 python3-venv
    elif command -v dnf >/dev/null 2>&1; then set -- sudo dnf install -y python3
    elif command -v pacman >/dev/null 2>&1; then set -- sudo pacman -S --needed --noconfirm python
    elif command -v zypper >/dev/null 2>&1; then set -- sudo zypper install -y python3
    elif command -v apk >/dev/null 2>&1; then set -- sudo apk add python3
    else fail "Python 3.10 or later is needed. Install it with your package manager, then run this again."
    fi
    ask_yes "Python 3.10+ is needed. Install it now with: $*?" && "$@" && return 0
  fi
  fail "Python 3.10 or later is needed. Install it, then run this again."
}

PY=$(find_python) || { install_python; PY=$(find_python) || fail "Python 3.10+ is still not available. Open a new terminal and try again."; }

# Debian and Ubuntu ship Python without venv.
if [ ! -x "$APP/.venv/bin/python" ] && ! "$PY" -c 'import venv, ensurepip' 2>/dev/null; then
  if command -v apt-get >/dev/null 2>&1; then
    VERSION=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    ask_yes "Python's venv module is missing. Install python$VERSION-venv?" &&
      { sudo apt-get install -y "python$VERSION-venv" || sudo apt-get install -y python3-venv; } ||
      fail "Install python3-venv, then run this again."
  else
    fail "Python's venv module is missing. Install it with your package manager, then run this again."
  fi
fi

# 3. Hand over to the installer, which asks its questions on the keyboard.
if [ -t 0 ] || [ -z "$TTY" ]; then
  exec "$PY" "$APP/installer.py" "$@"
fi
exec "$PY" "$APP/installer.py" "$@" <"$TTY"
