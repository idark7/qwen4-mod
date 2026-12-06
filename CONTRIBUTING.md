# Contributing to Qwen 4 Mod

Thanks for helping. Every report from new hardware makes the installer smarter for the next person.

## Ways to help

- **Report your hardware.** Run `./install.sh --dry-run` (or `.\install.ps1 --dry-run` on Windows) and open a [hardware report](https://github.com/idark7/qwen4-mod/issues/new?template=hardware.yml), whether it worked or not.
- **Report a bug.** Open a [bug report](https://github.com/idark7/qwen4-mod/issues/new?template=bug.yml) with the dry-run output and the log path shown under **Runtime activity**.
- **Suggest a feature.** Open a [feature request](https://github.com/idark7/qwen4-mod/issues/new?template=feature.yml).
- **Send a pull request.** Small, focused changes are easiest to review.

## Development

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python qwen4-mod.py --llama-server /path/to/llama-server
```

- The app is plain Python (`qwen4-mod.py`, `agent_configs.py`, `downloads.py`) and one HTML page (`qwen4-mod.html`). There is no build step.
- `installer.py` uses only the standard library, because it runs before the app's environment exists.
- Add or update a test in `tests/` for every change. CI runs the tests on macOS, Windows and Linux.
- Keep user-facing text short and plain.

## Adding hardware to the installer

The llama.cpp downloads and their checksums are pinned in `ASSETS` and `CATALOG` in `installer.py`, and `options_for()` picks the recommendation. Add a case to `tests/test_installer.py` for any new hardware rule.
