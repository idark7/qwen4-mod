<div align="center">

# QwenUp

### Your Qwen4. Your GPU. Your rules.

One command runs Qwen4 your way. You set how many layers run on the GPU or CPU, how much context to load (up to 1M tokens) and which model, and see the memory cost first.<br>It auto-detects your hardware and plugs into Claude Code, Codex and every coding agent. Free, private, open source.

[![License: MIT](https://img.shields.io/badge/license-MIT-6ff0c2.svg)](LICENSE)
[![Tests](https://github.com/idark7/qwenup/actions/workflows/checks.yml/badge.svg)](https://github.com/idark7/qwenup/actions/workflows/checks.yml)
![Platforms](https://img.shields.io/badge/macOS%20%C2%B7%20Windows%20%C2%B7%20Linux-supported-0b1214)
![GPUs](https://img.shields.io/badge/Metal%20%C2%B7%20CUDA%20%C2%B7%20ROCm%20%C2%B7%20Vulkan-auto--detected-0b1214)
[![Downloads](https://img.shields.io/github/downloads/idark7/qwenup/total?label=downloads&color=6ff0c2)](https://github.com/idark7/qwenup/releases)
[![GitHub stars](https://img.shields.io/github/stars/idark7/qwenup?style=social&label=Star)](https://github.com/idark7/qwenup/stargazers)

[Website](https://sudipta.uk/qwenup/) · [Install](#one-click-install) · [Coding agents](#connect-your-coding-agents) · [Troubleshooting](#troubleshooting)

<img src="docs/images/dashboard.webp" alt="QwenUp dashboard: detected hardware, model picker, offload and context sliders, live memory forecast" width="900">

</div>

### Install in one line

```sh
curl -fsSL https://raw.githubusercontent.com/idark7/qwenup/main/install.sh | sh
```

```powershell
irm https://raw.githubusercontent.com/idark7/qwenup/main/install.ps1 | iex
```

The first line is for macOS, Linux and Android (Termux), the second for Windows PowerShell. A short guided setup detects your system and graphics card, confirms them with you, and asks before installing anything.

---

QwenUp checks what your machine can handle, downloads a Qwen4 model that fits, runs it with llama.cpp, and connects it to Codex, Claude Code, OMP, Hermes, Pi, OpenCode or any OpenAI-compatible app. Everything runs locally on your machine.

| You want to… | QwenUp does it |
| --- | --- |
| **Control the load** | **GPU or CPU, layer by layer:** a slider moves expert layers between GPU and system memory, from 0 (all GPU) to all 40 on the CPU. **Context:** choose the length up to 1M tokens, with an optional 8-bit cache to fit more. **Model:** pick the exact Qwen4 download and quantization. A live memory forecast updates as you move each control, before anything loads. |
| **Stay private** | Asks before it installs anything. Runs on your machine and nothing leaves it. |
| **Find a model that fits** | Reads your RAM, free disk and GPU, then suggests a Qwen4 download your machine can actually run. |
| **Download it** | Downloads every file and shard with pause and resume, and checks them when the publisher lists checksums. Or copy the links for your own downloader. |
| **Run it** | Shows a live memory forecast while you choose the context size and offload. Then load the model, chat in the browser or run a benchmark. |
| **Stay current** | A banner tells you when a new QwenUp is out. One click installs it, checks it and restarts the dashboard, keeping your models, settings and agents. Another click updates llama.cpp to the newest official build for your GPU and keeps the old build so you can switch back. |
| **Use it with your agents** | Gives you one stable API model ID (`qwen4-mod`) and sets up your coding agents for you. Their settings stay in sync with the loaded model. |

<p align="center"><img src="docs/images/cpu-gpu-offload.gif" alt="Moving the CPU expert layers slider from all GPU to all CPU while the memory forecast updates" width="900"><br>
<sub>Move expert layers between GPU and CPU: the GPU estimate drops from 21.4 GiB (all GPU) to 3.4 GiB (all CPU) before anything loads.</sub></p>

<table><tr>
<td width="50%"><img src="docs/images/model-picker.webp" alt="Hugging Face model picker rating each Qwen4 download for this device"></td>
<td width="50%"><img src="docs/images/coding-agents.webp" alt="Coding agents panel with local API details and agent sync"></td>
</tr><tr>
<td align="center"><sub>Every Qwen4 download, rated for your machine</sub></td>
<td align="center"><sub>Your coding agents, on your GPU</sub></td>
</tr></table>

**Jump to:** [One-click install](#one-click-install) · [FAQ](#faq) · [Manual install](#manual-install) · [First run](#first-run) · [Coding agents](#connect-your-coding-agents) · [Long tasks](#long-agent-tasks-without-losing-work) · [Troubleshooting](#troubleshooting) · [Options](#command-line-options)

---

## One-click install

Download this repository (**Code → Download ZIP**, then extract it), then:

| On | Do this |
| --- | --- |
| **Mac** | Double-click **`QwenUp.command`**. If macOS blocks it, right-click it and choose **Open**. |
| **Windows** | Double-click **`QwenUp.bat`**. |
| **Linux** | In a terminal in the app folder, run `./install.sh`. |

Or with one command in a terminal, from the app folder:

```sh
./install.sh          # Mac, Linux, Android (Termux)
```

```powershell
.\install.ps1         # Windows PowerShell
```

The installer guides you through five short steps:

1. **Your computer.** It detects your system, processor, memory and graphics card and asks you to confirm.
2. **How Qwen4 will run.** It recommends the right llama.cpp build for your hardware and lets you pick another:

   | Hardware | Builds offered |
   | --- | --- |
   | Mac with Apple Silicon | Metal |
   | Intel Mac | CPU |
   | NVIDIA GPU (Windows, Linux) | CUDA 13 or CUDA 12, chosen from your driver; Vulkan |
   | AMD GPU | ROCm, if installed; otherwise Vulkan |
   | Intel GPU or NPU | Vulkan, SYCL, OpenVINO |
   | Snapdragon (Windows on Arm, Linux, Android) | Adreno, Snapdragon, Vulkan |
   | Anything else | CPU, or a `llama-server` you built yourself |

3. **How you'll use Qwen4.** Chat only, or with your coding agents. It shows which agents are installed and sets up the ones you pick.
4. **Where to keep models.** Use the default folder or choose another drive.
5. **Review.** It shows the plan. Nothing is installed until you say yes.

Then it installs Python packages into a private `.venv`, downloads llama.cpp (checking every file against its published checksum), checks that the build runs and sees your GPU, adds a shortcut if you want one, and opens the dashboard.

**Afterwards**, use the same shortcut or command to start QwenUp. It skips setup once installed.

| To… | Run |
| --- | --- |
| Change the setup (another GPU build, agents, folder) | `./install.sh --reconfigure` |
| See what it detects, without changing anything | `./install.sh --dry-run` |
| Install without questions, using the recommendations | `./install.sh --yes` |
| Choose up front | `./install.sh --backend vulkan --agents codex,claude --models /data/models` |
| See every option | `./install.sh --help` |

On Windows, use `.\install.ps1` with the same options.

> [!NOTE]
> **No Python yet?** The installer offers to install it: Homebrew on Mac, winget on Windows, your package manager on Linux and `pkg` on Termux. Otherwise it opens the Python download page.
>
> **Installing from a URL:** the one-line commands at the top download the app into `~/QwenUp` (or `%USERPROFILE%\QwenUp`) and run the same installer. Git is not needed. Set `QWENUP_DIR` to install somewhere else.

---

## Manual install

Prefer to do each step yourself? Follow this section. Otherwise skip to [First run](#first-run).

---

## What you need

| | Requirement |
| --- | --- |
| **Computer** | A Mac (Apple Silicon recommended), Windows or Linux. |
| **Python** | Version **3.10 or later**. |
| **llama.cpp** | A recent build that supports Qwen4. Tested with [b13041](https://github.com/ggml-org/llama.cpp/releases/tag/b13041). Download the full archive, not just the executable. |
| **Memory** | Depends on the model. The Setup guide estimates the fit before you download. |
| **Disk space** | Enough for the full model, often tens of gigabytes. |

> [!NOTE]
> This repository holds the app only. You download the llama.cpp runtime and the model weights separately.

---

## Install on Mac

### Step 1 · Get the app

On GitHub, choose **Code → Download ZIP** and extract it (or use your clone). The right folder contains `qwenup.py` and `requirements.txt`.

### Step 2 · Check Python

Open **Applications → Utilities → Terminal** and run:

```sh
python3 --version
```

If it says 3.10 or higher, you're set. If not, install Python from [python.org/downloads/macos](https://www.python.org/downloads/macos/) and open a **new** Terminal window. If the installer includes **Install Certificates.command**, run it so Python can reach Hugging Face.

### Step 3 · Get llama.cpp

Check **Apple menu → About This Mac**:

| You see | Your Mac | Download |
| --- | --- | --- |
| **Chip**: Apple M1, M2, M3… | Apple Silicon | [macOS arm64 archive](https://github.com/ggml-org/llama.cpp/releases/download/b13041/llama-b13041-bin-macos-arm64.tar.gz) |
| **Processor**: Intel | Intel | [macOS x64 archive](https://github.com/ggml-org/llama.cpp/releases/download/b13041/llama-b13041-bin-macos-x64.tar.gz) |

Both builds need **macOS 13.3 or later**. Apple Silicon uses Metal for speed. On Intel, expect CPU inference, which is slower.

Extract the **whole** archive, move the folder inside the app folder and rename it **`runtime`**. You should end up with:

```text
QwenUp/
├── qwenup.py
├── requirements.txt
└── runtime/
    ├── llama-server      ← keep it beside its bundled libraries
    └── …
```

If extracting creates an extra subfolder, use the folder that directly contains `llama-server`.

### Step 4 · Start it

In Terminal, type `cd ` (with a space). Drag the app folder from Finder onto the window and press **Return**. Then run:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./runtime/llama-server --version
.venv/bin/python qwenup.py
```

Your browser opens **<http://127.0.0.1:8091/>**. If it doesn't, open that address yourself. Keep the Terminal window open while you use the app.

**Next time**, you only need:

```sh
.venv/bin/python qwenup.py
```

> [!TIP]
> If llama.cpp is somewhere else, add `--llama-server "/full/path/to/llama-server"`.

---

## Install on Windows or Linux

1. Extract this repository.
2. Install [Python 3.10 or later](https://www.python.org/downloads/).
3. Download and extract the full [llama.cpp archive](https://github.com/ggml-org/llama.cpp/releases) for your system and GPU.
4. From the app folder, run:

**Windows (PowerShell)**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe qwenup.py --llama-server "C:\path\to\llama-server.exe"
```

**Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python qwenup.py --llama-server "/path/to/llama-server"
```

You can leave out `--llama-server` if `llama-server` is on your PATH or in the app's `runtime/` folder.

---

## First run

The **Setup guide** opens automatically the first time. You can reopen it any time from the header.

1. **Check your hardware.** The guide shows your OS, CPU, RAM, free disk space and any GPU that llama.cpp detects. Without a runtime, it falls back to a CPU estimate.
2. **Pick a model.** The guide suggests Qwen4 downloads that fit your RAM and disk. Smaller files save memory but give lower-quality answers. If nothing fits, browse **Hugging Face** for smaller variants.
3. **Download it.** Click **Download**. The app fetches every part for you.
4. **Load it.** Apply the suggested settings, pick the model under **Local model** and click **Load model**. When you see **Qwen4 ready**, click **Open Chat** or **Run benchmark**.

That's it. You're running Qwen4 locally.

---

## Downloading models

- **Download** a result from **Hugging Face** or the **Setup guide**. The **Downloads** panel shows progress across all parts.
- **Pause, resume or delete** downloads. Partial downloads survive app restarts and resume from the last saved byte where the host allows it. Pause an active download before deleting it.
- **Checks:** files with a published SHA-256 are verified before they're marked complete. Files of the model that's loaded can't be deleted.
- **Your own downloader:** click **Copy links**. Save every part with its original filename, in one subfolder inside `models/`.
- **Existing model library:** start the app with `--models "/full/path/to/models"`.

A split model looks like this on disk:

```text
models/
└── Qwen4-35B-A3B-UD-IQ4_NL/
    ├── Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf
    ├── Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf
    └── mmproj-F16.gguf      ← optional, enables images
```

### Images (vision)

Put the publisher's matching projector, `mmproj-F16.gguf`, `mmproj-BF16.gguf` or `mmproj-F32.gguf`, next to the model. Then turn on **Vision** in **Advanced settings** and load (or reload) the model.

### Hugging Face sources

- The default source is [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- To use another repository, paste its URL or ID under **Custom repository** and click **Browse repository**. **All Qwen4 repositories** searches every publisher. **Refresh catalog** fetches fresh listings.
- The app remembers the last repository you browsed. It keeps a copy of the default catalog in `.qwen4-mod/hf-default-catalog.json`, so you can see it offline.
- **Gated or private models:** add a [read token](https://huggingface.co/docs/hub/security-tokens) under **Downloads → Hugging Face access**. The token lives in memory only and is cleared when the app exits. Copied links never contain it.

---

## Low-memory computers

The guide compares each model with your RAM budget and your free disk space.

- **8 GiB or more, but nothing fits in RAM:** the guide may offer the smallest variant that fits on disk as **Experimental CPU / SSD**.
- **Less than 8 GiB:** the guide tells you when no variant fits.

The low-memory profile uses a 64k context, 40 CPU expert layers, vision off and the memory guard on. **SSD-backed Engram loading** reads supported embedding tables from disk on demand. It does not move the whole model or the context cache to disk. Inference on 8 GiB is untested and may fail or be very slow. The guide saves these settings but doesn't load the model automatically.

---

## Connect your coding agents

### The fast way: let the dashboard set them up

1. Load a model.
2. Under **Coding agents → Launch an agent**, click **Set up** next to each agent you use: **Codex, Claude Code, OMP, Hermes, Pi, OpenCode**.
3. Click **Copy command** and run it in a Terminal in your project folder. Restart any agent that is already open.

   Codex starts able to edit and run commands in the project folder, and asks before anything wider. For Codex and Claude Code, **Copy full access** gives the same command with no approval prompts. The agent then runs every command and edits any file without asking, so use it only in projects you trust.

To set up or update several agents at once, use **Manage coding-agent configurations**.

Your normal agent setup is not touched. Codex, Claude Code and Pi run from their own settings folders inside the app's data, so your skills, plugins, hooks and MCP tools don't load into the local model. Those add thousands of tokens and make Qwen4 narrate its thinking. Hermes gets a separate `qwen4-mod` profile. OMP and OpenCode get a `qwen4-gguf` provider, and OMP and Pi start with thinking off. Each changed file gets a backup next to it.

> [!TIP]
> Codex, Claude Code and Pi start fresh in their own folders, so sign-ins and history from your normal setup don't appear there. They don't need a sign-in to use the local model.

> [!NOTE]
> OpenCode files with comments or trailing commas may need a manual edit.

### Any other app

Click **Copy API details** under **Coding agents** and paste the values into your app's custom provider settings.

| Setting | Value |
| --- | --- |
| **Base URL** (OpenAI-compatible) | `http://127.0.0.1:8080/v1` |
| **Base URL** (Anthropic Messages) | `http://127.0.0.1:8080` |
| **Model ID** | `qwen4-mod` |
| **API key** | Any placeholder, for example `local` |

The dashboard shows your actual port and context. Test the connection with:

```sh
curl http://127.0.0.1:8080/v1/models
```

The model ID stays `qwen4-mod` when you switch models, so you set it up once. It keeps the project's earlier name, Qwen 4 Mod, so setups made before the rename to QwenUp keep working, and so do the profile names and the `.qwen4-mod/` folder. If you used an earlier release, update the model ID once. For what the API supports, see the [llama.cpp server docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

### Changing the API port

Unload the model, enter a free **Inference API port** under **Coding agents** and click **Save port**. The new port is used from then on. Then click **Update existing configurations** so your agents use it too. A `--server-port` flag at startup overrides the saved port.

---

## Long agent tasks without losing work

Agents send their instructions, tools and the whole conversation with every request. If that grows beyond the model's **context**, the request fails and the agent can lose its work. QwenUp prevents this in three ways.

### 1. Enough context

Use **64k (65,536) tokens or more**. Agent prompts alone take 15–25k. The dashboard warns you below 64k, and Hermes won't start at 32k. Qwen4's context is cheap on memory: only 10 of its 40 layers keep a full attention cache.

### 2. Agents that know the limit, and compact in time

When the dashboard sets up an agent, it also gives it the loaded model's real limits:

| Agent | What gets set |
| --- | --- |
| **Codex** | `model_context_window`, plus `model_auto_compact_token_limit` at 75% of the context |
| **Claude Code** | `CLAUDE_CODE_MAX_CONTEXT_TOKENS` and `CLAUDE_CODE_MAX_OUTPUT_TOKENS` |
| **Hermes** | `model.context_length` |
| **OMP, Pi, OpenCode** | The provider's context window and output limit |

The reply limit is a quarter of the context, between 2,048 and 16,384 tokens, so there's always room for history.

**Keep agents in sync** is on by default. Each time a model finishes loading, the dashboard updates the agents you've already set up to the new context and port. It backs up each file it changes. It never adds an agent you haven't added yourself. Restart any agent that's open. If you turn it off, **Manage coding-agent configurations** shows **Update available** after a context change.

### 3. Working rules

The dashboard also gives agents short working rules:

- Break big tasks into steps and keep a checklist in `PROGRESS.md`.
- After an interruption, resume from the checklist instead of starting over.
- Write large files in parts of about 200 lines.

Codex and Hermes get the rules from their `qwen4-mod` profile. The Claude Code, OMP and Pi launch commands add the app's `working-rules.md`. Instructions you wrote yourself are never replaced. OpenCode has no per-model instructions, so ask for this approach in your prompt.

### Using another agent or app?

1. Load the model with **64k context or more**.
2. Set the app's context window to the same value and turn on its **auto-compact, summarise or memory** option if it has one.
3. Open **Coding agents → Long tasks: keep agents from losing their work** and click **Copy working rules**. Paste them into the app's system prompt, custom instructions or rules file (for example `AGENTS.md`). If there's no such setting, paste them at the start of your first message.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `python3: command not found`, or Python is too old | Install Python 3.10+ and open a new Terminal window. |
| `requirements.txt` or `qwenup.py` not found | You're in the wrong folder. `cd` into the app folder. Check with `ls` (Mac/Linux) or `Get-ChildItem` (PowerShell). |
| `llama-server` is missing, says `bad CPU type`, or a library is missing | Download the archive that matches your CPU and OS. Keep all extracted files together. Test with `./runtime/llama-server --version`. |
| A model stopped loading after a llama.cpp update | Click **Restore** under **Runtime activity** to go back to the build you used before. |
| Setup shows CPU only | Run `./runtime/llama-server --list-devices`. Install a build for your GPU, then restart QwenUp. |
| My model isn't in the list | Make sure the whole download is in the models folder shown in the dashboard. Keep split parts together with their original names. |
| Vision isn't available | Put the matching `mmproj-*.gguf` in the same folder as the model and make sure it finished downloading. |
| An agent loses its work and starts over | Load with 64k context or more, then click **Update existing configurations**. Launch Claude Code, OMP and Pi with the copied command so they get the working rules. |
| Load fails, or the computer slows down from memory pressure | Check the log path in **Runtime activity**. Try a smaller context, more CPU expert layers or a smaller model. Start with `--gpu-layers 0` to force CPU only (it still needs enough RAM). |
| Port 8091 or 8080 is already in use | Use other ports. See [Run two copies side by side](#run-two-copies-side-by-side). |
| The catalog won't refresh | Check your internet connection and Python's certificates. Models already on disk still work. |

---

## Everyday use

| To… | Do this |
| --- | --- |
| Start the app | `.venv/bin/python qwenup.py` from the app folder |
| Free model memory, keep the dashboard | Click **Unload** |
| Update llama.cpp | Unload the model, then click **Check for llama.cpp update** under **Runtime activity**, then **Update**. **Restore** puts the previous build back. |
| Quit everything | Press **Ctrl+C** in the Terminal running the app. This also stops its model. |
| See all options | `.venv/bin/python qwenup.py --help` |

Settings and logs are kept in `.qwen4-mod/` inside the app folder. The dashboard and API listen on `127.0.0.1` only, so other computers can't reach them.

### Command-line options

| Option | What it does | Default |
| --- | --- | --- |
| `--llama-server PATH` | Path to `llama-server` | `runtime/` folder or PATH |
| `--models DIR` | Model library folder | `models/` |
| `--data-dir DIR` | Settings and logs folder | `.qwen4-mod/` |
| `--port N` | Dashboard port | `8091` |
| `--server-port N` | Inference API port (overrides the saved port) | `8080` |
| `--gpu-layers N` | `auto`, `all`, a number, or `0` for CPU only | `auto` |
| `--no-browser` | Don't open the browser on start | off |

### Run two copies side by side

Give each copy its own ports and folders:

```sh
.venv/bin/python qwenup.py \
  --port 18091 --server-port 18080 \
  --data-dir portable-state --models portable-models
```

The dashboard then runs at <http://127.0.0.1:18091/> and the API on port `18080`.

---

## Testing and platform support

- Tested end to end on **Apple Silicon** Macs.
- The **Intel Mac** build is available but untested.
- GitHub Actions runs the smoke tests on macOS, Windows and Linux.
- iOS and Android are not supported.

Run the tests:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The tests use temporary files, local ports and a mock inference server. They leave a running model alone.

---

## FAQ

<details>
<summary><b>How do I run Qwen 4 (Qwen4) locally?</b></summary>

Run the one-line install for your system. It detects your GPU, installs the matching llama.cpp build, suggests a Qwen4 GGUF that fits your memory and opens the dashboard, where you download and load it. No manual llama.cpp build or command-line flags are needed.
</details>

<details>
<summary><b>Can I run Qwen4 on Windows, or on an NVIDIA, AMD or Intel GPU?</b></summary>

Yes. On Windows and Linux it picks CUDA 13 or 12 for NVIDIA (based on your driver), ROCm or Vulkan for AMD, SYCL, OpenVINO or Vulkan for Intel, and Adreno or Snapdragon builds for Qualcomm. On a Mac it uses Metal. Without a supported GPU it runs on the CPU.
</details>

<details>
<summary><b>Which Qwen4 quantization fits my GPU or RAM?</b></summary>

Open **Hugging Face** in the dashboard. Every Qwen4 GGUF is rated against your RAM and free disk, and the best fit is shown first as **Suggested for this device**. The memory forecast then shows what your context size and offload will use before you load.
</details>

<details>
<summary><b>How do I use a local Qwen4 model with Claude Code, Codex or OpenCode?</b></summary>

Pick your agents during setup, or click **Set up** next to an agent under **Coding agents → Launch an agent**, then **Copy command**. QwenUp writes a separate profile for each agent, pointing at the local OpenAI- and Anthropic-compatible API, and keeps its context limit in sync with the loaded model. Your normal agent settings are not changed. See [Connect your coding agents](#connect-your-coding-agents).
</details>

<details>
<summary><b>How is QwenUp different from Ollama or LM Studio?</b></summary>

QwenUp is built for running Qwen4 well for coding work. It uses the official llama.cpp builds for your exact GPU and updates them in one click. It shows the memory cost of every setting before you load, including CPU expert offload for MoE models, and it sets up your coding agents and keeps them in sync. It is a small, open-source Python app with no account and no telemetry.
</details>

<details>
<summary><b>How do I update llama.cpp?</b></summary>

Unload the model, open **Runtime activity**, and click **Check for llama.cpp update**, then **Update**. QwenUp downloads the newest official build for your GPU, checks it against GitHub's published SHA-256, makes sure it starts, and keeps the previous build so **Restore** can put it back.
</details>

<details>
<summary><b>Is it free and private?</b></summary>

Yes. QwenUp is MIT-licensed, has no telemetry or account, and listens on 127.0.0.1 only. Hugging Face tokens stay in memory. It goes online only to browse and download models from Hugging Face, to download llama.cpp, and to check for a llama.cpp update when you click the button.
</details>

---

## Contributing

Bug reports, hardware reports and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). The most useful thing you can share is the output of `./install.sh --dry-run` from your machine, so the installer learns about more hardware.

If QwenUp is useful to you, a ⭐ on GitHub helps other people find it.

## License and credits

[MIT](LICENSE) © [Sudipta Banerjee](https://sudipta.uk). Built on [llama.cpp](https://github.com/ggml-org/llama.cpp). Qwen is a trademark of Alibaba Cloud. QwenUp is an independent project and is not affiliated with Alibaba Cloud or the llama.cpp project.
