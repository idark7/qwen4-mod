"""Cross-platform, loopback-only dashboard for local Qwen4 GGUF models."""
import argparse, base64, hashlib, json, os, pathlib, platform, re, shutil, signal, socket, subprocess, sys, threading, time, traceback
import urllib.request, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import psutil

from agent_configs import AGENT_MIN_CONTEXT, AGENTS, WORKING_RULES, AgentConfigs
from downloads import DownloadManager, REPO_PATTERN, open_hub
import app_update
import other_models
import runtime_update

FOLDER = pathlib.Path(__file__).resolve().parent
PAGE_FILE = FOLDER / 'qwenup.html'
DATA_DIR = FOLDER / '.qwen4-mod'
MODEL_DIR = FOLDER / 'models'
SERVER_LOG_FILE = DATA_DIR / 'llama-server.log'
SETTINGS_FILE = DATA_DIR / 'settings.json'
PAGE_PORT, DEFAULT_SERVER_PORT = 8091, 8080
SERVER_PORT = DEFAULT_SERVER_PORT
QWEN4_URL = f'http://127.0.0.1:{SERVER_PORT}'
MODEL_ID = 'qwen4-mod'
LAYER_COUNT = 40
DEFAULT_HF_REPO = 'unsloth/Qwen4-35B-A3B-GGUF'
HF_CATALOG_AGE = 15 * 60
data_file_lock = threading.Lock()
APPLE_SILICON = platform.system() == 'Darwin' and platform.machine() == 'arm64'
LOCAL_PROJECTOR_NAMES = ('mmproj-F16.gguf', 'mmproj-BF16.gguf', 'mmproj-F32.gguf')
file_action_lock = threading.Lock()
runtime_lock = threading.RLock()
runtime = None
runtime_command = ()
runtime_path = None
gpu_layers = 'auto'
downloads = None
GIB = 1024 ** 3


def preset(title, layers, context):
    return dict(title=title, cpuExpertLayers=layers, contextTokens=context, vision=True, compressedCache=True)


MAX_CONTEXT_TOKENS = 1048576
DEFAULT_SETTINGS = {
    'cpuExpertLayers': 40, 'contextTokens': 65536, 'vision': True, 'compressedCache': True,
    'preset': 'balanced', 'memoryGuard': True, 'modelKey': '', 'onboardingComplete': False, 'ssdOffload': False,
    'syncAgents': True,
}

# Only stop the child runtime when system memory remains low across several polls.
GUARD_FREE_PERCENT = 10
GUARD_CHECKS_IN_A_ROW = 3

state_lock = threading.Lock()
status = {'phase': 'idle', 'message': '', 'test': None, 'testRunning': False, 'guardEvents': [], 'guardError': None,
          'agentSync': None}


# ---------- settings and command ----------

def load_settings():
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding='utf-8'))
        if not isinstance(saved, dict):
            raise ValueError('Invalid settings file')
        settings = {**DEFAULT_SETTINGS, **{key: saved[key] for key in DEFAULT_SETTINGS if key in saved}}
        settings['onboardingComplete'] = saved.get('onboardingComplete', True) is True
        return settings
    except (OSError, ValueError):
        profile = recommend_profile(memory_facts(), machine_details())
        return {**DEFAULT_SETTINGS, **profile['settings']}


def whole_number(value, name):
    """An int from JSON (a number or a numeric string), or ValueError with a message the page can show."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f'{name} must be a number.')
    try:
        return int(float(value))
    except (ValueError, OverflowError):
        raise ValueError(f'{name} must be a number.') from None


def clean_settings(raw):
    """The saved settings with the valid parts of `raw` applied. Raises ValueError for a value that is not a number."""
    settings = load_settings()
    if isinstance(raw.get('ssdOffload'), bool): settings['ssdOffload'] = raw['ssdOffload']
    if isinstance(raw.get('onboardingComplete'), bool): settings['onboardingComplete'] = raw['onboardingComplete']
    if isinstance(raw.get('modelKey'), str): settings['modelKey'] = raw['modelKey']
    if 'cpuExpertLayers' in raw:
        settings['cpuExpertLayers'] = max(0, min(LAYER_COUNT, whole_number(raw['cpuExpertLayers'], 'Expert layers')))
    if 'contextTokens' in raw:
        context = whole_number(raw['contextTokens'], 'Context size')
        settings['contextTokens'] = max(4096, min(MAX_CONTEXT_TOKENS, context // 4096 * 4096))
    if 'compressedCache' in raw: settings['compressedCache'] = bool(raw['compressedCache'])
    if 'vision' in raw: settings['vision'] = bool(raw['vision'])
    if 'memoryGuard' in raw: settings['memoryGuard'] = bool(raw['memoryGuard'])
    if isinstance(raw.get('syncAgents'), bool): settings['syncAgents'] = raw['syncAgents']
    if raw.get('preset') in ('balanced', 'conservative', 'longContext', 'faster', 'custom'): settings['preset'] = raw['preset']
    return settings


def find_runtime(explicit=None):
    binary = 'llama-server.exe' if os.name == 'nt' else 'llama-server'
    if explicit:
        path = pathlib.Path(explicit).expanduser().resolve()
        return path if path.is_file() and os.access(path, os.X_OK) else None
    local = FOLDER / 'runtime' / binary
    if local.is_file() and os.access(local, os.X_OK):
        return local
    path = shutil.which(binary)
    return pathlib.Path(path).resolve() if path else None


def command_for(settings, model):
    command = [
        str(runtime_path), '-m', model['path'], '--alias', MODEL_ID,
        '--host', '127.0.0.1', '--port', str(SERVER_PORT), '--parallel', '1',
        '-c', str(settings['contextTokens']), '--gpu-layers', gpu_layers,
        '--lazy-mode', 'on' if settings.get('ssdOffload') else 'auto', '--reasoning', 'off',
        '--reasoning-effort', 'off',
        # Qwen's recommended sampling with thinking off. llama.cpp's defaults make Qwen4 think out loud in its answers.
        # A client that sends its own values still overrides these.
        '--temp', '0.7', '--top-p', '0.8', '--top-k', '20', '--min-p', '0', '--presence-penalty', '1.5',
    ]
    if settings.get('ssdOffload'):
        command += ['--load-mode', 'mmap', '-ot', 'per_layer_token_embd=CPU']
    if settings['vision'] and model['projectorPath']:
        command += ['--mmproj', model['projectorPath']]
    if settings['cpuExpertLayers']:
        command += ['--n-cpu-moe', str(settings['cpuExpertLayers'])]
    if settings['compressedCache']:
        command += ['-ctk', 'q8_0', '-ctv', 'q8_0']
    return command


def argument(args, flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


def settings_from_command_line(args):
    return {
        'cpuExpertLayers': int(argument(args, '--n-cpu-moe', '0')),
        'contextTokens': int(argument(args, '-c')),
        'vision': '--mmproj' in args,
        'compressedCache': argument(args, '-ctk') == 'q8_0',
        'ssdOffload': argument(args, '--lazy-mode') == 'on',
    }


def sysctl(name):
    try:
        return subprocess.check_output(['sysctl', '-n', name], text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def accelerator_devices():
    if runtime_path is None:
        return []
    try:
        result = subprocess.run([str(runtime_path), '--list-devices'], cwd=runtime_path.parent,
                                capture_output=True, text=True, timeout=6)
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode:
        return []
    devices = []
    for line in (result.stdout + '\n' + result.stderr).splitlines():
        match = re.fullmatch(r'\s*([A-Za-z0-9_-]+):\s+(.+?)\s+\((\d+) MiB,\s*\d+ MiB free\)\s*', line)
        if match and int(match[3]) > 0:
            devices.append({'backend': match[1], 'name': match[2], 'memoryGiB': round(int(match[3]) / 1024, 1)})
    return devices


def recommend_profile(memory, hardware):
    total = memory['totalGB']
    system_reserve = max(3, int(total * .18 + .99))
    # Coding agents need room for their own prompts and tools, so even small machines get an agent-ready context.
    # Qwen4 keeps a full attention cache in only 10 of its 40 layers, so this costs little memory.
    context = 65536 if total < 48 else 131072
    runtime_allowance = 2 if context <= 65536 else 3
    weight_budget = max(0, total - system_reserve - runtime_allowance)
    gpu_memory = max((device['memoryGiB'] for device in hardware['accelerators']), default=0)
    low_ram = total < 24
    if hardware['gpuLayers'] == '0' or not gpu_memory or low_ram:
        mode, layers = 'CPU', 40
    elif hardware['appleSilicon']:
        mode, layers = 'Unified-memory GPU', 28 if total < 48 else 18
    else:
        mode = 'Discrete GPU + CPU'
        layers = 34 if gpu_memory < 8 else 28 if gpu_memory < 16 else 20 if gpu_memory < 24 else 12
    return {
        'mode': mode, 'systemReserveGiB': system_reserve, 'runtimeAllowanceGiB': runtime_allowance,
        'weightBudgetGiB': round(weight_budget, 1), 'allowExperimental': total >= 8,
        'settings': {'cpuExpertLayers': layers, 'contextTokens': context, 'compressedCache': True,
                     'vision': not low_ram, 'memoryGuard': True, 'preset': 'balanced', 'ssdOffload': low_ram},
    }


def presets_for(profile):
    base = profile['settings']
    layers, context = base['cpuExpertLayers'], base['contextTokens']
    presets = {
        'balanced': preset('Recommended', layers, context),
        'conservative': preset('More CPU offload', 40, context),
        'longContext': preset('Longer context', min(40, layers + 6), min(MAX_CONTEXT_TOKENS, context * 2)),
    }
    if profile['mode'] != 'CPU':
        presets['faster'] = preset('More GPU offload', max(0, layers - 8), context)
    for suggested in presets.values():
        suggested.update(ssdOffload=base['ssdOffload'], vision=base['vision'])
    return presets


@lru_cache(maxsize=1)
def machine_details():
    system = platform.system()
    chip = sysctl('machdep.cpu.brand_string') if system == 'Darwin' else platform.processor()
    os_name = 'macOS' if system == 'Darwin' else system
    return {
        'chip': chip or platform.machine(),
        'identifier': os_name + ' · ' + platform.machine(),
        'cpuCores': psutil.cpu_count(logical=False) or psutil.cpu_count(),
        'gpuCores': None,
        'logicalCores': psutil.cpu_count(),
        'osVersion': platform.mac_ver()[0] if platform.system() == 'Darwin' else platform.release(),
        'accelerators': accelerator_devices(),
        'appleSilicon': APPLE_SILICON,
        'gpuLayers': gpu_layers,
    }


def model_file_id(path, info):
    identity = (str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    return hashlib.sha256(repr(identity).encode()).hexdigest()


INVENTORY_SECONDS = 15
inventory_cache = {'at': 0.0, 'value': None, 'folder': None}
inventory_lock = threading.Lock()


def installed_ggufs(fresh=False):
    """The GGUF files in MODEL_DIR. The page polls every 2 s, so the scan is reused for INVENTORY_SECONDS."""
    with inventory_lock:
        if (fresh or inventory_cache['value'] is None or inventory_cache['folder'] != MODEL_DIR
                or time.monotonic() - inventory_cache['at'] > INVENTORY_SECONDS):
            inventory_cache.update(value=scan_ggufs(), at=time.monotonic(), folder=MODEL_DIR)
        return [dict(item) for item in inventory_cache['value']]


def invalidate_inventory():
    with inventory_lock:
        inventory_cache['value'] = None


def scan_ggufs():
    paths = sorted(MODEL_DIR.rglob('*.gguf'), key=lambda path: str(path).casefold())
    seen, inventory = set(), []
    for path in paths:
        if path.suffix.lower() != '.gguf':
            continue
        bundled_projector = path.name in LOCAL_PROJECTOR_NAMES
        if not bundled_projector and not re.search(r'qwen[ ._-]?4(?:[._-]|$)', path.name, re.I):
            continue
        try:
            info = path.stat()
            identity = (info.st_dev, info.st_ino)
            if identity in seen or not path.is_file():
                continue
            with path.open('rb') as file:
                if file.read(4) != b'GGUF':
                    continue
        except OSError:
            continue
        seen.add(identity)
        inventory.append({
            'id': model_file_id(path, info),
            'file': path.name, 'bytes': info.st_size, 'location': str(path.parent),
            'linked': path.is_symlink(),
            'vision': path.name.lower().startswith('mmproj'),
            'auxiliary': path.name.lower().startswith('mtp'),
            'shard': bool(re.search(r'-\d{5}-of-\d{5}\.gguf$', path.name, re.I)),
        })
    return inventory


def available_models(inventory):
    projectors = {
        pathlib.Path(item['location']) / item['file']: item['id']
        for item in inventory if item['vision']
    }
    groups = {}
    for item in inventory:
        if item['vision'] or item['auxiliary']:
            continue
        path = pathlib.Path(item['location']) / item['file']
        shard = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf', path.name, re.I)
        key = str(path.with_name(shard[1] + '.gguf')) if shard else str(path)
        groups.setdefault(key, []).append((int(shard[2]) if shard else 1, int(shard[3]) if shard else 1, item))

    models = []
    for key, entries in groups.items():
        entries.sort(key=lambda entry: entry[0])
        count = entries[0][1]
        if any(total != count for _, total, _ in entries) or [part for part, _, _ in entries] != list(range(1, count + 1)):
            continue
        first = entries[0][2]
        path = pathlib.Path(first['location']) / first['file']
        projector = next((
            path.parent / name for name in LOCAL_PROJECTOR_NAMES if path.parent / name in projectors
        ), None)
        projector_id = projectors.get(projector)
        models.append({
            'key': pathlib.Path(key).relative_to(MODEL_DIR).as_posix(), 'path': str(path),
            'file': pathlib.Path(key).name, 'parts': count,
            'bytes': sum(item['bytes'] for _, _, item in entries),
            'fileIds': [item['id'] for _, _, item in entries],
            'visionAvailable': projector_id is not None,
            'projectorPath': str(projector) if projector_id else None,
            'projectorId': projector_id,
        })
    return sorted(models, key=lambda model: (model['file'].casefold(), model['path']))


def running_model(args, models):
    path = argument(args, '-m')
    return next((model for model in models if model['path'] == path), None)


def delete_installed_file(file_id, confirmation):
    if not isinstance(file_id, str) or confirmation != 'permanently-delete':
        return 'Permanent deletion requires confirmation.', 400
    with file_action_lock:
        inventory = installed_ggufs(fresh=True)
        item = next((item for item in inventory if item['id'] == file_id), None)
        if not item:
            return 'This file has changed or is no longer in the inventory.', 409
        if item['linked']:
            return 'This entry links to another file. Manage the link in Finder.', 409
        running = owned_server()
        model = running_model(running[1], available_models(inventory)) if running else None
        if status['phase'] == 'starting' or (running and (
                model is None or file_id in model['fileIds'] or file_id == model['projectorId'])):
            return 'Unload Qwen4 before deleting a file used by its configuration.', 409
        path = pathlib.Path(item['location']) / item['file']
        try:
            if path.is_symlink() or model_file_id(path, path.stat()) != file_id:
                return 'The file changed after confirmation.', 409
            path.unlink()
        except OSError as error:
            return f'Could not delete the file: {error.strerror}', 409
        finally:
            invalidate_inventory()
    return None, 200


def memory_facts():
    memory = psutil.virtual_memory()
    return {
        'totalGB': round(memory.total / GIB, 1),
        'wiredGB': round(memory.wired / GIB, 1) if hasattr(memory, 'wired') else None,
        'usedGB': round((memory.total - memory.available) / GIB, 1),
        'freePercent': round(memory.available / memory.total * 100),
        'swapUsedGB': round(psutil.swap_memory().used / GIB, 1),
    }


def server_healthy():
    try:
        with urllib.request.urlopen(QWEN4_URL + '/health', timeout=2) as response:
            return json.load(response).get('status') == 'ok'
    except (OSError, ValueError):
        return False


def owned_server():
    with runtime_lock:
        return (runtime.pid, runtime_command) if runtime and runtime.poll() is None else None


def set_status(**changes):
    with state_lock:
        status.update(changes)


def stop_server():
    global runtime, runtime_command
    with runtime_lock:
        if runtime and runtime.poll() is None:
            runtime.terminate()
            try:
                runtime.wait(timeout=8)
            except subprocess.TimeoutExpired:
                runtime.kill()
                runtime.wait()
        runtime, runtime_command = None, ()


# Each start gets a number. Unload (from the page or the memory guard) moves the number on, so a start that has not
# launched llama-server yet sees it was cancelled and does nothing.
start_generation = 0


def current_generation():
    with state_lock:
        return start_generation


def cancel_starts():
    global start_generation
    with state_lock:
        start_generation += 1


def start_server(settings, model, generation=None):
    global runtime, runtime_command
    process = None
    try:
        with runtime_lock:
            if generation is not None and generation != current_generation():
                return
            stop_server()
            check_port_available(SERVER_PORT)
            command = command_for(settings, model)
            with SERVER_LOG_FILE.open('ab') as log:
                process = subprocess.Popen(command, cwd=runtime_path.parent, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT)
            runtime, runtime_command = process, tuple(command)
    except OSError as error:
        set_status(phase='error', message=f'Could not start llama-server on port {SERVER_PORT}: {error}')
        return
    set_status(message='Loading Qwen4…')
    started = time.monotonic()
    while time.monotonic() - started < 300:
        with runtime_lock:
            if runtime is not process:
                return
            if process.poll() is not None:
                set_status(phase='error', message='llama-server exited while loading. Check the runtime log.')
                return
            ready = server_healthy()
            if ready:
                set_status(phase='ready', message=f'Qwen4 ready in {time.monotonic() - started:.0f}s.')
        if ready:
            if settings.get('syncAgents'):
                sync_agent_configs(settings['contextTokens'])
            return
        time.sleep(1)
    with runtime_lock:
        if runtime is not process:
            return
    set_status(phase='error', message='Qwen4 is still loading after five minutes. See the runtime log.')


def sync_agent_configs(context_tokens):
    """After a load, updates the QwenUp entries agents already have to this port and context. Never adds new ones."""
    try:
        with file_action_lock:
            reports = AgentConfigs(pathlib.Path.home(), DATA_DIR, MODEL_DIR).review(
                QWEN4_URL, MODEL_ID, 'update', list(AGENTS), context_tokens)
    except Exception as error:  # A sync problem must never affect the loaded model.
        set_status(agentSync={'at': time.strftime('%H:%M:%S'), 'contextTokens': context_tokens, 'updated': [],
                              'errors': [f'Could not update agent configurations: {error}']})
        return
    set_status(agentSync={
        'at': time.strftime('%H:%M:%S'), 'contextTokens': context_tokens,
        'updated': [report['name'] for report in reports if report['changed']],
        'notSetUp': [report['name'] for report in reports
                     if not report['errors'] and (not report['files'] or report['files'][0]['status'] == 'add')],
        'errors': [f"{report['name']}: {message}" for report in reports for message in report['errors']],
    })


def server_log_problems():
    try:
        with SERVER_LOG_FILE.open('rb') as log:
            log.seek(max(0, SERVER_LOG_FILE.stat().st_size - 40000))
            lines = log.read().decode('utf8', 'replace').splitlines()
        # Only the current run: errors from a run before the last start are history.
        starts = [index for index, line in enumerate(lines) if 'llama_server: initializing' in line]
        if starts: lines = lines[starts[-1]:]
        return [line[-220:] for line in lines if ' E ' in line or 'Insufficient Memory' in line][-4:]
    except OSError:
        return []


# ---------- test ----------

def ask_qwen4(content, maximum_tokens):
    body = {'model': MODEL_ID, 'max_tokens': maximum_tokens, 'temperature': 0, 'messages': [{'role': 'user', 'content': content}]}
    request = urllib.request.Request(QWEN4_URL + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    started = time.time()
    with urllib.request.urlopen(request, timeout=300) as response:
        reply = json.load(response)
    if 'error' in reply: raise RuntimeError(reply['error'].get('message', 'server error'))
    return time.time() - started, reply.get('timings', {})


def run_test(vision):
    """The checks behind the numbers on the page: reply speed, a picture, and and a long prompt like an agent's research answers."""
    set_status(testRunning=True, test={'step': 'Warming up…'})
    result, lowest_free = {}, 100
    try:
        ask_qwen4('Say hi.', 8)
        set_status(test={'step': 'Measuring reply speed…'})
        _, timings = ask_qwen4('Write a 120-word description of London in spring.', 200)
        result['replyTokensPerSecond'] = round(timings.get('predicted_per_second', 0))
        lowest_free = min(lowest_free, memory_facts()['freePercent'] or 100)
        if vision:
            set_status(test={'step': 'Sending a picture…', **result})
            picture = FOLDER / 'qwenup-test.png'
            if not picture.exists():
                # A 16x16 yellow PNG: proves the image path works.
                picture.write_bytes(base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAFklEQVR4nGP4f0KDJMQwqmFUw/DVAAD+eu8Qn6teugAAAABJRU5ErkJggg=='))
            picture_url = 'data:image/png;base64,' + base64.b64encode(picture.read_bytes()).decode()
            seconds, _ = ask_qwen4([{'type': 'text', 'text': 'What colour is this picture? One word.'},
                                    {'type': 'image_url', 'image_url': {'url': picture_url}}], 10)
            result['pictureSeconds'] = round(seconds, 1)
        set_status(test={'step': 'Sending a long prompt (about 2,700 tokens)…', **result})
        long_text = ' '.join(['The Thames flows through London past many famous landmarks including bridges and palaces.'] * 170)
        seconds, timings = ask_qwen4('Summarise in one sentence: ' + long_text, 60)
        result['longPromptSeconds'] = round(seconds, 1)
        memory = memory_facts()
        lowest_free = min(lowest_free, memory['freePercent'] or 100)
        result.update(memoryKind='system wired' if memory['wiredGB'] is not None else 'system RAM used', wiredGB=(memory['wiredGB'] if memory['wiredGB'] is not None else memory['usedGB']), lowestFreePercent=lowest_free, passed=True,
                      verdict='Passed.' if lowest_free >= 15 else 'Passed, but free memory got low: watch the microphone.')
    except Exception as error:
        result.update(passed=False, verdict=f'Failed: {error}')
    result['finishedAt'] = time.strftime('%H:%M:%S')
    set_status(testRunning=False, test=result)


# ---------- memory guard ----------

def memory_guard_loop():
    low_checks = 0
    while True:
        time.sleep(2)
        try:
            if status['phase'] == 'starting' or not load_settings()['memoryGuard'] or not owned_server():
                low_checks = 0; continue
            free = memory_facts()['freePercent']
            low_checks = low_checks + 1 if free is not None and free < GUARD_FREE_PERCENT else 0
            if low_checks >= GUARD_CHECKS_IN_A_ROW:
                cancel_starts()
                stop_server()
                event = f'{time.strftime("%H:%M:%S")}: stopped Qwen4 because free memory stayed at {free}% (memory guard).'
                with state_lock:
                    status['guardEvents'] = (status['guardEvents'] + [event])[-5:]
                set_status(phase='idle', message='Stopped by the memory guard.', test=None)
                low_checks = 0
            if free is None:
                raise RuntimeError('free memory could not be read.')
            set_status(guardError=None)
        except Exception as error:
            # The guard must not fail silently: the page shows this, and the dashboard's output keeps the details.
            low_checks = 0
            set_status(guardError=f'The memory guard is not working: {error}')
            traceback.print_exc()
            sys.stderr.flush()


# ---------- the page ----------

def page_state():
    running = owned_server()
    with state_lock:
        snapshot = json.loads(json.dumps(status))
    if snapshot['phase'] != 'starting' and not (snapshot['phase'] == 'error' and not running):
        snapshot['phase'] = 'ready' if running and server_healthy() else ('loading' if running else 'stopped')
    inventory = installed_ggufs()
    models = available_models(inventory)
    active_model = running_model(running[1], models) if running else None
    active_settings = settings_from_command_line(running[1]) if running else None
    if active_settings is not None and active_model is not None:
        active_settings['modelKey'] = active_model['key']
    memory = memory_facts()
    hardware = {**machine_details(), 'diskFreeBytes': shutil.disk_usage(MODEL_DIR).free}
    profile = recommend_profile(memory, hardware)
    return {
        'server': {**snapshot, 'running': bool(running),
                   'runningSettings': active_settings,
                   'activeModel': active_model,
                   'problems': server_log_problems()},
        'connection': connection_info(),
        'runtime': runtime_update.summary(runtime_path),
        'app': app_update.summary(),
        'memoryLog': str(SERVER_LOG_FILE),
        'memory': memory,
        'hardware': hardware,
        'recommendationProfile': profile,
        'installed': inventory,
        'models': models,
        'modelDirectory': str(MODEL_DIR),
        'settings': load_settings(),
        'catalog': {'repository': saved_catalog_repository(), 'defaultRepository': DEFAULT_HF_REPO},
        'presets': presets_for(profile),
        'layerCount': LAYER_COUNT,
        'guardFreePercent': GUARD_FREE_PERCENT,
    }


def hub_json(path, *, public=False, **query):
    url = 'https://huggingface.co/api/' + path + '?' + urlencode(query)
    with open_hub(url, downloads.token if downloads and not public else '') as response:
        return json.load(response)


def hub_variant(model, *, public=False):
    repo = model['id']
    if model.get('pipeline_tag') in {'automatic-speech-recognition', 'text-to-speech', 'feature-extraction'}:
        return None
    if not re.fullmatch(REPO_PATTERN, repo, re.ASCII):
        return None
    if model.get('gated') and not (downloads and downloads.token):
        return None
    path = quote(repo)
    files = hub_json(f'models/{path}/tree/main', public=public, recursive='true')
    groups = {}
    for file in files:
        name = file['path']
        match = re.fullmatch(
            r'(.+?[-_](?:IQ[1234]_[A-Z0-9]+|Q[23456]_K(?:_[A-Z0-9]+)?|Q8_0))(?:-(\d{5})-of-(\d{5}))?\.gguf',
            name, re.I,
        )
        if not match or re.search(r'mmproj|(?:^|[-_/])(?:mtp|ple|engram)(?:[-_/]|$)', name, re.I) or not file.get('size'):
            continue
        groups.setdefault(match[1], []).append((file, int(match[2] or 1), int(match[3] or 1)))

    variants = []
    for name, parts in groups.items():
        count = parts[0][2]
        if (len(parts) != count or {index for _, index, _ in parts} != set(range(1, count + 1))
                or any(total != count for _, _, total in parts)):
            continue
        first = min(parts, key=lambda part: part[1])[0]['path']
        directory = str(pathlib.PurePosixPath(first).parent)
        tree_url = f'https://huggingface.co/{path}/tree/main'
        variants.append({
            'repo': repo, 'file': pathlib.PurePosixPath(name).name + '.gguf',
            'bytes': sum(file['size'] for file, _, _ in parts),
            'parts': count,
            'downloadFiles': [{
                'name': pathlib.PurePosixPath(file['path']).name,
                'url': f'https://huggingface.co/{path}/resolve/main/{quote(file["path"])}?download=true',
                'bytes': file['size'],
                'sha256': file.get('lfs', {}).get('oid', ''),
            } for file, _, _ in sorted(parts, key=lambda part: part[1])],
            'standard': bool(re.fullmatch(r'Qwen4-\d+(?:\.\d+)?B(?:-A\d+(?:\.\d+)?B)?-GGUF', repo.split('/', 1)[1], re.I)),
            'url': (f'https://huggingface.co/{path}/resolve/main/{quote(first)}?download=true'
                    if count == 1 else tree_url + ('/' + quote(directory) if directory != '.' else '')),
            'repoUrl': tree_url,
        })
    for variant in variants:
        variant['downloadUrls'] = [file['url'] for file in variant['downloadFiles']]
    return variants


def hub_models(search, *, public=False):
    if '/' in search:
        if not re.fullmatch(REPO_PATTERN, search, re.ASCII) or 'qwen4' not in search.lower():
            raise ValueError('Enter a Qwen4 repository as owner/repository.')
        return sorted(hub_variant({'id': search}, public=public) or [], key=lambda row: row['bytes'])

    popular = hub_json('models', search='Qwen4', filter='gguf', sort='downloads', limit=20)
    try:
        recent = hub_json('models', search='Qwen4', filter='gguf', sort='lastModified', limit=16)
    except OSError:
        recent = []
    terms = search.casefold().split()
    matches = {}
    for model in popular[:8] + recent + popular[8:]:
        repo = model['id']
        if (re.search(r'\bqwen4(?:[-_.]|$)', repo, re.I)
                and all(term in repo.casefold() for term in terms)):
            matches.setdefault(repo, model)
    matches = list(matches.values())[:14]

    def lookup(model):
        try:
            return hub_variant(model)
        except (OSError, ValueError, KeyError):
            return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        variants = [variant for result in pool.map(lookup, matches) for variant in (result or [])]
    unique = {}
    for variant in variants:
        unique.setdefault((variant['file'].lower(), variant['bytes']), variant)
    return sorted(unique.values(), key=lambda variant: variant['bytes'])


def catalog_repository(value):
    message = 'Enter a Qwen4 repository ID or an https://huggingface.co model link.'
    if not isinstance(value, str) or len(value) > 400:
        raise ValueError(message)
    value = value.strip()
    if value == 'all':
        return value
    if value.startswith('https://'):
        target = urlsplit(value)
        parts = target.path.strip('/').split('/')
        if target.netloc.lower() != 'huggingface.co' or (len(parts) > 2 and parts[2] not in {'tree', 'blob', 'resolve'}):
            raise ValueError(message)
        value = '/'.join(parts[:2])
    if not re.fullmatch(REPO_PATTERN, value, re.ASCII) or 'qwen4' not in value.split('/')[1].lower():
        raise ValueError(message)
    return DEFAULT_HF_REPO if value.casefold() == DEFAULT_HF_REPO.casefold() else value


def read_data_file(name):
    try:
        value = json.loads((DATA_DIR / name).read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write_data_file(name, value):
    path = DATA_DIR / name
    staging = path.with_suffix('.tmp')
    with data_file_lock:
        staging.write_text(json.dumps(value), encoding='utf-8')
        staging.replace(path)


def saved_catalog_repository():
    value = read_data_file('catalog-preferences.json').get('repository', DEFAULT_HF_REPO)
    try:
        return catalog_repository(value)
    except ValueError:
        return DEFAULT_HF_REPO


def model_catalog(repository, refresh=False):
    use_cache = repository == DEFAULT_HF_REPO
    cache = read_data_file('hf-default-catalog.json') if use_cache else {}
    cached = cache.get('models')
    cached_at = cache.get('fetchedAt', 0)
    if not isinstance(cached, list) or not isinstance(cached_at, (int, float)):
        cached, cached_at = [], 0

    def result(models, source):
        return {'repository': repository, 'models': models, 'source': source}

    if cached and not refresh and time.time() - cached_at < HF_CATALOG_AGE:
        return result(cached, 'cache')
    try:
        models = hub_models('' if repository == 'all' else repository, public=use_cache)
    except (OSError, ValueError):
        if cached:
            return result(cached, 'fallback')
        raise
    if not models and cached:
        return result(cached, 'fallback')
    if models and use_cache:
        try:
            write_data_file('hf-default-catalog.json', {'models': models, 'fetchedAt': time.time()})
        except OSError:
            pass  # The live catalog remains usable without a writable cache.
    return result(models, 'live')


class PageHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, value, code=200):
        body = json.dumps(value).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def agent_configs(self, request=None):
        with file_action_lock:
            action, agents = None, []
            if request is not None:
                action, agents = request.get('action'), request.get('agents')
                if (action not in ('add', 'update') or not isinstance(agents, list) or not agents
                        or any(not isinstance(agent, str) or agent not in AGENTS for agent in agents)):
                    self.send_json({'error': 'Choose at least one supported agent.'}, 400)
                    return
                if request.get('port') != SERVER_PORT:
                    self.send_json({'error': 'The server port changed. Review the configurations again.'}, 409)
                    return
                if request.get('contextTokens') != agent_context_tokens():
                    self.send_json({'error': 'The context size changed. Review the configurations again.'}, 409)
                    return
            context = agent_context_tokens()
            profiles = AgentConfigs(pathlib.Path.home(), DATA_DIR, MODEL_DIR)
            reports = profiles.review(QWEN4_URL, MODEL_ID, action, agents, context)
            self.send_json({'port': SERVER_PORT, 'contextTokens': context, 'agents': reports})

    def do_GET(self):
        if self.headers.get('Host') not in {f'127.0.0.1:{PAGE_PORT}', f'localhost:{PAGE_PORT}'}:
            self.send_json({'error': 'forbidden'}, 403)
            return
        target = urlsplit(self.path)
        if target.path == '/api/models':
            query = parse_qs(target.query, keep_blank_values=True)
            try:
                repository = catalog_repository(query['repository'][0]) if 'repository' in query else saved_catalog_repository()
                if 'search' in query and 'repository' not in query:
                    self.send_json({'models': hub_models(query['search'][0].strip()[:180])})
                else:
                    self.send_json(model_catalog(repository, query.get('refresh') == ['1']))
            except HTTPError as error:
                message = ('Hugging Face could not open this repository. Check the ID and add a read token under Downloads if it requires one.'
                           if error.code in {401, 403, 404} else 'Hugging Face could not load the catalog. Try refreshing.')
                self.send_json({'error': message}, 502)
            except ValueError as error:
                self.send_json({'error': str(error)}, 400)
            except OSError:
                self.send_json({'error': 'Could not read the Hugging Face catalog. Check your connection and try again.'}, 502)
        elif self.path in ('/', '/index.html'):
            body = PAGE_FILE.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
        elif target.path == '/api/downloads':
            self.send_json(downloads.snapshot())
        elif target.path == '/api/agent-configs':
            self.agent_configs()
        elif target.path == '/api/app':
            try:
                app_update.check(fresh=parse_qs(target.query).get('fresh') == ['1'])
                self.send_json(app_update.summary())
            except (OSError, ValueError):
                self.send_json({'error': 'Could not reach GitHub to check for a QwenUp update. Check your connection.'}, 502)
        elif target.path == '/api/runtime':
            try:
                runtime_update.check(fresh=parse_qs(target.query).get('fresh') == ['1'])
                self.send_json(runtime_update.summary(runtime_path))
            except ValueError as error:
                self.send_json({'error': str(error)}, 409)
            except OSError:
                self.send_json({'error': 'Could not reach GitHub to check for a llama.cpp update. Check your connection.'}, 502)
        elif self.path == '/api/state':
            self.send_json(page_state())
        elif target.path == '/api/other-models':
            self.send_json({'servers': other_models.other_servers(), 'memory': memory_facts()})
        else:
            self.send_json({'error': 'not found'}, 404)

    def do_POST(self):
        # Read the body before any refusal, so the client is not reset while it is still sending.
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            length = -1
        body = self.rfile.read(length) if 0 <= length <= 10000 else None
        # Only this page may change things: the custom header makes a browser on another site ask first, and it is never allowed.
        if (self.headers.get('X-QwenUp') != '1' or
                self.headers.get('Host') not in {f'127.0.0.1:{PAGE_PORT}', f'localhost:{PAGE_PORT}'}):
            self.send_json({'error': 'forbidden'}, 403); return
        if body is None:
            self.send_json({'error': 'Invalid body length.'}, 400)
            return
        try:
            request = json.loads(body or b'{}')
        except ValueError:
            self.send_json({'error': 'bad json'}, 400); return
        if not isinstance(request, dict):
            self.send_json({'error': 'Expected a JSON object.'}, 400)
            return
        if self.path in ('/api/save', '/api/start'):
            try:
                settings = clean_settings(request)
            except ValueError as error:
                self.send_json({'error': str(error)}, 400)
                return
            except (TypeError, OverflowError):
                self.send_json({'error': 'Invalid model settings.'}, 400)
                return
        if self.path == '/api/agent-configs':
            self.agent_configs(request)
        elif self.path == '/api/connection':
            port = request.get('port')
            if type(port) is not int or not 1024 <= port <= 65535 or port == PAGE_PORT:
                self.send_json({'error': 'Choose a port between 1024 and 65535 that differs from the dashboard port.'}, 400)
                return
            with file_action_lock:
                if port != SERVER_PORT:
                    if owned_server() or status['phase'] == 'starting' or status['testRunning']:
                        self.send_json({'error': 'Unload the current model before changing its API port.'}, 409)
                        return
                    try:
                        check_port_available(port)
                        write_data_file('connection.json', {'port': port, 'previousPort': SERVER_PORT})
                    except OSError as error:
                        self.send_json({'error': f'Could not use or save port {port}: {error.strerror or error}'}, 409)
                        return
                    configure_port(port)
                    set_status(phase='idle', message='', test=None)
                self.send_json({'connection': connection_info()})
        elif self.path == '/api/hf-token':
            try:
                downloads.set_token(request.get('token'))
                self.send_json({'tokenSet': bool(downloads.token)})
            except ValueError as error:
                self.send_json({'error': str(error)}, 400)
        elif self.path == '/api/catalog-preference':
            try:
                repository = catalog_repository(request.get('repository'))
                write_data_file('catalog-preferences.json', {'repository': repository})
                self.send_json({'repository': repository})
            except ValueError as error:
                self.send_json({'error': str(error)}, 400)
            except OSError:
                self.send_json({'error': 'Could not save the repository preference.'}, 500)
        elif self.path == '/api/downloads':
            try:
                action = request.get('action')
                if action == 'add':
                    repo, filename = request.get('repo'), request.get('file')
                    if (not isinstance(repo, str) or not re.fullmatch(REPO_PATTERN, repo, re.ASCII)
                            or 'qwen4' not in repo.lower() or not isinstance(filename, str)):
                        raise ValueError('Choose a Qwen4 variant from Hugging Face.')
                    model = next((candidate for candidate in hub_variant({'id': repo}) or []
                                  if candidate['file'] == filename), None)
                    if model is None:
                        raise ValueError('This variant is unavailable on Hugging Face.')
                    downloads.queue(model)
                else:
                    key = request.get('id')
                    if not isinstance(key, str) or action not in ('pause', 'resume', 'delete'):
                        raise ValueError('Invalid download action.')
                    if action == 'delete' and request.get('confirmation') != 'permanently-delete':
                        raise ValueError('Confirm permanent deletion first.')
                    with file_action_lock:
                        downloads.action(key, action, allow_delete=not owned_server() and status['phase'] != 'starting')
                    invalidate_inventory()
                self.send_json({'ok': True})
            except ValueError as error:
                self.send_json({'error': str(error)}, 409)
            except OSError:
                self.send_json({'error': 'Could not access Hugging Face or the local download folder.'}, 502)
        elif self.path == '/api/delete-model':
            error, code = delete_installed_file(request.get('id'), request.get('confirmation'))
            self.send_json({'error': error} if error else {'ok': True}, code)
        elif self.path == '/api/save':
            with file_action_lock:
                save_settings(settings)
            self.send_json({'settings': settings})
        elif self.path == '/api/start':
            with file_action_lock:
                if status['phase'] == 'starting':
                    self.send_json({'error': 'already starting'}, 409); return
                if runtime_path is None:
                    self.send_json({'error': 'Install llama-server or provide its executable with --llama-server.'}, 409)
                    return
                if runtime_update.busy():
                    self.send_json({'error': 'Wait for the llama.cpp update to finish.'}, 409)
                    return
                if status['testRunning']:
                    self.send_json({'error': 'Wait for the benchmark to finish.'}, 409)
                    return
                model = next((model for model in available_models(installed_ggufs(fresh=True)) if model['key'] == settings['modelKey']), None)
                if model is None:
                    self.send_json({'error': 'The selected GGUF or one of its shards is missing.'}, 409)
                    return
                if not model['visionAvailable']:
                    settings['vision'] = False
                save_settings(settings)
                cancel_starts()
                set_status(phase='starting', message='Starting…', test=None, agentSync=None)
                threading.Thread(target=start_server, args=(settings, model, current_generation()), daemon=True).start()
            self.send_json({'ok': True})
        elif self.path == '/api/stop':
            with file_action_lock:
                if status['testRunning']:
                    self.send_json({'error': 'Wait for the benchmark to finish.'}, 409)
                    return
                # Unload also cancels a load in progress.
                cancel_starts()
                stop_server()
                set_status(phase='idle', message='Stopped.', test=None)
            self.send_json({'ok': True})
        elif self.path == '/api/app':
            with file_action_lock:
                if request.get('action') != 'update':
                    self.send_json({'error': 'Invalid update action.'}, 400)
                    return
                if app_update.busy() or runtime_update.busy():
                    self.send_json({'error': 'An update is already running.'}, 409)
                    return
                app_update.set_job(phase='updating', message='Checking for the newest QwenUp…')
                threading.Thread(target=app_update.update, args=(restart_dashboard,), daemon=True).start()
            self.send_json(app_update.summary())
        elif self.path == '/api/runtime':
            action = request.get('action')
            with file_action_lock:
                if action not in ('update', 'restore'):
                    self.send_json({'error': 'Invalid llama.cpp action.'}, 400)
                    return
                if owned_server() or status['phase'] == 'starting' or status['testRunning']:
                    self.send_json({'error': 'Unload the model before changing llama.cpp.'}, 409)
                    return
                if runtime_update.busy():
                    self.send_json({'error': 'A llama.cpp update is already running.'}, 409)
                    return
                if action == 'restore':
                    try:
                        runtime_update.restore_previous(use_runtime)
                    except (ValueError, OSError) as error:
                        self.send_json({'error': f'Could not restore the previous build: {error}'}, 409)
                        return
                else:
                    runtime_update.set_job(phase='checking', message='Checking for the newest llama.cpp build…', done=0, total=0)
                    threading.Thread(target=runtime_update.update, args=(use_runtime,), daemon=True).start()
            self.send_json(runtime_update.summary(runtime_path))
        elif self.path == '/api/other-models':
            if request.get('action') != 'unload':
                self.send_json({'error': 'Invalid action.'}, 400)
                return
            errors = other_models.unload_all()
            time.sleep(1)  # give the GPU memory a moment to come back before it is measured
            self.send_json({'errors': errors, 'servers': other_models.other_servers(), 'memory': memory_facts()})
        elif self.path == '/api/test':
            with file_action_lock:
                running = owned_server()
                if status['phase'] == 'starting' or not running or not server_healthy() or status['testRunning']:
                    self.send_json({'error': 'Qwen4 is not ready'}, 409)
                    return
                set_status(testRunning=True, test={'step': 'Warming up…'})
                threading.Thread(target=run_test, args=(settings_from_command_line(running[1])['vision'],), daemon=True).start()
            self.send_json({'ok': True})
        else:
            self.send_json({'error': 'not found'}, 404)


# ---------- application entry point ----------

def restart_dashboard():
    """Unload the model and run the newly installed QwenUp in this process's place."""
    time.sleep(1)  # Let the page receive the "restarting" state first.
    cancel_starts()
    stop_server()
    app_update.restart_process()


def use_runtime(path):
    """Switch to a newly installed llama-server. The next model load uses it."""
    global runtime_path
    with runtime_lock:
        runtime_path = path


def save_settings(settings):
    staging = SETTINGS_FILE.with_suffix('.tmp')
    staging.write_text(json.dumps(settings, indent=2), encoding='utf-8')
    staging.replace(SETTINGS_FILE)


def check_port_available(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name == 'nt':
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', port))


def configure_port(port):
    global SERVER_PORT, QWEN4_URL
    SERVER_PORT = port
    QWEN4_URL = f'http://127.0.0.1:{port}'


def agent_context_tokens():
    """The context agents are configured for: the loaded model's, or the saved settings' when nothing is loaded."""
    running = owned_server()
    return settings_from_command_line(running[1])['contextTokens'] if running else load_settings()['contextTokens']


def connection_info():
    port = SERVER_PORT
    saved = read_data_file('connection.json')
    previous = saved.get('previousPort') if saved.get('port') == port else None
    return {'url': f'http://127.0.0.1:{port}', 'port': port, 'previousPort': previous,
            'dashboardPort': PAGE_PORT, 'modelId': MODEL_ID, 'runtimeAvailable': runtime_path is not None,
            'agentContextTokens': agent_context_tokens(), 'agentMinContext': AGENT_MIN_CONTEXT,
            'workingRules': WORKING_RULES}


def port_number(value):
    port = int(value)
    if not 1024 <= port <= 65535:
        raise argparse.ArgumentTypeError('Use a port between 1024 and 65535.')
    return port


def shutdown(_signal, _frame):
    raise KeyboardInterrupt


def main():
    global DATA_DIR, MODEL_DIR, SERVER_LOG_FILE, SETTINGS_FILE, PAGE_PORT, runtime_path, gpu_layers, downloads
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llama-server', metavar='PATH', help='path to a Qwen4-capable llama-server executable')
    parser.add_argument('--models', type=pathlib.Path, default=MODEL_DIR, metavar='DIR')
    parser.add_argument('--data-dir', type=pathlib.Path, default=DATA_DIR, metavar='DIR')
    parser.add_argument('--port', type=port_number, default=PAGE_PORT, help='dashboard port (default: %(default)s)')
    parser.add_argument('--model-id', default=MODEL_ID, help=argparse.SUPPRESS)
    parser.add_argument('--server-port', type=port_number, help=f'override the saved inference port (default: {DEFAULT_SERVER_PORT})')
    parser.add_argument('--gpu-layers', default='auto', metavar='N', help='GPU layer limit, auto, all, or 0 for CPU-only')
    parser.add_argument('--no-browser', action='store_true', help='do not open the dashboard automatically')
    args = parser.parse_args()
    if args.gpu_layers not in {'auto', 'all'} and not args.gpu_layers.isdecimal():
        parser.error('--gpu-layers must be auto, all, or a non-negative integer.')
    if args.model_id != MODEL_ID:
        print(f'--model-id is deprecated. QwenUp always serves {MODEL_ID}.', flush=True)
    PAGE_PORT, gpu_layers = args.port, args.gpu_layers
    DATA_DIR, MODEL_DIR = args.data_dir.expanduser().resolve(), args.models.expanduser().resolve()
    for directory in (DATA_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    SERVER_LOG_FILE, SETTINGS_FILE = DATA_DIR / 'llama-server.log', DATA_DIR / 'settings.json'
    saved_port = read_data_file('connection.json').get('port')
    if type(saved_port) is not int or not 1024 <= saved_port <= 65535:
        saved_port = DEFAULT_SERVER_PORT
    inference_port = args.server_port if args.server_port is not None else saved_port
    if PAGE_PORT == inference_port:
        parser.error('The dashboard and inference ports must differ.')
    configure_port(inference_port)
    runtime_path = find_runtime(args.llama_server)
    if args.llama_server and not runtime_path:
        parser.error(f'Runtime is missing or is not executable: {args.llama_server}')
    url = f'http://127.0.0.1:{PAGE_PORT}/'
    try:
        httpd = ThreadingHTTPServer(('127.0.0.1', PAGE_PORT), PageHandler)
    except OSError as error:
        parser.exit(1, f'Cannot bind dashboard port {PAGE_PORT}: {error}. Try --port with another port.\n')
    try:
        downloads = DownloadManager(MODEL_DIR, DATA_DIR / 'downloads.json')
    except (OSError, ValueError) as error:
        httpd.server_close()
        parser.exit(1, f'Cannot open download manager: {error}\n')
    signal.signal(signal.SIGTERM, shutdown)
    with httpd:
        print(f'QwenUp: {url}', flush=True)
        print(f'Models: {MODEL_DIR}', flush=True)
        if runtime_path is None:
            print('llama-server was not found. See README.md for installation.', flush=True)
        threading.Thread(target=memory_guard_loop, daemon=True).start()
        threading.Thread(target=app_update.check_in_background, daemon=True).start()
        if not args.no_browser:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop_server()


if __name__ == '__main__':
    main()
