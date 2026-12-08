"""Find other local model servers that hold memory (Ollama, LM Studio) and unload their models before Qwen4 loads."""
import json, pathlib, shutil, subprocess, urllib.request

GIB = 1024 ** 3
OLLAMA = 'http://127.0.0.1:11434'
LM_STUDIO = 'http://127.0.0.1:1234'


def fetch(url, body=None, timeout=0.8):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def ollama_models():
    try:
        loaded = fetch(OLLAMA + '/api/ps').get('models') or []
    except (OSError, ValueError, AttributeError):
        return []
    return [{'name': model.get('name') or model.get('model'),
             'sizeGB': round((model.get('size_vram') or model.get('size') or 0) / GIB, 1)} for model in loaded]


def lms_command():
    found = shutil.which('lms') or pathlib.Path.home() / '.lmstudio' / 'bin' / 'lms'
    return str(found) if pathlib.Path(found).is_file() else None


def lm_studio_models():
    try:
        listed = fetch(LM_STUDIO + '/api/v0/models').get('data') or []
    except (OSError, ValueError, AttributeError):
        return []
    return [{'name': model.get('id'), 'sizeGB': None} for model in listed if model.get('state') == 'loaded']


def other_servers():
    """Model servers on this computer that have models loaded right now."""
    servers = []
    for app, models, can_unload in (('Ollama', ollama_models(), True),
                                    ('LM Studio', lm_studio_models(), bool(lms_command()))):
        if models:
            servers.append({'app': app, 'models': models, 'canUnload': can_unload,
                            'sizeGB': round(sum(model['sizeGB'] or 0 for model in models), 1)})
    return servers


def unload_all():
    """Unload every model the servers above allow; return the error for each one that could not be unloaded."""
    errors = []
    for model in ollama_models():
        try:
            fetch(OLLAMA + '/api/generate', {'model': model['name'], 'keep_alive': 0}, timeout=30)
        except (OSError, ValueError) as error:
            errors.append(f'Ollama {model["name"]}: {error}')
    if lm_studio_models() and lms_command():
        result = subprocess.run([lms_command(), 'unload', '--all'], capture_output=True, text=True, timeout=60)
        if result.returncode:
            errors.append(f'LM Studio: {(result.stderr or result.stdout).strip()[:200]}')
    return errors
