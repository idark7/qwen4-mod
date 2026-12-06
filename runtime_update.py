"""Updates the llama.cpp runtime in runtime/ to the newest official build, and can put the previous build back.

Downloads come from the llama.cpp GitHub releases and are checked against the SHA-256 digest GitHub publishes
for each file. The new build must start (--version) before it replaces the old one, and the old one is kept in
runtime.previous so one click restores it.
"""
import json
import pathlib
import re
import shutil
import subprocess
import threading
import time
import urllib.request

import installer

RELEASES = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30'
DOWNLOAD = 'https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}'
PREVIOUS = installer.RUNTIME.with_name('runtime.previous')
WORK = installer.DATA / 'runtime-update'
CHECK_AGE = 10 * 60

lock = threading.Lock()
job = {'phase': 'idle', 'message': '', 'done': 0, 'total': 0}
latest_cache = {'at': 0.0, 'value': None}
version_cache = {}


def build_of(binary):
    """The build number a llama-server reports, such as 'b12973', or None. Cached per file version."""
    if binary is None:
        return None
    path = pathlib.Path(binary)
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return None
    if key not in version_cache:
        try:
            result = subprocess.run([str(path), '--version'], capture_output=True, text=True, errors='replace', timeout=30)
            match = re.search(r'build (\d+)', result.stdout + result.stderr)
            version_cache[key] = f'b{match.group(1)}' if match else None
        except (OSError, subprocess.SubprocessError):
            version_cache[key] = None
    return version_cache[key]


def managed(binary):
    """True when the app runs the llama-server that QwenUp installed in runtime/."""
    try:
        return binary is not None and pathlib.Path(binary).resolve() == installer.runtime_binary().resolve()
    except OSError:
        return False


def option_for_this_computer():
    """The llama.cpp build chosen during setup, or the one recommended for this computer."""
    state = installer.load_state()
    os_name = installer.detect_os()
    options = installer.CATALOG.get((os_name, installer.detect_arch(os_name)), [])
    chosen = next((option for option in options if option.key == state.get('backend')), None)
    if chosen:
        return chosen
    options, key, _ = installer.options_for(installer.detect())
    return next((option for option in options if option.key == key and option.assets), None)


def find_asset(template, tag, assets):
    """The release file that matches a pinned file name, allowing for a newer build number and toolkit versions."""
    wanted = template.replace(installer.BUILD, tag)
    if wanted in assets:
        return wanted
    pattern = re.escape(wanted)
    pattern = re.sub(r'(\d+)\\\.(\d+)', r'\\d+\\.\\d+', pattern)
    found = sorted(name for name in assets if re.fullmatch(pattern, name))
    return found[-1] if found else None


def newest_build(option):
    """The newest official build that has every file this computer needs, each with a published checksum."""
    request = urllib.request.Request(RELEASES, headers={'User-Agent': 'qwenup', 'Accept': 'application/vnd.github+json'})
    with urllib.request.urlopen(request, timeout=20) as response:
        releases = json.load(response)
    for release in releases:
        tag = release.get('tag_name', '')
        if release.get('draft') or not re.fullmatch(r'b\d+', tag):
            continue
        assets = {asset['name']: asset for asset in release.get('assets', [])}
        files = []
        for template in option.assets:
            name = find_asset(template, tag, assets)
            digest = (assets[name].get('digest') or '') if name else ''
            if not digest.startswith('sha256:'):
                break
            files.append({'name': name, 'size': assets[name]['size'], 'sha256': digest.split(':', 1)[1]})
        else:
            return {'tag': tag, 'published': release.get('published_at'), 'files': files,
                    'size': sum(item['size'] for item in files)}
    return None


def check(fresh=False):
    """Look up the newest build. GitHub is asked at most every ten minutes unless fresh is set."""
    if not fresh and latest_cache['value'] is not None and time.monotonic() - latest_cache['at'] < CHECK_AGE:
        return latest_cache['value']
    option = option_for_this_computer()
    if option is None:
        raise ValueError('There is no official llama.cpp build for this computer. Update your own llama-server instead.')
    value = {'backend': option.key, 'label': option.label, **(newest_build(option) or {'tag': None})}
    latest_cache.update(at=time.monotonic(), value=value)
    return value


def busy():
    with lock:
        return job['phase'] in ('checking', 'downloading', 'installing')


def set_job(**changes):
    with lock:
        job.update(changes)


def summary(binary):
    """What the dashboard shows: the build in use, the newest build if checked, and any update in progress."""
    current = build_of(binary)
    latest = latest_cache['value']
    newer = bool(latest and latest.get('tag') and (installer.build_number(latest['tag']) > installer.build_number(current)
                                                   or not managed(binary)))
    with lock:
        state = dict(job)
    return {'build': current, 'path': str(binary) if binary else None, 'managed': managed(binary),
            'latest': latest, 'updateAvailable': newer, 'previous': build_of(installer.runtime_binary(PREVIOUS)),
            'job': state}


def update(on_installed):
    """Download, check and install the newest build, then call on_installed(path to the new llama-server)."""
    try:
        set_job(phase='checking', message='Checking for the newest llama.cpp build…', done=0, total=0)
        latest = check(fresh=True)
        if not latest.get('tag'):
            raise installer.InstallError('No complete llama.cpp build was found on GitHub. Try again later.')
        needed = latest['size'] * 2.2
        if shutil.disk_usage(installer.APP).free < needed:
            raise installer.InstallError(f'The update needs about {needed / 2 ** 30:.1f} GB of free disk space.')
        if WORK.exists():
            shutil.rmtree(WORK)
        downloads = WORK / 'downloads'
        downloads.mkdir(parents=True)
        archives, finished = [], 0
        for item in latest['files']:
            set_job(phase='downloading', message=f'Downloading llama.cpp {latest["tag"]}…', done=finished, total=latest['size'])
            target, partial = downloads / item['name'], downloads / (item['name'] + '.part')

            def progress(done, _size, _label, before=finished):
                set_job(done=before + done)
            installer.fetch(DOWNLOAD.format(tag=latest['tag'], name=item['name']), partial, item['size'], item['name'], progress)
            if installer.file_sha256(partial) != item['sha256']:
                raise installer.InstallError(f'{item["name"]} did not match its published checksum, so it was not used.')
            partial.replace(target)
            archives.append(target)
            finished += item['size']
        set_job(phase='installing', message='Checking the new build…', done=finished)
        folder = installer.unpack_runtime(archives, WORK)
        binary = installer.runtime_binary(folder)
        if build_of(binary) is None:
            raise installer.InstallError('The new llama-server did not start on this computer, so the current one was kept.')
        if PREVIOUS.exists():
            shutil.rmtree(PREVIOUS)
        if installer.RUNTIME.exists():
            installer.RUNTIME.rename(PREVIOUS)
        shutil.move(str(folder), str(installer.RUNTIME))
        shutil.rmtree(WORK, ignore_errors=True)
        state = installer.load_state()
        state.update(backend=latest['backend'], build=latest['tag'])
        state.pop('llamaServer', None)
        installer.save_state(state)
        on_installed(installer.runtime_binary())
        set_job(phase='done', message=f'llama.cpp {latest["tag"]} is installed. Load a model to use it.')
    except (installer.InstallError, OSError, ValueError, subprocess.SubprocessError) as error:
        shutil.rmtree(WORK, ignore_errors=True)
        set_job(phase='error', message=f'The update did not finish: {error}')


def restore_previous(on_installed):
    """Swap runtime/ and runtime.previous, so the build in use before the last update runs again."""
    if not installer.runtime_binary(PREVIOUS).is_file():
        raise ValueError('There is no previous llama.cpp build to restore.')
    swap = installer.RUNTIME.with_name('runtime.swap')
    if swap.exists():
        shutil.rmtree(swap)
    if installer.RUNTIME.exists():
        installer.RUNTIME.rename(swap)
    PREVIOUS.rename(installer.RUNTIME)
    if swap.exists():
        swap.rename(PREVIOUS)
    build = build_of(installer.runtime_binary())
    state = installer.load_state()
    if build:
        state['build'] = build
        state.pop('llamaServer', None)
        installer.save_state(state)
    on_installed(installer.runtime_binary())
    set_job(phase='done', message=f'llama.cpp {build or "previous build"} is back in use.')
