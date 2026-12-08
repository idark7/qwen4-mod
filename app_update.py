"""Keeps QwenUp itself up to date: finds a newer release on GitHub, installs it, and restarts the dashboard.

A git checkout is updated with git pull --ff-only, so local changes are never overwritten. Any other copy gets the
release's qwenup.tar.gz, checked against the release's SHA256SUMS before a single file is replaced. Models, settings,
the llama.cpp runtime and the Python environment are not part of the release archive, so they stay as they are.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import installer

# Raised for every release; the release workflow refuses a tag that does not match.
VERSION = '1.4.4'
REPOSITORY = 'idark7/qwenup'
LATEST = f'https://api.github.com/repos/{REPOSITORY}/releases/latest'
DOWNLOAD = f'https://github.com/{REPOSITORY}/releases/download/{{tag}}/{{name}}'
WORK = installer.DATA / 'app-update'
CHECK_AGE = 6 * 60 * 60

lock = threading.Lock()
job = {'phase': 'idle', 'message': ''}
latest_cache = {'at': 0.0, 'value': None}


def version_tuple(text):
    """'v1.4.0' -> (1, 4, 0). Anything unreadable counts as older than every release."""
    match = re.fullmatch(r'v?(\d+)\.(\d+)\.(\d+)', (text or '').strip())
    return tuple(int(part) for part in match.groups()) if match else (-1,)


def method():
    """How this copy is updated: 'git' for a git checkout, otherwise 'archive'."""
    return 'git' if (installer.APP / '.git').exists() and shutil.which('git') else 'archive'


def request_json(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'qwenup', 'Accept': 'application/vnd.github+json'})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def check(fresh=False):
    """The newest release, asked of GitHub at most every six hours unless fresh is set."""
    if not fresh and latest_cache['value'] is not None and time.monotonic() - latest_cache['at'] < CHECK_AGE:
        return latest_cache['value']
    release = request_json(LATEST)
    value = {'tag': release.get('tag_name'), 'url': release.get('html_url'), 'published': release.get('published_at')}
    latest_cache.update(at=time.monotonic(), value=value)
    return value


def check_in_background():
    """Check now and every six hours. A computer with no internet simply sees no update."""
    while True:
        try:
            check(fresh=True)
        except (OSError, ValueError):
            pass
        time.sleep(CHECK_AGE)


def busy():
    with lock:
        return job['phase'] in ('updating', 'restarting')


def set_job(**changes):
    with lock:
        job.update(changes)


def summary():
    latest = latest_cache['value']
    with lock:
        state = dict(job)
    return {'version': VERSION, 'latest': latest, 'method': method(), 'job': state,
            'updateAvailable': bool(latest and version_tuple(latest.get('tag')) > version_tuple(VERSION))}


def run(command):
    result = subprocess.run(command, cwd=installer.APP, capture_output=True, text=True, errors='replace', timeout=600)
    if result.returncode != 0:
        raise installer.InstallError((result.stdout + result.stderr).strip()[-600:] or f'{command[0]} failed.')
    return result.stdout


def update_with_git():
    if run(['git', 'status', '--porcelain', '--untracked-files=no']).strip():
        raise installer.InstallError('This copy has local changes to QwenUp\'s own files. Commit or undo them, then try again.')
    try:
        run(['git', 'pull', '--ff-only', '--quiet'])
    except installer.InstallError as error:
        raise installer.InstallError(f'git could not update this copy: {error}') from None


def update_from_archive(tag):
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    sums = WORK / 'SHA256SUMS'
    archive = WORK / 'qwenup.tar.gz'
    urllib.request.urlretrieve(DOWNLOAD.format(tag=tag, name='SHA256SUMS'), sums)
    expected = next((line.split()[0] for line in sums.read_text(encoding='utf-8').splitlines()
                     if line.strip().endswith('qwenup.tar.gz')), None)
    if not expected:
        raise installer.InstallError('The release has no checksum for qwenup.tar.gz, so it was not used.')
    request = urllib.request.Request(DOWNLOAD.format(tag=tag, name='qwenup.tar.gz'), headers={'User-Agent': 'qwenup'})
    with urllib.request.urlopen(request, timeout=60) as response, open(archive, 'wb') as handle:
        shutil.copyfileobj(response, handle)
    if installer.file_sha256(archive) != expected:
        raise installer.InstallError('The download did not match its published checksum, so nothing was changed.')
    installer.safe_extract(archive, WORK / 'unpacked')
    source = installer.content_root(WORK / 'unpacked')
    if not (source / 'qwenup.py').is_file():
        raise installer.InstallError('The release archive does not look like QwenUp, so nothing was changed.')
    installer.merge(source, installer.APP)
    shutil.rmtree(WORK, ignore_errors=True)


def requirements_digest():
    path = installer.APP / 'requirements.txt'
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ''


def update(restart):
    """Install the newest release, then call restart() to run it."""
    try:
        set_job(phase='updating', message='Checking for the newest QwenUp…')
        latest = check(fresh=True)
        if version_tuple(latest.get('tag')) <= version_tuple(VERSION):
            set_job(phase='done', message=f'QwenUp v{VERSION} is the newest version.')
            return
        set_job(message=f'Installing QwenUp {latest["tag"]}…')
        before = requirements_digest()
        if method() == 'git':
            update_with_git()
        else:
            update_from_archive(latest['tag'])
        if requirements_digest() != before and installer.venv_python().exists():
            set_job(message='Installing the Python packages the new version needs…')
            run([str(installer.venv_python()), '-m', 'pip', 'install', '--disable-pip-version-check', '-q',
                 '-r', str(installer.APP / 'requirements.txt')])
        set_job(phase='restarting', message=f'QwenUp {latest["tag"]} is installed. Restarting…')
        restart()
    except (installer.InstallError, OSError, ValueError, subprocess.SubprocessError) as error:
        shutil.rmtree(WORK, ignore_errors=True)
        set_job(phase='error', message=f'The update did not finish: {error}')


def restart_process():
    """Run the dashboard again in place, with the same Python and options."""
    command = [sys.executable] + sys.argv + ([] if '--no-browser' in sys.argv else ['--no-browser'])
    if os.name == 'nt':
        subprocess.Popen(command, cwd=os.getcwd())
        os._exit(0)
    os.execv(sys.executable, command)
