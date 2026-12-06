"""Resumable Hugging Face downloads managed by the local dashboard."""
import hashlib
import http.client
import json
import re
import shutil
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

CHUNK = 1024 * 1024
REPO_PATTERN = r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*'


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != 'https':
            raise OSError('The Hub returned an insecure redirect.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_hub(url, token='', offset=0):
    target = urlsplit(url)
    if target.scheme != 'https' or target.netloc != 'huggingface.co':
        raise ValueError('Only Hugging Face HTTPS downloads are supported.')
    headers = {'Accept-Encoding': 'identity'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
    req = Request(url, headers=headers)
    if token:
        # urllib does not copy unredirected headers to CDN requests.
        req.add_unredirected_header('Authorization', 'Bearer ' + token)
    return build_opener(SecureRedirect()).open(req, timeout=20)


class DownloadManager:
    def __init__(self, root, manifest):
        self.root = root.resolve()
        self.manifest = manifest
        self.lock = threading.RLock()
        self.jobs = {}
        self.token = ''
        self.worker = None
        if manifest.exists():
            self.jobs = json.loads(manifest.read_text(encoding='utf-8'))
        for job in self.jobs.values():
            if job['status'] in {'queued', 'downloading', 'pausing', 'verifying'}:
                job['status'] = 'paused'
        self.save()

    def save(self):
        temp = self.manifest.with_suffix('.tmp')
        temp.write_text(json.dumps(self.jobs, indent=2), encoding='utf-8')
        temp.replace(self.manifest)

    def folder(self, job):
        path = self.root.joinpath(*job['directory'].split('/'))
        resolved = path.resolve()
        if resolved != path or not resolved.is_relative_to(self.root):
            raise ValueError('The download folder must be a local directory in the model library.')
        return path

    def path(self, job, file, *, partial=False):
        name = file['name']
        if not name or name in {'.', '..'} or any(c in name for c in '/\\:*?"<>|'):
            raise ValueError('Invalid download filename.')
        path = self.folder(job) / (name + '.partial' if partial else name)
        if path.is_symlink():
            raise ValueError('Linked download files are unsupported.')
        return path

    def file_progress(self, job, file):
        try:
            local = self.path(job, file)
            if local.is_file() and local.stat().st_size == file['bytes']:
                return file['bytes']
            partial = self.path(job, file, partial=True)
            return min(partial.stat().st_size, file['bytes']) if partial.is_file() else 0
        except (OSError, ValueError):
            return 0

    def snapshot(self):
        with self.lock:
            return {
                'tokenSet': bool(self.token),
                'jobs': [{
                    'id': job_id, 'repo': job['repo'], 'file': job['file'],
                    'status': job['status'], 'error': job.get('error', ''),
                    'bytes': sum(file['bytes'] for file in job['files']),
                    'received': sum(self.file_progress(job, file) for file in job['files']),
                    'parts': len(job['files']),
                } for job_id, job in self.jobs.items()],
            }

    def set_token(self, token):
        if not isinstance(token, str) or (token and not re.fullmatch(r'hf_[A-Za-z0-9_-]{8,256}', token)):
            raise ValueError('Enter a Hugging Face access token or clear the field.')
        with self.lock:
            self.token = token

    def queue(self, model):
        repo = model['repo']
        if not re.fullmatch(REPO_PATTERN, repo, re.ASCII):
            raise ValueError('Invalid Hugging Face repository.')
        name = Path(model['file']).stem
        directory = repo + '/' + name
        key = hashlib.sha256(directory.encode()).hexdigest()[:24]
        with self.lock:
            if key in self.jobs:
                return key
            job = dict(repo=repo, file=model['file'], directory=directory,
                       files=model['downloadFiles'], status='queued')
            folder = self.folder(job)
            if folder.exists():
                raise ValueError('A folder for this variant already exists. Use the local model or choose another variant.')
            for file in job['files']:
                self.path(job, file)
            if shutil.disk_usage(self.root).free < sum(file['bytes'] for file in job['files']):
                raise ValueError('There is not enough free disk space for all model files.')
            folder.mkdir(parents=True, exist_ok=False)
            self.jobs[key] = job
            self.save()
            self.kick()
        return key

    def action(self, key, action, *, allow_delete):
        with self.lock:
            job = self.jobs.get(key)
            if job is None:
                raise ValueError('Download not found.')
            status = job['status']
            if action == 'pause' and status in {'queued', 'downloading', 'verifying'}:
                job['status'] = 'paused' if status == 'queued' else 'pausing'
            elif action == 'resume' and status in {'paused', 'error'}:
                job['status'], job['error'] = 'queued', ''
            elif action == 'delete':
                if status in {'downloading', 'verifying', 'pausing'}:
                    raise ValueError('Wait until the download has paused before deleting it.')
                if not allow_delete and any(self.path(job, file).exists() for file in job['files']):
                    raise ValueError('Unload the model before deleting downloaded files.')
                for file in job['files']:
                    self.path(job, file).unlink(missing_ok=True)
                    self.path(job, file, partial=True).unlink(missing_ok=True)
                try:
                    self.folder(job).rmdir()
                except OSError:
                    pass
                del self.jobs[key]
            else:
                raise ValueError('This action is unavailable for the current download state.')
            self.save()
            if action == 'resume':
                self.kick()

    def kick(self):
        if not self.worker or not self.worker.is_alive():
            self.worker = threading.Thread(target=self.work, daemon=True)
            self.worker.start()

    def work(self):
        while True:
            with self.lock:
                job = next((job for job in self.jobs.values() if job['status'] == 'queued'), None)
                if job is None:
                    self.worker = None
                    return
                job['status'] = 'downloading'
                self.save()
            try:
                for file in job['files']:
                    if not self.download(job, file):
                        break
                with self.lock:
                    job['status'] = 'paused' if job['status'] == 'pausing' else 'completed'
            except (OSError, ValueError, http.client.HTTPException) as error:
                with self.lock:
                    if job['status'] == 'pausing':
                        job['status'] = 'paused'
                    else:
                        job['status'] = 'error'
                        if isinstance(error, HTTPError):
                            job['error'] = f'Hugging Face returned HTTP {error.code}. Check access, token, or try again.'
                        elif isinstance(error, ValueError):
                            job['error'] = str(error)
                        else:
                            job['error'] = 'The transfer was interrupted. Check the network and disk space, then resume.'
            with self.lock:
                self.save()

    def download(self, job, file):
        local = self.path(job, file)
        partial = self.path(job, file, partial=True)
        if local.is_file():
            if local.stat().st_size == file['bytes']:
                return True
            raise ValueError('A local file already exists with an unexpected size.')
        with self.lock:
            if job['status'] == 'pausing':
                return False
            job['status'] = 'downloading'
            token = self.token
        offset = partial.stat().st_size if partial.is_file() else 0
        if offset > file['bytes']:
            partial.unlink()
            offset = 0
        if shutil.disk_usage(self.root).free < file['bytes'] - offset:
            raise ValueError('Free more disk space before resuming this download.')
        if offset < file['bytes']:
            with open_hub(file['url'], token, offset) as response:
                if offset and response.status == 206:
                    span = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if not span or int(span[1]) != offset or int(span[3]) != file['bytes']:
                        raise ValueError('The server returned a mismatched resume range.')
                elif response.status == 200:
                    offset = 0
                else:
                    raise ValueError('Unexpected download response.')
                with partial.open('ab' if offset else 'wb') as sink:
                    while offset < file['bytes']:
                        if job['status'] == 'pausing':
                            return False
                        block = response.read(min(CHUNK, file['bytes'] - offset))
                        if not block:
                            break
                        sink.write(block)
                        offset += len(block)
        if offset != file['bytes']:
            raise ValueError('Download stopped early. Resume to complete the file.')
        with self.lock:
            if job['status'] == 'pausing':
                return False
            job['status'] = 'verifying'
        if file.get('sha256'):
            digest = hashlib.sha256()
            with partial.open('rb') as source:
                for block in iter(lambda: source.read(CHUNK), b''):
                    if job['status'] == 'pausing':
                        return False
                    digest.update(block)
            if digest.hexdigest() != file['sha256']:
                partial.unlink()
                raise ValueError('The checksum did not match. Resume to download this file again.')
        with self.lock:
            if job['status'] == 'pausing':
                return False
            if local.exists():
                raise ValueError('A file with this name appeared while downloading.')
            partial.rename(local)
        return True
