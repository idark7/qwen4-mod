import io
import pathlib
import runpy
import tarfile
import tempfile
import unittest
import zipfile

INSTALLER = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / 'installer.py'))


def system(os='linux', arch='x64', gpus=(), cuda=None, vulkan=False, rocm=False, mac=None, libc='glibc'):
    return {'os': os, 'arch': arch, 'osLabel': os, 'cpu': 'cpu', 'ramGB': 32, 'diskFreeGB': 100, 'agents': [],
            'gpus': [{'name': name, 'vendor': INSTALLER['vendor_of'](name), 'memoryGB': None} for name in gpus],
            'cuda': cuda, 'vulkan': vulkan, 'rocm': rocm, 'oneapi': False, 'macVersion': mac,
            'libc': libc if os == 'linux' else None}


def recommended(**kwargs):
    options, key, reason = INSTALLER['options_for'](system(**kwargs))
    return key


class RecommendationTest(unittest.TestCase):
    def test_each_computer_gets_the_right_build(self):
        cases = [
            (dict(os='macos', arch='arm64', gpus=['Apple M4 GPU'], mac=(15, 0)), 'metal'),
            (dict(os='macos', arch='x64', mac=(14, 1)), 'cpu'),
            (dict(gpus=['NVIDIA GeForce RTX 4090'], cuda=(13, 1), vulkan=True), 'cuda13'),
            (dict(gpus=['NVIDIA GeForce RTX 3060'], cuda=(12, 4), vulkan=True), 'cuda12'),
            (dict(gpus=['NVIDIA GeForce GTX 1080'], cuda=(11, 8), vulkan=True), 'vulkan'),
            (dict(gpus=['NVIDIA GeForce RTX 3060']), 'cpu'),
            (dict(gpus=['Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XTX]'], rocm=True, vulkan=True), 'rocm'),
            (dict(gpus=['AMD Radeon RX 7800 XT'], vulkan=True), 'vulkan'),
            (dict(gpus=['Intel(R) Arc(TM) A770 Graphics'], vulkan=True), 'vulkan'),
            (dict(), 'cpu'),
            (dict(os='windows', gpus=['NVIDIA GeForce RTX 5080'], cuda=(13, 0), vulkan=True), 'cuda13'),
            (dict(os='windows', arch='arm64', gpus=['Qualcomm(R) Adreno(TM) X1-85 GPU'], vulkan=True), 'adreno'),
            (dict(os='linux', arch='arm64', gpus=['NVIDIA Orin'], cuda=(13, 0)), 'cuda13'),
            (dict(os='linux', arch='arm64', gpus=['Qualcomm Adreno GPU']), 'snapdragon'),
            (dict(os='android', arch='arm64', gpus=['Qualcomm Adreno GPU']), 'snapdragon'),
            (dict(os='android', arch='arm64'), 'cpu'),
            (dict(os='linux', arch='s390x'), 'cpu'),
        ]
        for kwargs, expected in cases:
            self.assertEqual(recommended(**kwargs), expected, kwargs)

    def test_unsupported_systems_fall_back_to_your_own_build(self):
        for kwargs in (dict(os='macos', arch='arm64', mac=(12, 6)), dict(libc='musl'), dict(os='linux', arch='riscv64'),
                       dict(os='freebsd14', arch='x64')):
            options, key, reason = INSTALLER['options_for'](system(**kwargs))
            self.assertEqual(([option.key for option in options], key), (['own'], 'own'), kwargs)
            self.assertIn('llama-server', reason)

    def test_every_download_is_pinned(self):
        for options in INSTALLER['CATALOG'].values():
            for option in options:
                self.assertTrue(option.assets)
                for name in option.assets:
                    self.assertIn(name, INSTALLER['ASSETS'])


class QuestionsTest(unittest.TestCase):
    def test_agent_selection(self):
        parse, keys = INSTALLER['parse_selection'], list(INSTALLER['AGENTS'])
        self.assertEqual(parse('1, 3', keys), ['codex', 'omp'])
        self.assertEqual(parse('claude pi', keys), ['claude', 'pi'])
        self.assertEqual(parse('all', keys), keys)
        self.assertEqual(parse('none', keys), [])
        self.assertIsNone(parse('9', keys))
        self.assertIsNone(parse('vim', keys))


class UnpackTest(unittest.TestCase):
    def test_archives_merge_into_one_runtime_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            main = root / 'main.tar.gz'
            with tarfile.open(main, 'w:gz') as bundle:
                for name, data in (('llama-b1/llama-server', b'server'), ('llama-b1/libggml.so', b'lib')):
                    info = tarfile.TarInfo(name)
                    info.size, info.mode = len(data), 0o755
                    bundle.addfile(info, io.BytesIO(data))
            extra = root / 'cudart.zip'
            with zipfile.ZipFile(extra, 'w') as bundle:
                bundle.writestr('cudart64_13.dll', b'cuda')
            INSTALLER['safe_extract'](main, root / 'a')
            INSTALLER['safe_extract'](extra, root / 'b')
            server = next((root / 'a').rglob('llama-server'))
            INSTALLER['merge'](INSTALLER['content_root'](root / 'b'), server.parent)
            self.assertEqual(sorted(path.name for path in server.parent.iterdir()),
                             ['cudart64_13.dll', 'libggml.so', 'llama-server'])

    def test_unsafe_archives_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            bad = root / 'bad.tar.gz'
            with tarfile.open(bad, 'w:gz') as bundle:
                info = tarfile.TarInfo('../escape')
                info.size = 1
                bundle.addfile(info, io.BytesIO(b'x'))
            with self.assertRaises(Exception):
                INSTALLER['safe_extract'](bad, root / 'out')
            self.assertFalse((root / 'escape').exists())


class RuntimeUpdateTest(unittest.TestCase):
    def test_newer_builds_are_matched_to_the_same_download(self):
        import sys
        sys.path.insert(0, str(INSTALLER['APP']))
        import runtime_update
        assets = {'llama-b13036-bin-macos-arm64.tar.gz', 'llama-b13036-bin-win-cuda-13.6-x64.zip',
                  'cudart-llama-bin-win-cuda-13.6-x64.zip', 'llama-b13036-bin-ubuntu-x64.tar.gz'}
        build = INSTALLER['BUILD']
        self.assertEqual(runtime_update.find_asset(f'llama-{build}-bin-macos-arm64.tar.gz', 'b13036', assets),
                         'llama-b13036-bin-macos-arm64.tar.gz')
        self.assertEqual(runtime_update.find_asset(f'llama-{build}-bin-win-cuda-13.5-x64.zip', 'b13036', assets),
                         'llama-b13036-bin-win-cuda-13.6-x64.zip')
        self.assertEqual(runtime_update.find_asset('cudart-llama-bin-win-cuda-13.5-x64.zip', 'b13036', assets),
                         'cudart-llama-bin-win-cuda-13.6-x64.zip')
        self.assertIsNone(runtime_update.find_asset(f'llama-{build}-bin-ubuntu-vulkan-x64.tar.gz', 'b13036', assets))

    def test_build_numbers_compare_as_numbers(self):
        number = INSTALLER['build_number']
        self.assertGreater(number('b13036'), number('b12973'))
        self.assertEqual(number(None), -1)
        self.assertEqual(number('v1.1.1'), -1)


class AppUpdateTest(unittest.TestCase):
    def test_versions_compare_as_numbers(self):
        import sys
        sys.path.insert(0, str(INSTALLER['APP']))
        import app_update
        number = app_update.version_tuple
        self.assertGreater(number('v1.10.0'), number('v1.9.3'))
        self.assertEqual(number('1.4.0'), number('v1.4.0'))
        self.assertLess(number('nightly'), number('v0.0.1'))
        app_update.latest_cache['value'] = {'tag': 'v999.0.0'}
        self.assertTrue(app_update.summary()['updateAvailable'])
        app_update.latest_cache['value'] = {'tag': f'v{app_update.VERSION}'}
        self.assertFalse(app_update.summary()['updateAvailable'])
        app_update.latest_cache['value'] = None


class OtherModelsTest(unittest.TestCase):
    def test_loaded_ollama_models_are_found_and_unloaded(self):
        import sys
        sys.path.insert(0, str(INSTALLER['APP']))
        import other_models
        calls, real_fetch, real_lms = [], other_models.fetch, other_models.lms_command

        def fake_fetch(url, body=None, timeout=0.8):
            calls.append((url, body))
            if url.endswith('/api/ps'):
                return {'models': [{'name': 'gemma4:e4b', 'size_vram': 9 * other_models.GIB}]}
            if url.endswith('/api/v0/models'):
                raise OSError('LM Studio is not running')
            return {}
        other_models.fetch, other_models.lms_command = fake_fetch, lambda: None
        try:
            self.assertEqual(other_models.other_servers(), [{'app': 'Ollama', 'canUnload': True, 'sizeGB': 9.0,
                                                             'models': [{'name': 'gemma4:e4b', 'sizeGB': 9.0}]}])
            self.assertEqual(other_models.unload_all(), [])
            self.assertIn(('http://127.0.0.1:11434/api/generate', {'model': 'gemma4:e4b', 'keep_alive': 0}), calls)
        finally:
            other_models.fetch, other_models.lms_command = real_fetch, real_lms


class StartTest(unittest.TestCase):
    def test_saved_choices_reach_the_app(self):
        command = INSTALLER['start_command']({'models': '/data/models', 'llamaServer': '/opt/llama-server'}, ['--port', '9000'])
        self.assertEqual(command[1:], [str(INSTALLER['APP'] / 'qwenup.py'), '--models', '/data/models',
                                       '--llama-server', '/opt/llama-server', '--port', '9000'])
        self.assertEqual(INSTALLER['start_command']({})[2:], [])

    def test_models_folder_given_after_setup_is_saved(self):
        module = INSTALLER['remember_models'].__globals__  # run_path hands back a copy; patch the real globals
        saved, real_save, real_say = [], module['save_state'], module['say']
        module['save_state'], module['say'] = saved.append, lambda *args: None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                folder = str(pathlib.Path(tmp).resolve())
                state = INSTALLER['remember_models']({'backend': 'metal'}, tmp)
                self.assertEqual(state['models'], folder)
                self.assertEqual(saved, [state])
                self.assertEqual(INSTALLER['start_command'](state)[2:4], ['--models', folder])
                with self.assertRaises(INSTALLER['InstallError']):
                    INSTALLER['remember_models']({}, str(pathlib.Path(tmp) / 'missing'))
        finally:
            module['save_state'], module['say'] = real_save, real_say


if __name__ == '__main__':
    unittest.main()
