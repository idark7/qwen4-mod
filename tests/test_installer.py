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


class StartTest(unittest.TestCase):
    def test_saved_choices_reach_the_app(self):
        command = INSTALLER['start_command']({'models': '/data/models', 'llamaServer': '/opt/llama-server'}, ['--port', '9000'])
        self.assertEqual(command[1:], [str(INSTALLER['APP'] / 'qwen4-mod.py'), '--models', '/data/models',
                                       '--llama-server', '/opt/llama-server', '--port', '9000'])
        self.assertEqual(INSTALLER['start_command']({})[2:], [])


if __name__ == '__main__':
    unittest.main()
