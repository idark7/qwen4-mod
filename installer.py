#!/usr/bin/env python3
"""QwenUp installer.

Works out what this computer is (system, processor, memory, graphics), confirms it with
you, asks how you will use Qwen4, then installs the Python environment and the matching
llama.cpp runtime, sets up your coding agents and starts the dashboard.

Standard library only: it runs before the app's own environment exists. Run it again to
start the app. Add --reconfigure to change the setup, or --dry-run to see what it detects.
Options the installer does not know (for example --port) are passed on to the app.
"""
import argparse
import ctypes
import datetime
import hashlib
import http.client
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile

if sys.version_info < (3, 10):
    sys.exit('QwenUp needs Python 3.10 or later. This is Python %d.%d.' % sys.version_info[:2])

APP = pathlib.Path(__file__).resolve().parent
DATA = APP / '.qwen4-mod'
STATE_FILE = DATA / 'install.json'
RUNTIME = APP / 'runtime'
VENV = APP / '.venv'
DEFAULT_MODELS = APP / 'models'
WORK = DATA / 'installer'
BUILD = 'b13041'
RELEASE_URL = f'https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/'
DEFAULT_API_PORT = 8080
DASHBOARD = 'http://127.0.0.1:8091/'
AGENTS = {'codex': 'Codex', 'claude': 'Claude Code', 'omp': 'OMP', 'hermes': 'Hermes', 'pi': 'Pi', 'opencode': 'OpenCode'}

# Every llama.cpp download the installer may use, pinned to the tested build: name -> (sha256, bytes).
ASSETS = {
    'cudart-llama-b13041-bin-ubuntu-cuda-12.8-x64.tar.gz': ('afbcd285b362cb4bf58c2c8d7afb1b07c0191535f88304251cda4c5a7d59061b', 594379645),
    'cudart-llama-b13041-bin-ubuntu-cuda-13.5-arm64.tar.gz': ('ca4d32cb558f53188ec86ef158aeb00dd5c40f27c5a447d788f52a354ade78b3', 559873942),
    'cudart-llama-b13041-bin-ubuntu-cuda-13.5-x64.tar.gz': ('4bbafcdcc56dffccb9a9159eba700d19724e8da10c428c60c8d810069e1060dd', 444080276),
    'cudart-llama-bin-win-cuda-12.4-x64.zip': ('8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6', 391443627),
    'cudart-llama-bin-win-cuda-13.5-arm64.zip': ('f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca', 278821062),
    'cudart-llama-bin-win-cuda-13.5-x64.zip': ('c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba', 426314199),
    'llama-b13041-bin-android-arm64-snapdragon.tar.gz': ('9b350d0260972944794e2a68134ba2ccb1744929e54a1c21b5dc8c0a5f3b01d2', 72853386),
    'llama-b13041-bin-android-arm64.tar.gz': ('f3c46a17562a30a30d160e4dbd905f3493ba4a809d500c46f77b079fd21e319c', 84506869),
    'llama-b13041-bin-linux-arm64-snapdragon.tar.gz': ('e643bc09c2aac66940350aa13eeaa0748b58ad08a19a18f779e2ef896b009178', 28955383),
    'llama-b13041-bin-macos-arm64.tar.gz': ('83ffec2854024e57601771881029bc06d730ae6f2b3de6b990ada24823472c64', 17195556),
    'llama-b13041-bin-macos-x64.tar.gz': ('f9af8801395ae03c74682f5046142d4e82c08f5586c0478ac40d7a8e2276bbc4', 12803107),
    'llama-b13041-bin-ubuntu-arm64.tar.gz': ('3ffe6acc7078816c6297aeb56a7469f3df6389a552d1572e634bfd4a28915a17', 19359041),
    'llama-b13041-bin-ubuntu-cuda-12.8-x64.tar.gz': ('59833dd1371f6c125420658287d23116eac05ea3ef35ae78e86f4b2b5f5a5b34', 230300989),
    'llama-b13041-bin-ubuntu-cuda-13.5-arm64.tar.gz': ('84256d6e3cff8643854fd2837e4a212a4b8e8d14722da27994a084a7717a43e8', 229079772),
    'llama-b13041-bin-ubuntu-cuda-13.5-x64.tar.gz': ('7eb98510a2b1665332ba62faf3d25aa90611d449dc271807a9f4ef73e6ef8d59', 234086803),
    'llama-b13041-bin-ubuntu-openvino-2026.5-x64.tar.gz': ('2fd5f3377b53af04fd5a14e7e34957c1c7dba0aad9cc3ab688d3b751ff2499e8', 124136707),
    'llama-b13041-bin-ubuntu-rocm-10.0-x64.tar.gz': ('357ee2c9ee04aaff2b3417afabd8df052efe08a238a811a5a3d7e6a67b3232d9', 306503126),
    'llama-b13041-bin-ubuntu-s390x.tar.gz': ('685929e83d25d0ba563f5a43440bcb5a7de83d054ed9b94c75d4d205179b8b44', 18106597),
    'llama-b13041-bin-ubuntu-sycl-fp16-x64.tar.gz': ('f2ac8aec83c7bf3cc6fc15343fd994bc97d4f9e60ba7092605bc0485371c2e44', 71696001),
    'llama-b13041-bin-ubuntu-vulkan-arm64.tar.gz': ('3bbf393ef7c6dc5f549a049f66e5e2a96c471e6d962f44a876d999e94cac31c1', 29386760),
    'llama-b13041-bin-ubuntu-vulkan-x64.tar.gz': ('bc65518324c4d59b3fc00fd3ca398839f3ba4a3315d63de1a166820164cb6099', 36597448),
    'llama-b13041-bin-ubuntu-x64.tar.gz': ('dd5996d2b31493e9de650e9751aaaed3d4fc019b7c92073f9c3024b7cf61ed9a', 23819012),
    'llama-b13041-bin-ubuntu-zdnn-s390x.tar.gz': ('7679df72fa57e0b21d18bb206441e1b9f4e1a6b3bbf7304cf772a07ef84db298', 14671890),
    'llama-b13041-bin-win-cpu-arm64.zip': ('11fc88dcd75c5e7d720b2bdf80dc698df711796bdd544177a9d8f1a6058982de', 13560673),
    'llama-b13041-bin-win-cpu-x64.zip': ('014e9f29c16027b371c8bb6e73feb77b55a34db41a809ed0feba23d9c8699282', 25631494),
    'llama-b13041-bin-win-cuda-12.4-x64.zip': ('2ae09b558791c36751b331750d9a78d7993347f50e09b0348653c5803239bd6d', 376350373),
    'llama-b13041-bin-win-cuda-13.5-arm64.zip': ('40e6726f69c863e809821d122340e168f3502a63c6c48dca1fd6f291b5952bd5', 222332100),
    'llama-b13041-bin-win-cuda-13.5-x64.zip': ('bd889d3a05ed7c0977419cf6b135d6b365b3d6abb3327a48a9cdc81ab161e9f5', 235210736),
    'llama-b13041-bin-win-opencl-adreno-arm64.zip': ('17a9ca5f54ea0fbbe9c83b23b509336714a61d36a3c96ed5faf20bb393eaf388', 14680080),
    'llama-b13041-bin-win-openvino-2026.5-x64.zip': ('c245c7220630e24b74da9331498e293b07354221859b2a4cf75233005532c951', 107651373),
    'llama-b13041-bin-win-rocm-10.0-x64.zip': ('0791ec789a1a71f388953334139feb8f6db6bc45baa347017a102b970584474d', 315209438),
    'llama-b13041-bin-win-sycl-x64.zip': ('cf2dea57fac109c122c1f7c81679cc63594b54cfb6418821af8f29941ced26f0', 174622090),
    'llama-b13041-bin-win-vulkan-arm64.zip': ('1e95b0188415a1bd02f09235c475b012e195939c076d54cebd9762be32699d46', 26165714),
    'llama-b13041-bin-win-vulkan-x64.zip': ('ffacea74db634e3a7db98977f1026e4222fdb8fdd8a738e89ec305c8d82b458a', 38683520),
}


class InstallError(Exception):
    pass


class Option:
    """One way to run llama.cpp on this computer: a prebuilt download, or the user's own build."""

    def __init__(self, key, label, assets=(), needs=''):
        self.key, self.label, self.assets, self.needs = key, label, list(assets), needs

    @property
    def size(self):
        return sum(ASSETS[name][1] for name in self.assets)


def llama(name):
    return f'llama-{BUILD}-bin-{name}'


def cudart(name):
    return f'cudart-llama-{BUILD}-bin-{name}'


def win_cudart(name):
    return f'cudart-llama-bin-{name}'


CATALOG = {
    ('macos', 'arm64'): [Option('metal', 'Apple Silicon GPU (Metal)', [llama('macos-arm64.tar.gz')])],
    ('macos', 'x64'): [Option('cpu', 'Intel Mac (CPU)', [llama('macos-x64.tar.gz')])],
    ('linux', 'x64'): [
        Option('cuda13', 'NVIDIA GPU with CUDA 13', [llama('ubuntu-cuda-13.5-x64.tar.gz'), cudart('ubuntu-cuda-13.5-x64.tar.gz')],
               'an NVIDIA driver that supports CUDA 13'),
        Option('cuda12', 'NVIDIA GPU with CUDA 12 (older drivers)', [llama('ubuntu-cuda-12.8-x64.tar.gz'), cudart('ubuntu-cuda-12.8-x64.tar.gz')],
               'an NVIDIA driver that supports CUDA 12'),
        Option('rocm', 'AMD GPU with ROCm', [llama('ubuntu-rocm-10.0-x64.tar.gz')], 'ROCm installed'),
        Option('vulkan', 'Any GPU with Vulkan (NVIDIA, AMD, Intel)', [llama('ubuntu-vulkan-x64.tar.gz')], 'a Vulkan graphics driver'),
        Option('sycl', 'Intel GPU with SYCL', [llama('ubuntu-sycl-fp16-x64.tar.gz')], 'the Intel oneAPI runtime'),
        Option('openvino', 'Intel CPU, GPU or NPU with OpenVINO', [llama('ubuntu-openvino-2026.5-x64.tar.gz')], 'the OpenVINO runtime'),
        Option('cpu', 'CPU only (works everywhere, slowest)', [llama('ubuntu-x64.tar.gz')]),
    ],
    ('linux', 'arm64'): [
        Option('cuda13', 'NVIDIA GPU with CUDA 13 (Jetson, Grace)', [llama('ubuntu-cuda-13.5-arm64.tar.gz'), cudart('ubuntu-cuda-13.5-arm64.tar.gz')],
               'an NVIDIA driver that supports CUDA 13'),
        Option('vulkan', 'Any GPU with Vulkan', [llama('ubuntu-vulkan-arm64.tar.gz')], 'a Vulkan graphics driver'),
        Option('snapdragon', 'Snapdragon (Qualcomm)', [llama('linux-arm64-snapdragon.tar.gz')]),
        Option('cpu', 'CPU only (works everywhere, slowest)', [llama('ubuntu-arm64.tar.gz')]),
    ],
    ('linux', 's390x'): [
        Option('zdnn', 'IBM Z with zDNN', [llama('ubuntu-zdnn-s390x.tar.gz')], 'an IBM z16 or later'),
        Option('cpu', 'CPU only', [llama('ubuntu-s390x.tar.gz')]),
    ],
    ('android', 'arm64'): [
        Option('snapdragon', 'Snapdragon (Qualcomm)', [llama('android-arm64-snapdragon.tar.gz')]),
        Option('cpu', 'CPU only', [llama('android-arm64.tar.gz')]),
    ],
    ('windows', 'x64'): [
        Option('cuda13', 'NVIDIA GPU with CUDA 13', [llama('win-cuda-13.5-x64.zip'), win_cudart('win-cuda-13.5-x64.zip')],
               'an NVIDIA driver that supports CUDA 13'),
        Option('cuda12', 'NVIDIA GPU with CUDA 12 (older drivers)', [llama('win-cuda-12.4-x64.zip'), win_cudart('win-cuda-12.4-x64.zip')],
               'an NVIDIA driver that supports CUDA 12'),
        Option('rocm', 'AMD GPU with ROCm (HIP)', [llama('win-rocm-10.0-x64.zip')], 'the AMD HIP SDK'),
        Option('vulkan', 'Any GPU with Vulkan (NVIDIA, AMD, Intel)', [llama('win-vulkan-x64.zip')], 'a current graphics driver'),
        Option('sycl', 'Intel GPU with SYCL', [llama('win-sycl-x64.zip')], 'the Intel oneAPI runtime'),
        Option('openvino', 'Intel CPU, GPU or NPU with OpenVINO', [llama('win-openvino-2026.5-x64.zip')], 'the OpenVINO runtime'),
        Option('cpu', 'CPU only (works everywhere, slowest)', [llama('win-cpu-x64.zip')]),
    ],
    ('windows', 'arm64'): [
        Option('adreno', 'Snapdragon GPU (Adreno, OpenCL)', [llama('win-opencl-adreno-arm64.zip')]),
        Option('vulkan', 'Any GPU with Vulkan', [llama('win-vulkan-arm64.zip')], 'a current graphics driver'),
        Option('cuda13', 'NVIDIA GPU with CUDA 13', [llama('win-cuda-13.5-arm64.zip'), win_cudart('win-cuda-13.5-arm64.zip')],
               'an NVIDIA driver that supports CUDA 13'),
        Option('cpu', 'CPU only (works everywhere, slowest)', [llama('win-cpu-arm64.zip')]),
    ],
}
OWN = Option('own', 'Use a llama-server I already have')


# ---------------------------------------------------------------- output and questions

COLOR = False
AUTO = False


def color(text, code):
    return f'\033[{code}m{text}\033[0m' if COLOR else text


def bold(text): return color(text, '1')
def green(text): return color(text, '32')
def yellow(text): return color(text, '33')
def red(text): return color(text, '31')
def dim(text): return color(text, '2')


def say(text=''):
    print(text, flush=True)


def heading(step, total, title):
    say()
    say(bold(f'Step {step} of {total} · {title}'))


def ask(prompt, default=''):
    if AUTO:
        say(f'{prompt} {dim(default or "(default)")}')
        return default
    try:
        answer = input(f'{prompt} ').strip()
    except EOFError:
        return default
    return answer or default


def ask_yes(question, default=True):
    if AUTO:
        say(f'{question} {dim("yes" if default else "no")}')
        return default
    while True:
        answer = ask(f'{question} [{"Y/n" if default else "y/N"}]').lower()
        if not answer:
            return default
        if answer in ('y', 'yes'):
            return True
        if answer in ('n', 'no'):
            return False
        say('  Please type y or n.')


def ask_number(prompt, count, default):
    while True:
        answer = ask(f'{prompt} [1-{count}, Enter = {default}]', str(default))
        if answer.isdigit() and 1 <= int(answer) <= count:
            return int(answer)
        say(f'  Please type a number from 1 to {count}.')


def parse_selection(answer, keys):
    """'1,3' / 'all' / 'none' / 'codex claude' -> selected agent keys, or None if not understood."""
    answer = answer.strip().lower()
    if answer == 'all':
        return list(keys)
    if answer in ('none', '0', '-'):
        return []
    chosen = []
    for part in re.split(r'[,\s]+', answer):
        if part.isdigit() and 1 <= int(part) <= len(keys):
            part = keys[int(part) - 1]
        if part not in keys:
            return None
        if part not in chosen:
            chosen.append(part)
    return chosen


def size_text(size):
    return f'{size / 1e9:.1f} GB' if size >= 1e9 else f'{size / 1e6:.0f} MB'


# ---------------------------------------------------------------- detection

def run(command, timeout=20):
    try:
        return subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ''


def detect_os():
    if 'com.termux' in os.environ.get('PREFIX', '') or sys.platform == 'android' or hasattr(sys, 'getandroidapilevel'):
        return 'android'
    if sys.platform == 'darwin':
        return 'macos'
    if sys.platform == 'win32':
        return 'windows'
    return 'linux' if sys.platform.startswith('linux') else sys.platform


def detect_arch(os_name):
    machine = platform.machine().lower()
    if os_name == 'windows':
        try:  # The real processor, even when Python itself runs under x64 emulation on ARM.
            kernel, process, native = ctypes.windll.kernel32, ctypes.c_ushort(), ctypes.c_ushort()
            if kernel.IsWow64Process2(kernel.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(native)):
                machine = {0xAA64: 'arm64', 0x8664: 'amd64'}.get(native.value, machine)
        except (AttributeError, OSError):
            pass
    if os_name == 'macos' and run(['sysctl', '-n', 'sysctl.proc_translated']).strip() == '1':
        machine = 'arm64'  # Python running under Rosetta on Apple Silicon.
    return {'x86_64': 'x64', 'amd64': 'x64', 'x64': 'x64', 'aarch64': 'arm64', 'arm64': 'arm64'}.get(machine, machine)


def detect_ram_gb(os_name):
    try:
        if os_name == 'macos':
            return int(run(['sysctl', '-n', 'hw.memsize']).strip()) / 2 ** 30
        if os_name == 'windows':
            class Status(ctypes.Structure):
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + \
                           [(name, ctypes.c_ulonglong) for name in ('total', 'free', 'pt', 'pf', 'vt', 'vf', 'ef')]
            status = Status()
            status.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.total / 2 ** 30
        with open('/proc/meminfo') as info:
            for line in info:
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) / 2 ** 20
    except (OSError, ValueError, AttributeError):
        pass
    return 0.0


def detect_cpu(os_name):
    if os_name == 'macos':
        name = run(['sysctl', '-n', 'machdep.cpu.brand_string']).strip()
    elif os_name == 'windows':
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
            name = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            name = ''
    else:
        name = ''
        try:
            with open('/proc/cpuinfo') as info:
                for line in info:
                    if line.split(':')[0].strip() in ('model name', 'Hardware', 'Model'):
                        name = line.split(':', 1)[1].strip()
                        break
        except OSError:
            pass
    return name or platform.processor() or platform.machine()


def detect_os_label(os_name):
    if os_name == 'macos':
        return f'macOS {platform.mac_ver()[0]}'
    if os_name == 'windows':
        build = platform.version().split('.')[-1]
        return f'Windows {"11" if build.isdigit() and int(build) >= 22000 else platform.release()} (build {build})'
    if os_name == 'android':
        return f'Android {run(["getprop", "ro.build.version.release"]).strip()} (Termux)'.replace('  ', ' ')
    try:
        return platform.freedesktop_os_release().get('PRETTY_NAME', 'Linux')
    except (OSError, AttributeError):
        return platform.system()


def vendor_of(name):
    text = name.lower()
    for vendor, words in (('nvidia', ('nvidia', 'geforce', 'quadro', 'tesla')), ('amd', ('amd', 'radeon', 'ati ')),
                          ('intel', ('intel',)), ('qualcomm', ('qualcomm', 'adreno', 'snapdragon')), ('apple', ('apple',))):
        if any(word in text for word in words):
            return vendor
    return 'other'


def nvidia_gpus():
    gpus = []
    for line in run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits']).splitlines():
        parts = [part.strip() for part in line.split(',')]
        if parts and parts[0]:
            memory = float(parts[1]) / 1024 if len(parts) > 1 and parts[1].replace('.', '').isdigit() else None
            gpus.append({'name': parts[0], 'vendor': 'nvidia', 'memoryGB': memory})
    return gpus


def cuda_version():
    match = re.search(r'CUDA Version:\s*(\d+)\.(\d+)', run(['nvidia-smi']))
    return (int(match.group(1)), int(match.group(2))) if match else None


def detect_gpus(os_name, arch, cpu):
    gpus = nvidia_gpus()
    if os_name == 'macos':
        if arch == 'arm64':
            return [{'name': f'{cpu} GPU (shares system memory)', 'vendor': 'apple', 'memoryGB': None}]
        names = re.findall(r'Chipset Model:\s*(.+)', run(['system_profiler', 'SPDisplaysDataType']))
        return [{'name': name.strip(), 'vendor': vendor_of(name), 'memoryGB': None} for name in names]
    if os_name == 'windows':
        names = run(['powershell', '-NoProfile', '-Command',
                     'Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }']).splitlines()
    elif os_name == 'android':
        maker = run(['getprop', 'ro.soc.manufacturer']).strip() + ' ' + run(['getprop', 'ro.hardware']).strip()
        names = ['Qualcomm Adreno GPU'] if re.search(r'qualcomm|qcom|qti', maker, re.I) else []
    else:
        names = [line.split(': ', 1)[1] for line in run(['lspci']).splitlines()
                 if re.search(r'VGA|3D|Display', line) and ': ' in line]
        if not names:  # No lspci: read the vendor IDs the kernel reports.
            ids = {'0x10de': 'NVIDIA GPU', '0x1002': 'AMD GPU', '0x8086': 'Intel GPU', '0x5143': 'Qualcomm Adreno GPU'}
            for vendor in sorted(pathlib.Path('/sys/class/drm').glob('card[0-9]*/device/vendor')):
                try:
                    name = ids.get(vendor.read_text().strip())
                except OSError:
                    name = None
                if name and name not in names:
                    names.append(name)
        if arch == 'arm64' and not names and b'qcom' in read_bytes('/proc/device-tree/compatible'):
            names = ['Qualcomm Adreno GPU']
    for name in names:
        name = name.strip()
        vendor = vendor_of(name)
        if not name or 'basic display' in name.lower() or 'remote' in name.lower():
            continue
        if vendor == 'nvidia' and any(gpu['vendor'] == 'nvidia' for gpu in gpus):
            continue  # nvidia-smi already listed these, with their memory.
        gpus.append({'name': name, 'vendor': vendor, 'memoryGB': None})
    return gpus


def read_bytes(path):
    try:
        return pathlib.Path(path).read_bytes()
    except OSError:
        return b''


def has_vulkan(os_name):
    if os_name == 'windows':
        return (pathlib.Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'vulkan-1.dll').exists()
    if os_name in ('linux', 'android'):
        return bool(shutil.which('vulkaninfo')) or 'libvulkan.so.1' in run(['ldconfig', '-p']) or \
            any(pathlib.Path(folder, 'libvulkan.so.1').exists() for folder in
                ('/usr/lib', '/usr/lib64', '/usr/lib/x86_64-linux-gnu', '/usr/lib/aarch64-linux-gnu', '/system/lib64'))
    return False


def has_rocm(os_name):
    if os_name == 'windows':
        return bool(os.environ.get('HIP_PATH'))
    return bool(shutil.which('rocminfo')) or pathlib.Path('/opt/rocm').is_dir()


def has_oneapi(os_name):
    if os_name == 'windows':
        return bool(os.environ.get('ONEAPI_ROOT'))
    return pathlib.Path('/opt/intel/oneapi').is_dir() or bool(shutil.which('sycl-ls'))


def detect():
    os_name = detect_os()
    arch = detect_arch(os_name)
    cpu = detect_cpu(os_name)
    gpus = detect_gpus(os_name, arch, cpu)
    system = {
        'os': os_name, 'arch': arch, 'osLabel': detect_os_label(os_name), 'cpu': cpu,
        'ramGB': detect_ram_gb(os_name), 'gpus': gpus, 'cuda': None, 'vulkan': False, 'rocm': False, 'oneapi': False,
        'macVersion': None, 'libc': None, 'diskFreeGB': shutil.disk_usage(APP).free / 2 ** 30,
        'agents': [key for key in AGENTS if shutil.which(key)],
    }
    if any(gpu['vendor'] == 'nvidia' for gpu in gpus):
        system['cuda'] = cuda_version()
    if os_name != 'macos':
        system.update(vulkan=has_vulkan(os_name), rocm=has_rocm(os_name), oneapi=has_oneapi(os_name))
    if os_name == 'macos':
        system['macVersion'] = tuple(int(part) for part in (platform.mac_ver()[0] or '0').split('.')[:2] if part.isdigit())
    if os_name == 'linux':
        system['libc'] = platform.libc_ver()[0] or 'unknown'
    return system


def options_for(system):
    """The choices for this computer, plus the key of the one we recommend and why."""
    options = [option for option in CATALOG.get((system['os'], system['arch']), [])]
    problem = None
    if system['os'] == 'macos' and system['macVersion'] and system['macVersion'] < (13, 3):
        problem = 'The prebuilt llama.cpp needs macOS 13.3 or later.'
    elif system['os'] == 'linux' and system['libc'] not in ('glibc', None) and options:
        problem = 'The prebuilt llama.cpp needs glibc, and this Linux uses a different C library (for example musl).'
    elif not options:
        problem = f'There is no prebuilt llama.cpp for {system["osLabel"]} on {system["arch"]}.'
    if problem:
        return [OWN], 'own', problem + ' Build llama.cpp yourself and point the installer to its llama-server.'
    keys = {option.key for option in options}
    vendors = {gpu['vendor'] for gpu in system['gpus']}
    cuda = system['cuda']
    if system['os'] == 'macos':
        key = options[0].key
        reason = 'Apple Silicon runs Qwen4 on its GPU with Metal.' if key == 'metal' else 'Intel Macs run Qwen4 on the CPU.'
    elif 'nvidia' in vendors and cuda and cuda >= (13, 0) and 'cuda13' in keys:
        key, reason = 'cuda13', f'Your NVIDIA driver supports CUDA {cuda[0]}.{cuda[1]}, the fastest option for NVIDIA GPUs.'
    elif 'nvidia' in vendors and cuda and cuda >= (12, 0) and 'cuda12' in keys:
        key, reason = 'cuda12', f'Your NVIDIA driver supports CUDA {cuda[0]}.{cuda[1]}. Update the driver to use the CUDA 13 build.'
    elif 'amd' in vendors and system['rocm'] and 'rocm' in keys:
        key, reason = 'rocm', 'You have an AMD GPU and ROCm is installed.'
    elif 'qualcomm' in vendors and 'adreno' in keys:
        key, reason = 'adreno', 'Snapdragon PCs run Qwen4 best on the Adreno GPU.'
    elif 'qualcomm' in vendors and 'snapdragon' in keys:
        key, reason = 'snapdragon', 'This build is tuned for Snapdragon chips.'
    elif vendors - {'other'} and system['vulkan'] and 'vulkan' in keys:
        names = ', '.join(sorted(vendor.upper() if vendor in ('amd',) else vendor.capitalize() for vendor in vendors - {'other'}))
        key, reason = 'vulkan', f'Vulkan works with your {names} GPU without extra software.'
    elif system['os'] == 'android' and 'snapdragon' in keys and 'qualcomm' in vendors:
        key, reason = 'snapdragon', 'This build is tuned for Snapdragon chips.'
    else:
        key = 'cpu' if 'cpu' in keys else options[-1].key
        reason = 'No supported GPU driver was found, so Qwen4 runs on the CPU.'
        if 'nvidia' in vendors:
            reason = 'An NVIDIA GPU was found but its driver did not answer. Install the NVIDIA driver for GPU speed.'
        elif vendors - {'other'}:
            reason = 'A GPU was found but no Vulkan driver. Install the graphics driver for GPU speed.'
    return options + [OWN], key, reason


def option_ready(option, system):
    """Whether what the option needs was found on this computer (shown as a hint, not enforced)."""
    vendors = {gpu['vendor'] for gpu in system['gpus']}
    cuda = system['cuda']
    return {
        'cuda13': bool(cuda and cuda >= (13, 0)), 'cuda12': bool(cuda and cuda >= (12, 0)),
        'rocm': 'amd' in vendors and system['rocm'], 'vulkan': system['vulkan'], 'sycl': system['oneapi'],
        'adreno': 'qualcomm' in vendors, 'snapdragon': 'qualcomm' in vendors,
    }.get(option.key, True)


def show_system(system):
    say(f'  {"System":<12} {system["osLabel"]} · {system["arch"]}')
    say(f'  {"Processor":<12} {system["cpu"]}')
    say(f'  {"Memory":<12} {system["ramGB"]:.0f} GB')
    if system['gpus']:
        for index, gpu in enumerate(system['gpus']):
            memory = f' · {gpu["memoryGB"]:.0f} GB' if gpu['memoryGB'] else ''
            say(f'  {"Graphics" if index == 0 else "":<12} {gpu["name"]}{memory}')
    else:
        say(f'  {"Graphics":<12} none found')
    extras = []
    if system['cuda']:
        extras.append(f'CUDA {system["cuda"][0]}.{system["cuda"][1]} driver')
    if system['vulkan']:
        extras.append('Vulkan')
    if system['rocm']:
        extras.append('ROCm')
    if system['oneapi']:
        extras.append('Intel oneAPI')
    if extras:
        say(f'  {"Drivers":<12} {", ".join(extras)}')
    say(f'  {"Free disk":<12} {system["diskFreeGB"]:.0f} GB')
    if system['ramGB'] and system['ramGB'] < 8:
        say(yellow('  Qwen4 needs about 8 GB of memory or more. The app will show what fits, if anything.'))


# ---------------------------------------------------------------- installing

def venv_python():
    return VENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def runtime_binary(folder=RUNTIME):
    return folder / ('llama-server.exe' if os.name == 'nt' else 'llama-server')


def load_state():
    try:
        state = json.loads(STATE_FILE.read_text(encoding='utf-8'))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(state):
    DATA.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')


def installed(state):
    if not state.get('backend') or not venv_python().exists():
        return False
    server = pathlib.Path(state['llamaServer']) if state.get('llamaServer') else runtime_binary()
    return server.is_file()


def python_environment():
    if not venv_python().exists() or run([str(venv_python()), '-c', 'print(1)']).strip() != '1':
        if VENV.exists():
            shutil.rmtree(VENV)
        result = subprocess.run([sys.executable, '-m', 'venv', str(VENV)], capture_output=True, text=True, errors='replace')
        if result.returncode != 0:
            hint = ''
            if 'ensurepip' in result.stdout + result.stderr:
                hint = ' On Debian or Ubuntu, run: sudo apt install python3-venv'
            raise InstallError(f'Could not create the Python environment.{hint}\n{result.stderr.strip()[-600:]}')
    result = subprocess.run([str(venv_python()), '-m', 'pip', 'install', '--disable-pip-version-check', '-q',
                             '-r', str(APP / 'requirements.txt')], capture_output=True, text=True, errors='replace')
    if result.returncode != 0:
        hint = ' On Termux, run: pkg install clang python-psutil' if detect_os() == 'android' else ''
        raise InstallError(f'Could not install the Python packages.{hint}\n{(result.stdout + result.stderr).strip()[-900:]}')


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def show_progress(done, total, label):
    if not sys.stdout.isatty():
        return
    width = 24
    fraction = min(1, done / total) if total else 0
    bar = '#' * int(width * fraction)
    sys.stdout.write(f'\r  {label[:38]:<38} [{bar:<{width}}] {fraction * 100:3.0f}%  {size_text(done)} of {size_text(total)} ')
    sys.stdout.flush()


def fetch(url, target, size, label, progress=None):
    """Download url to target. Connections that end early are resumed from the last byte received."""
    progress = progress or show_progress
    try:
        with open(target, 'wb') as handle:
            done, stalls = 0, 0
            while done < size:
                headers = {'User-Agent': 'qwenup-installer'}
                if done:
                    headers['Range'] = f'bytes={done}-'
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                    if done and response.status != 206:  # The server ignored the range: start over.
                        handle.seek(0)
                        handle.truncate()
                        done = 0
                    before = done
                    while True:
                        try:
                            block = response.read(1 << 20)
                        except (OSError, http.client.HTTPException):
                            break
                        if not block:
                            break
                        handle.write(block)
                        done += len(block)
                        progress(done, size, label)
                stalls = 0 if done > before else stalls + 1
                if stalls >= 3:
                    raise OSError(f'the download stopped at {size_text(done)} of {size_text(size)}')
        if sys.stdout.isatty():
            say()
    except urllib.error.URLError as error:
        if 'CERTIFICATE_VERIFY_FAILED' in str(error) and shutil.which('curl'):
            # Python.org's macOS Python has no certificates until Install Certificates.command runs. curl has them.
            if subprocess.run(['curl', '-fL', '--retry', '3', '-o', str(target), url]).returncode != 0:
                raise
        else:
            raise


def download(name, folder):
    sha, size = ASSETS[name]
    target = folder / name
    if target.exists() and file_sha256(target) == sha:
        return target
    partial = folder / (name + '.part')
    for attempt in range(3):
        try:
            fetch(RELEASE_URL + name, partial, size, name)
            break
        except (OSError, urllib.error.URLError) as error:
            if attempt == 2:
                hint = ''
                if 'CERTIFICATE_VERIFY_FAILED' in str(error):
                    hint = ' Python cannot check HTTPS certificates. On a Mac, run Install Certificates.command from your Python folder.'
                raise InstallError(f'Could not download {name}: {error}.{hint}')
            say(yellow(f'  Download interrupted ({error}). Trying again…'))
    if file_sha256(partial) != sha:
        partial.unlink()
        raise InstallError(f'{name} did not match its published checksum, so it was not used. Try again.')
    partial.replace(target)
    return target


def safe_extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    if archive.name.endswith('.zip'):
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.namelist():
                if not (root / member).resolve().is_relative_to(root):
                    raise InstallError(f'{archive.name} contains an unsafe path: {member}')
            bundle.extractall(destination)
        return
    with tarfile.open(archive) as bundle:
        if hasattr(tarfile, 'data_filter'):
            bundle.extractall(destination, filter='data')
            return
        for member in bundle.getmembers():
            target = (root / member.name).resolve()
            link = (target.parent / member.linkname).resolve() if member.issym() or member.islnk() else target
            if not target.is_relative_to(root) or not link.is_relative_to(root) or member.isdev():
                raise InstallError(f'{archive.name} contains an unsafe path: {member.name}')
        bundle.extractall(destination)


def content_root(folder):
    """Step into an archive's single top-level folder, if it has one."""
    entries = list(folder.iterdir())
    return content_root(entries[0]) if len(entries) == 1 and entries[0].is_dir() else folder


def merge(source, target):
    for item in source.iterdir():
        destination = target / item.name
        if item.is_dir() and not item.is_symlink() and destination.is_dir():
            merge(item, destination)
            continue
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        elif destination.exists() or destination.is_symlink():
            destination.unlink()
        shutil.move(str(item), str(destination))


def build_number(tag):
    """b12973 -> 12973. Anything else counts as older than every build."""
    match = re.fullmatch(r'b(\d+)', tag or '')
    return int(match.group(1)) if match else -1


def unpack_runtime(archives, work):
    """Unpack llama.cpp archives into one folder that holds llama-server, and return that folder."""
    main = None
    for index, archive in enumerate(archives):
        folder = work / f'unpacked-{index}'
        safe_extract(archive, folder)
        archive.unlink()
        if main is None:
            found = [path for path in folder.rglob('llama-server*') if path.name in ('llama-server', 'llama-server.exe')]
            if not found:
                raise InstallError(f'{archive.name} does not contain llama-server.')
            main = found[0].parent
        else:
            merge(content_root(folder), main)
    if os.name != 'nt':
        for path in main.iterdir():
            if path.is_file() and path.name.startswith('llama-'):
                path.chmod(path.stat().st_mode | 0o755)
    return main


def install_runtime(option, previous):
    if (previous.get('backend') == option.key and build_number(previous.get('build')) >= build_number(BUILD)
            and not previous.get('llamaServer') and runtime_binary().is_file()):
        say(f'  {green("✓")} llama.cpp {previous["build"]} ({option.label}) is already installed.')
        return
    needed = option.size * 2.2 / 2 ** 30
    free = shutil.disk_usage(APP).free / 2 ** 30
    if free < needed:
        raise InstallError(f'llama.cpp needs about {needed:.1f} GB of free space while installing. {free:.1f} GB is free.')
    if WORK.exists():
        shutil.rmtree(WORK)
    downloads = WORK / 'downloads'
    downloads.mkdir(parents=True)
    archives = [download(name, downloads) for name in option.assets]
    say('  Unpacking…')
    main = unpack_runtime(archives, WORK)
    old = None
    if RUNTIME.exists() or RUNTIME.is_symlink():
        ours = previous.get('backend') and not previous.get('llamaServer')
        old = RUNTIME.with_name('runtime.replaced' if ours else 'runtime.backup-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
        if old.exists():
            shutil.rmtree(old)
        RUNTIME.rename(old)
        if not ours:
            say(f'  Your previous runtime folder was kept as {old.name}.')
    shutil.move(str(main), str(RUNTIME))
    if old is not None and old.name == 'runtime.replaced':
        shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(WORK, ignore_errors=True)
    say(f'  {green("✓")} Installed llama.cpp {BUILD} in runtime/')


def check_runtime(binary, option):
    result = subprocess.run([str(binary), '--version'], capture_output=True, text=True, errors='replace', timeout=60)
    if result.returncode != 0:
        detail = (result.stdout + result.stderr).strip()[-600:]
        raise InstallError(f'llama-server did not start ({detail or "no output"}). '
                           'The build may need a driver or library that is missing. Run the installer again with --reconfigure to pick another option.')
    version = next((line for line in (result.stdout + result.stderr).splitlines() if line.startswith('version')), 'version unknown')
    say(f'  {green("✓")} llama-server works ({version.strip()})')
    devices = subprocess.run([str(binary), '--list-devices'], capture_output=True, text=True, errors='replace', timeout=60)
    lines = [line.strip() for line in (devices.stdout + devices.stderr).splitlines()
             if re.match(r'\s+\S+.*:', line) and 'MiB' in line]
    for line in lines:
        say(f'    {line}')
    if not lines and option.key not in ('cpu', 'own'):
        say(yellow('  No GPU was listed. Qwen4 will still run, on the CPU. Check the graphics driver, or reinstall with --reconfigure.'))


def saved_api_port():
    try:
        port = json.loads((DATA / 'connection.json').read_text(encoding='utf-8')).get('port')
        return port if type(port) is int and 1024 <= port <= 65535 else DEFAULT_API_PORT
    except (OSError, ValueError, AttributeError):
        return DEFAULT_API_PORT


AGENT_SETUP = '''
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
from agent_configs import AgentConfigs
configs = AgentConfigs(pathlib.Path.home(), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
selected, context = sys.argv[5].split(','), int(sys.argv[6])
configs.review(sys.argv[4], 'qwen4-mod', 'add', selected, context)
print(json.dumps(configs.review(sys.argv[4], 'qwen4-mod', 'update', selected, context)))
'''


def setup_agents(selected, models, ram_gb):
    context = 65536 if ram_gb < 48 else 131072
    url = f'http://127.0.0.1:{saved_api_port()}'
    result = subprocess.run([str(venv_python()), '-c', AGENT_SETUP, str(APP), str(DATA), str(models), url, ','.join(selected),
                             str(context)], capture_output=True, text=True, errors='replace')
    try:
        report = json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        say(yellow(f'  Could not set up the agents: {result.stderr.strip()[-400:]}'))
        say('  You can do it later in the dashboard under Coding agents.')
        return
    for agent in report:
        if agent['id'] not in selected:
            continue
        if agent['errors']:
            say(yellow(f'  ! {agent["name"]}: {"; ".join(agent["errors"])}'))
        else:
            say(f'  {green("✓")} {agent["name"]:<12} start it with: {bold(agent["command"])}')
    say(dim(f'  Set for a {context // 1024}k context. The dashboard updates them each time a model loads.'))


def desktop_folder():
    if os.name == 'nt':
        folder = run(['powershell', '-NoProfile', '-Command', "[Environment]::GetFolderPath('Desktop')"]).strip()
        return pathlib.Path(folder) if folder else pathlib.Path.home() / 'Desktop'
    configured = run(['xdg-user-dir', 'DESKTOP']).strip() if shutil.which('xdg-user-dir') else ''
    return pathlib.Path(configured) if configured else pathlib.Path.home() / 'Desktop'


def create_shortcut(os_name):
    if os_name == 'macos':
        path = desktop_folder() / 'QwenUp.command'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'#!/bin/sh\ncd {shell_quote(str(APP))} && exec ./install.sh "$@"\n', encoding='utf-8')
        path.chmod(0o755)
        return path
    if os_name == 'windows':
        path = desktop_folder() / 'QwenUp.lnk'
        path.parent.mkdir(parents=True, exist_ok=True)
        script = ('$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:Q4_LINK); '
                  '$s.TargetPath = $env:Q4_TARGET; $s.WorkingDirectory = $env:Q4_DIR; '
                  '$s.Description = "Start QwenUp"; $s.Save()')
        environment = {**os.environ, 'Q4_LINK': str(path), 'Q4_TARGET': str(APP / 'QwenUp.bat'), 'Q4_DIR': str(APP)}
        subprocess.run(['powershell', '-NoProfile', '-Command', script], env=environment, capture_output=True, check=True)
        return path
    if os_name == 'linux':
        applications = pathlib.Path(os.environ.get('XDG_DATA_HOME') or pathlib.Path.home() / '.local' / 'share') / 'applications'
        applications.mkdir(parents=True, exist_ok=True)
        launcher = str(APP / 'install.sh').replace('\\', '\\\\').replace('"', '\\"').replace('`', '\\`').replace('$', '\\$')
        entry = ('[Desktop Entry]\nType=Application\nName=QwenUp\nComment=Run Qwen4 locally\n'
                 f'Exec="{launcher}"\nPath={APP}\nTerminal=true\nCategories=Development;\n')
        path = applications / 'qwenup.desktop'
        path.write_text(entry, encoding='utf-8')
        path.chmod(0o755)
        return path
    return None


def shell_quote(text):
    return "'" + text.replace("'", "'\\''") + "'"


def start_command(state, extra=()):
    command = [str(venv_python()), str(APP / 'qwenup.py')]
    if state.get('models'):
        command += ['--models', state['models']]
    if state.get('llamaServer'):
        command += ['--llama-server', state['llamaServer']]
    return command + list(extra)


def remember_models(state, value):
    """Save a --models folder given after setup, so this start and later ones use it."""
    folder = pathlib.Path(value).expanduser().resolve()
    if not folder.is_dir():
        raise InstallError(f'{folder} is not a folder.')
    state['models'] = None if folder == DEFAULT_MODELS else str(folder)
    save_state(state)
    say(f'Models folder: {folder}')
    return state


def start(state, extra):
    port = next((extra[i + 1] for i, item in enumerate(extra[:-1]) if item == '--port'), None)
    address = f'http://127.0.0.1:{port}/' if port else DASHBOARD
    say()
    say(bold('Starting QwenUp.') + f' The dashboard opens in your browser ({address}).')
    say('Keep this window open while you use it. Press Ctrl+C here to quit.')
    say()
    command = start_command(state, extra)
    if os.name == 'nt':
        sys.exit(subprocess.call(command))
    os.execv(command[0], command)


def how_to_start(os_name):
    if os_name == 'macos':
        return 'double-click "QwenUp.command" in the app folder, or run ./install.sh'
    if os_name == 'windows':
        return 'double-click "QwenUp.bat" in the app folder, or run .\\install.ps1'
    return 'run ./install.sh in the app folder'


# ---------------------------------------------------------------- onboarding

def choose_backend(args, system):
    options, recommended, reason = options_for(system)
    keys = [option.key for option in options]
    if args.backend:
        if args.backend not in keys:
            raise InstallError(f'--backend must be one of: {", ".join(keys)}')
        chosen = options[keys.index(args.backend)]
    else:
        say(f'  {green("Recommended:")} {options[keys.index(recommended)].label}. {reason}')
        say()
        for number, option in enumerate(options, 1):
            notes = []
            if option.assets:
                notes.append(size_text(option.size))
            if option.key == recommended:
                notes.append(green('recommended'))
            elif option.needs and not option_ready(option, system):
                notes.append(yellow(f'needs {option.needs}'))
            say(f'  {number}) {option.label}' + (dim('  · ') + dim(' · ').join(notes) if notes else ''))
        say(dim('  If something above was detected wrongly, just pick the option that matches your hardware.'))
        chosen = options[ask_number('Your choice', len(options), keys.index(recommended) + 1) - 1]
    own = None
    if chosen.key == 'own':
        while True:
            answer = args.llama_server or ask('Full path to your llama-server:')
            path = pathlib.Path(answer.strip().strip('"\'')).expanduser().resolve() if answer.strip() else None
            if path and path.is_file() and os.access(path, os.X_OK):
                own = str(path)
                break
            if args.llama_server or AUTO:
                raise InstallError(f'No llama-server was found at {answer!r}.')
            say('  That file was not found or cannot be run. Try again.')
    return chosen, own


def choose_agents(args, system):
    keys = list(AGENTS)
    if args.agents is not None:
        wanted = system['agents'] if args.agents == 'detected' else parse_selection(args.agents, keys)
        if wanted is None:
            raise InstallError(f'--agents takes names from: {", ".join(keys)}, or all, none or detected.')
        return wanted
    say('  1) Chat in the browser')
    say('  2) Chat, and use Qwen4 with my coding agents')
    default = 2 if system['agents'] else 1
    if ask_number('Your choice', 2, default) == 1:
        return []
    say()
    for number, key in enumerate(keys, 1):
        found = green('installed') if key in system['agents'] else dim('not found')
        say(f'  {number}) {AGENTS[key]:<12} {found}')
    say(dim('  Only a separate QwenUp profile is added. Your normal agent settings stay as they are.'))
    preset = ','.join(str(keys.index(key) + 1) for key in system['agents']) or 'all'
    while True:
        chosen = parse_selection(ask(f'Agents to set up: numbers like 1,3, or all, or none [Enter = {preset}]', preset) or preset, keys)
        if chosen is not None:
            return chosen
        say('  Type numbers from the list, separated by commas, or all, or none.')


def choose_models(args, system):
    if args.models:
        folder = pathlib.Path(args.models).expanduser().resolve()
    else:
        say('  Models are large: one Qwen4 download is often 10–25 GB.')
        say(f'  Default folder: {DEFAULT_MODELS}  ({system["diskFreeGB"]:.0f} GB free)')
        while True:
            answer = ask('Press Enter to use it, or type another folder:')
            folder = pathlib.Path(answer.strip().strip('"\'')).expanduser().resolve() if answer.strip() else DEFAULT_MODELS
            try:
                folder.mkdir(parents=True, exist_ok=True)
                break
            except OSError as error:
                if AUTO:
                    raise InstallError(f'Cannot use {folder}: {error.strerror}')
                say(f'  Cannot use that folder: {error.strerror}. Try another.')
        if folder != DEFAULT_MODELS:
            say(f'  {shutil.disk_usage(folder).free / 2 ** 30:.0f} GB free there.')
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def onboarding(args, previous):
    total = 5
    heading(1, total, 'Your computer')
    say('  Checking your hardware…')
    system = detect()
    show_system(system)
    if not ask_yes('Does this look right?', True):
        say('  No problem. In the next step, pick the option that matches your hardware.')

    heading(2, total, 'How Qwen4 will run')
    option, own = choose_backend(args, system)

    heading(3, total, 'How you will use Qwen4')
    agents = choose_agents(args, system)

    heading(4, total, 'Where to keep models')
    models = choose_models(args, system)

    shortcut = False
    if system['os'] in ('macos', 'windows', 'linux'):
        place = {'macos': 'on your Desktop', 'windows': 'on your Desktop', 'linux': 'in your applications menu'}[system['os']]
        shortcut = args.shortcut if args.shortcut is not None else ask_yes(f'Add a QwenUp shortcut {place}?', True)

    heading(5, total, 'Review')
    runtime_text = f'{option.label} · {size_text(option.size)} download' if option.assets else own
    rows = [('llama.cpp', runtime_text), ('Python setup', 'a private environment in .venv'),
            ('Coding agents', ', '.join(AGENTS[key] for key in agents) or 'none'), ('Models folder', str(models)),
            ('Shortcut', 'yes' if shortcut else 'no')]
    for label, value in rows:
        say(f'  {label:<14} {value}')
    if not ask_yes('Install now?', True):
        raise KeyboardInterrupt

    say()
    say(bold('Installing'))
    say('  Setting up Python packages…')
    python_environment()
    say(f'  {green("✓")} Python packages ready')
    if option.assets:
        install_runtime(option, previous)
    binary = pathlib.Path(own) if own else runtime_binary()
    check_runtime(binary, option)
    state = {'version': 1, 'build': BUILD if option.assets else None, 'backend': option.key, 'assets': option.assets,
             'llamaServer': own, 'models': None if models == DEFAULT_MODELS else str(models), 'agents': agents,
             'installedAt': datetime.datetime.now().isoformat(timespec='seconds')}
    save_state(state)
    if agents:
        say('  Setting up coding agents…')
        setup_agents(agents, models, system['ramGB'])
    if shortcut:
        try:
            path = create_shortcut(system['os'])
            if path:
                say(f'  {green("✓")} Shortcut: {path}')
        except (OSError, subprocess.SubprocessError) as error:
            say(yellow(f'  Could not create the shortcut: {error}'))
    say()
    say(green(bold('QwenUp is installed.')))
    say(f'  Next time, {how_to_start(system["os"])}.')
    say('  In the dashboard, the Setup guide suggests a model that fits and downloads it for you.')
    return state


def dry_run():
    system = detect()
    show_system(system)
    options, recommended, reason = options_for(system)
    say()
    for option in options:
        mark = green('→') if option.key == recommended else ' '
        say(f' {mark} {option.key:<11} {option.label}' + (f'  ({size_text(option.size)})' if option.assets else ''))
    say(f'  {reason}')
    say(f'  Agents found: {", ".join(AGENTS[key] for key in system["agents"]) or "none"}')


def main(argv=None):
    global AUTO, COLOR
    parser = argparse.ArgumentParser(description='Install and start QwenUp. Other options are passed on to the app.')
    parser.add_argument('--yes', '-y', action='store_true', help='accept the recommended answers without asking')
    parser.add_argument('--reconfigure', action='store_true', help='run the setup again even if already installed')
    parser.add_argument('--dry-run', action='store_true', help='only show what is detected and recommended')
    parser.add_argument('--backend', metavar='KEY', help='llama.cpp build to install, for example metal, cuda13, vulkan, cpu or own')
    parser.add_argument('--llama-server', metavar='PATH', help='with --backend own: your llama-server')
    parser.add_argument('--agents', metavar='LIST', help='coding agents to set up: codex,claude,omp,hermes,pi,opencode, all, none or detected')
    parser.add_argument('--models', metavar='DIR', help='folder for model files')
    parser.add_argument('--shortcut', dest='shortcut', action='store_true', default=None, help='add a shortcut')
    parser.add_argument('--no-shortcut', dest='shortcut', action='store_false', help='do not add a shortcut')
    parser.add_argument('--no-start', action='store_true', help='do not start the app afterwards')
    args, extra = parser.parse_known_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors='replace')
        except AttributeError:
            pass
    COLOR = sys.stdout.isatty() and 'NO_COLOR' not in os.environ
    if COLOR and os.name == 'nt':
        os.system('')  # Turns on colour support in the Windows console.
    AUTO = args.yes or not sys.stdin.isatty()
    if args.dry_run:
        dry_run()
        return 0
    state = load_state()
    if installed(state) and not args.reconfigure:
        if args.no_start:
            say('QwenUp is already installed. Run with --reconfigure to change the setup.')
            return 0
        if args.models:
            try:
                state = remember_models(state, args.models)
            except InstallError as error:
                say(red(str(error)))
                return 1
        start(state, extra)
    say(bold('Welcome to QwenUp'))
    say('This sets up everything to run Qwen4 on this computer. It takes a few minutes.')
    if AUTO and not args.yes:
        say(dim('No keyboard input is available, so the recommended answers are used.'))
    try:
        state = onboarding(args, state)
    except KeyboardInterrupt:
        say()
        say('Installation stopped. Run the installer again any time to continue.')
        return 1
    except (InstallError, OSError, subprocess.SubprocessError) as error:
        say()
        say(red(f'Installation could not finish: {error}'))
        say('Fix the problem above, then run the installer again. Finished steps are skipped.')
        return 1
    if not args.no_start and ask_yes('Open QwenUp now?', True):
        start(state, extra)
    return 0


if __name__ == '__main__':
    sys.exit(main())
