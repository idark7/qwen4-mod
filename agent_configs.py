"""Add and update QwenUp entries in local coding-agent configuration files."""
import io
import json
import os
import pathlib
import shlex
import tempfile
from dataclasses import dataclass
from urllib.parse import urlsplit

import tomlkit
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError


PROVIDER = 'qwen4-gguf'
MODEL_IDS = {'qwen4-mod', 'qwen4-35b-a3b-q4_k_m'}


class ConfigError(ValueError):
    pass


# The smallest context the dashboard calls "agent ready". Agent prompts and tools alone use 15-25k, and Hermes
# refuses to start a conversation at 32k (tested), so 64k is the floor.
AGENT_MIN_CONTEXT = 65536
RULES_MARKER = 'QwenUp working rules'
LEGACY_RULES_MARKERS = ('Qwen 4 Mod working rules',)  # Written by releases before the rename.
WORKING_RULES = f"""{RULES_MARKER}: you run on a local model with a limited context window. Older messages are \
summarized or dropped when it fills, so keep your progress on disk, not only in the conversation.
- Break large tasks into small steps. Before multi-step work, write the plan as a checklist in PROGRESS.md in the \
working folder, and tick each item as soon as it is done.
- At the start, and whenever earlier messages seem missing, read PROGRESS.md if it exists and continue from the first \
unfinished item. Never redo finished items.
- Create or change files in parts of at most about 200 lines per tool call. For a long file, write the first part, then \
append or edit the rest in separate calls.
- Never put large data such as base64, minified code or long logs inside a tool call. Save it with a command or refer \
to the existing file.
- Read only what you need: use line ranges and search, and limit command output with head, tail or grep.
- Save finished work to disk before starting the next step.
"""


def agent_limits(context_tokens):
    """What each agent is told about the server: its real context window and a reply cap that leaves room for history."""
    context = max(4096, int(context_tokens))
    return {'context': context, 'output': max(2048, min(16384, context // 4)),
            'compactAt': int(context * 0.75)}


def is_managed_rules(value):
    return not value or (isinstance(value, str) and value.lstrip().startswith((RULES_MARKER, *LEGACY_RULES_MARKERS)))
AGENTS = {
    'codex': 'Codex', 'claude': 'Claude Code', 'omp': 'OMP',
    'hermes': 'Hermes', 'pi': 'Pi', 'opencode': 'OpenCode',
}


def quote_path(path):
    """A path quoted for the user's shell: PowerShell on Windows, POSIX shells elsewhere."""
    if os.name == 'nt':
        return "'" + str(path).replace("'", "''") + "'"
    return shlex.quote(str(path))


def with_env(name, path, command):
    """A launch command that points one environment variable at a folder, for the user's shell."""
    if os.name == 'nt':
        return f'$env:{name}={quote_path(path)}; {command}'
    return f'{name}={quote_path(path)} {command}'


def claude_home_state(document, url, model, limits):
    """Claude Code's own state file in the QwenUp folder: skip the first-run sign-in and theme screens."""
    document['hasCompletedOnboarding'] = True
    return True


def local_endpoint(value):
    if not isinstance(value, str):
        return False
    url = urlsplit(value)
    return (url.scheme == 'http' and url.hostname in {'127.0.0.1', 'localhost', '::1'}
            and not url.username and not url.password and url.path.rstrip('/') in {'', '/v1'})


def read_config(path, text):
    if path.suffix == '.toml':
        return tomlkit.parse(text)
    if path.suffix in {'.yml', '.yaml'}:
        return YAML().load(text) or {}
    return json.loads(text)


def render_config(path, document):
    if path.suffix == '.toml':
        return tomlkit.dumps(document)
    if path.suffix in {'.yml', '.yaml'}:
        stream = io.StringIO()
        YAML().dump(document, stream)
        return stream.getvalue()
    return json.dumps(document, indent=2, ensure_ascii=False) + '\n'


def require_local(settings, field):
    if field in settings and not local_endpoint(settings[field]):
        raise ConfigError('The matching entry has a non-local URL. Review it manually.')


def codex_profile(document, url, model, limits, provider='qwen4_mod', existing_only=False):
    providers = document.setdefault('model_providers', {})
    if existing_only and (document.get('model_provider') != provider or document.get('model') not in MODEL_IDS):
        return False
    if document.get('model_provider', provider) != provider or document.get('model', model) not in MODEL_IDS:
        raise ConfigError('This profile is in use by a different model or provider.')
    configured = providers.setdefault(provider, {})
    require_local(configured, 'base_url')
    document.update(model=model, model_provider=provider)
    configured.update(name=configured.get('name', 'QwenUp'), base_url=url + '/v1', wire_api='responses')
    # A local model can take minutes to read a long first prompt and sends nothing meanwhile. Codex's default idle
    # timeout would cancel that work and start again, over and over.
    configured.setdefault('stream_idle_timeout_ms', 900000)
    # Codex compacts the conversation at model_auto_compact_token_limit, so it never sends more than the server holds.
    document.update(model_context_window=limits['context'], model_auto_compact_token_limit=limits['compactAt'])
    # The server runs with reasoning off. Any other effort, such as one inherited from the user's main Codex config,
    # makes Qwen4's chat template reject every request, and Codex reports it as high demand.
    document['model_reasoning_effort'] = 'none'
    if not existing_only and is_managed_rules(document.get('developer_instructions')):
        document['developer_instructions'] = WORKING_RULES
    return True


def claude_profile(document, url, model, limits):
    env = document.setdefault('env', {})
    require_local(env, 'ANTHROPIC_BASE_URL')
    if document.get('model', model) not in MODEL_IDS:
        raise ConfigError('This Claude settings file is in use by a different model.')
    document['model'] = model
    env.update(ANTHROPIC_BASE_URL=url, ANTHROPIC_AUTH_TOKEN='local',
               ANTHROPIC_MODEL=model, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',
               # Claude Code does not know this model's window and would assume a much larger one.
               CLAUDE_CODE_MAX_CONTEXT_TOKENS=str(limits['context']),
               CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(limits['output']),
               # The server runs with reasoning off; a reasoning effort from Claude Code makes it reject every request.
               MAX_THINKING_TOKENS='0', CLAUDE_CODE_EFFORT_LEVEL='auto', CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING='1')
    return True


def hermes_profile(document, url, model, limits, existing_only=False):
    current = document.get('model')
    if existing_only and (not isinstance(current, dict) or current.get('default') not in MODEL_IDS):
        return False
    section = document.setdefault('model', {})
    if section.get('default', model) not in MODEL_IDS or section.get('provider', 'custom') != 'custom':
        raise ConfigError('This Hermes profile is in use by a different model or provider.')
    require_local(section, 'base_url')
    section.update(provider='custom', default=model, base_url=url + '/v1', context_length=limits['context'])
    section.setdefault('api_key', 'local')
    if not existing_only:
        agent = document.setdefault('agent', {})
        if isinstance(agent, dict) and is_managed_rules(agent.get('system_prompt')):
            agent['system_prompt'] = WORKING_RULES
        if isinstance(agent, dict):
            agent['reasoning_effort'] = 'none'  # Hermes otherwise asks for medium, which the server (reasoning off) rejects.
    return True


def pi_provider(document, url, model, limits):
    providers = document.setdefault('providers', {})
    section = providers.setdefault(PROVIDER, {})
    require_local(section, 'baseUrl')
    models = section.setdefault('models', [])
    if models and any(item['id'] not in MODEL_IDS for item in models):
        raise ConfigError(f'{PROVIDER} also serves another model. Review this provider manually.')
    entry = next((item for item in models if item['id'] == model), None)
    if entry is None:
        entry = next((item for item in models if item['id'] in MODEL_IDS), None)
    if entry is None:
        entry = {'name': 'QwenUp', 'reasoning': False, 'input': ['text'],
                 'contextWindow': 8192, 'maxTokens': 4096}
        models.append(entry)
    entry.update(id=model, reasoning=False, contextWindow=limits['context'], maxTokens=limits['output'])
    # OMP and Pi otherwise send a reasoning effort, which the server (reasoning off) rejects.
    compat = entry.setdefault('compat', {})
    if isinstance(compat, dict):
        compat.update(supportsReasoningEffort=False, reasoningDisableMode='omit')
    section.update(baseUrl=url + '/v1', api='openai-completions')
    section.setdefault('apiKey', 'local')
    return True


def opencode_provider(document, url, model, limits):
    section = document.setdefault('provider', {}).setdefault(PROVIDER, {})
    options = section.setdefault('options', {})
    require_local(options, 'baseURL')
    section.setdefault('npm', '@ai-sdk/openai-compatible')
    section.setdefault('name', 'QwenUp')
    models = section.setdefault('models', {})
    if any(key not in MODEL_IDS for key in models):
        raise ConfigError(f'{PROVIDER} also serves another model. Review this provider manually.')
    options['baseURL'] = url + '/v1'
    if model not in models:
        old = next((key for key in models if key in MODEL_IDS), None)
        models[model] = models.pop(old) if old else {'name': 'QwenUp',
                                                     'limit': {'context': 8192, 'output': 4096}}
    entry = models[model]
    if isinstance(entry, dict):
        entry['limit'] = {**(entry.get('limit') if isinstance(entry.get('limit'), dict) else {}),
                          'context': limits['context'], 'output': limits['output']}
    for key in ('model', 'small_model'):
        if document.get(key) in {f'{PROVIDER}/{alias}' for alias in MODEL_IDS}:
            document[key] = f'{PROVIDER}/{model}'
    return True


def pi_default(document, _url, model, _limits, omp=False):
    if omp:
        settings = document.get('model', {})
        if isinstance(settings, dict) and settings.get('default') in {f'{PROVIDER}/{alias}' for alias in MODEL_IDS}:
            settings['default'] = f'{PROVIDER}/{model}'
            return True
    elif document.get('defaultProvider') == PROVIDER and document.get('defaultModel') in MODEL_IDS:
        document['defaultModel'] = model
        return True
    return False


@dataclass
class Target:
    path: pathlib.Path
    edit: object
    has_entry: object = None
    existing_only: bool = False

    def plan(self, url, model, limits):
        if self.path.is_symlink():
            raise ConfigError('A configuration is a symbolic link. Review it manually.')
        original = self.path.read_bytes() if self.path.exists() else None
        if not original and self.existing_only:
            return None
        document = read_config(self.path, original.decode('utf-8-sig')) if original else {}
        if not isinstance(document, dict):
            raise ConfigError('The configuration must contain a settings object.')
        action = 'update' if (self.has_entry(document) if self.has_entry else original is not None) else 'add'
        before = render_config(self.path, document) if original else None
        if not self.edit(document, url, model, limits):
            return None
        after = render_config(self.path, document)
        return Change(self.path, action if before != after else 'current', original, after)


@dataclass
class Change:
    path: pathlib.Path
    action: str
    original: bytes | None
    content: str

    def apply(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix='.qwen4-config-', delete=False) as staging:
            staged = pathlib.Path(staging.name)
            staging.write(self.content.encode('utf-8'))
        try:
            current = self.path.read_bytes() if self.path.exists() else None
            if self.path.is_symlink() or current != self.original:
                raise ConfigError('The configuration changed. Refresh and try again.')
            if self.original is not None:
                with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=self.path.name + '.qwen4-backup-',
                                                 delete=False) as backup:
                    backup.write(self.original)
            staged.replace(self.path)
        finally:
            staged.unlink(missing_ok=True)


class AgentConfigs:
    def __init__(self, home, data_dir, models_dir):
        self.home, self.data_dir, self.models_dir = home, data_dir, models_dir
        self.rules_file = data_dir / 'agent-profiles' / 'working-rules.md'

    def write_rules(self):
        """The working rules the launch commands append to Claude Code, OMP and Pi. Owned by this app."""
        if self.rules_file.is_symlink():
            raise ConfigError('The working rules file is a symbolic link. Review it manually.')
        if not self.rules_file.exists() or self.rules_file.read_text(encoding='utf-8') != WORKING_RULES:
            self.rules_file.parent.mkdir(parents=True, exist_ok=True)
            staging = self.rules_file.with_suffix('.tmp')
            staging.write_text(WORKING_RULES, encoding='utf-8')
            staging.replace(self.rules_file)

    def targets(self):
        home = self.home
        omp_dir = home / '.omp' / 'agent'
        open_code = pathlib.Path(os.environ.get('XDG_CONFIG_HOME') or home / '.config') / 'opencode'
        open_code_path = open_code / 'opencode.json'
        if not open_code_path.exists() and (open_code / 'opencode.jsonc').exists():
            open_code_path = open_code / 'opencode.jsonc'
        if os.environ.get('OPENCODE_CONFIG'):
            open_code_path = pathlib.Path(os.environ['OPENCODE_CONFIG'])
        hermes_home = home / '.hermes'
        profiles = self.data_dir / 'agent-profiles'
        claude = profiles / 'claude.json'
        # Codex, Claude Code and Pi get their own settings folders. Inside the user's main ones, their skills, plugins,
        # extensions, hooks and tools reach the local model too, which then talks itself through every reply.
        codex_home, claude_home, pi_dir = profiles / 'codex-home', profiles / 'claude-home', profiles / 'pi-agent'
        managed_hermes = hermes_home / 'profiles' / 'qwen4-mod' / 'config.yaml'
        claude_path, rules = quote_path(claude), quote_path(self.rules_file)
        return {
            # Edit and run commands in the project folder, and ask before anything wider (Codex alone starts read-only).
            'codex': (with_env('CODEX_HOME', codex_home, 'codex --sandbox workspace-write --ask-for-approval on-request'), [
                Target(codex_home / 'config.toml', codex_profile),
                Target(self.models_dir / 'codex-home' / 'config.toml',
                       lambda doc, url, model, limits: codex_profile(doc, url, model, limits, 'local_qwen4', True),
                       existing_only=True),
            ]),
            'claude': (with_env('CLAUDE_CONFIG_DIR', claude_home,
                                f'claude --settings {claude_path} --model qwen4-mod --append-system-prompt-file {rules}'),
                       [Target(claude, claude_profile),
                        Target(claude_home / '.claude.json', claude_home_state)]),
            'omp': (f'omp --model qwen4-gguf/qwen4-mod --thinking off --offline --append-system-prompt {rules}', [
                Target(omp_dir / 'models.yml', pi_provider, lambda doc: PROVIDER in doc.get('providers', {})),
                Target(omp_dir / 'config.yml', lambda doc, url, model, limits: pi_default(doc, url, model, limits, omp=True),
                       existing_only=True),
            ]),
            'hermes': ('hermes --profile qwen4-mod', [
                Target(managed_hermes, hermes_profile),
                Target(hermes_home / 'config.yaml',
                       lambda doc, url, model, limits: hermes_profile(doc, url, model, limits, True), existing_only=True),
            ]),
            'pi': (f'pi --agent-dir {quote_path(pi_dir)} --provider qwen4-gguf --model qwen4-mod --thinking off '
                   f'--append-system-prompt {rules}', [
                Target(pi_dir / 'models.json', pi_provider, lambda doc: PROVIDER in doc.get('providers', {})),
                # Set up before Pi had its own folder: keep that copy in step too.
                Target(pathlib.Path(os.environ.get('PI_CODING_AGENT_DIR') or home / '.pi' / 'agent') / 'models.json',
                       lambda doc, *args: PROVIDER in doc.get('providers', {}) and pi_provider(doc, *args),
                       lambda doc: PROVIDER in doc.get('providers', {}), existing_only=True),
            ]),
            'opencode': ('opencode --model qwen4-gguf/qwen4-mod', [
                Target(open_code_path, opencode_provider, lambda doc: PROVIDER in doc.get('provider', {})),
            ]),
        }

    @staticmethod
    def full_access_command(agent, command):
        """The same launch with no approval prompts and no sandbox, for people who want the agent to run freely."""
        if agent == 'codex':
            return command.replace('--sandbox workspace-write --ask-for-approval on-request',
                                   '--dangerously-bypass-approvals-and-sandbox')
        if agent == 'claude':
            return command.replace('claude --settings', 'claude --dangerously-skip-permissions --settings', 1)
        return None

    def review(self, url, model, action=None, selected=(), context_tokens=65536):
        limits = agent_limits(context_tokens)
        results = []
        rules_error = None
        try:
            self.write_rules()
        except (OSError, ConfigError) as error:
            rules_error = f'working-rules.md: {getattr(error, "strerror", None) or error}'

        targets_by_agent = self.targets()
        for agent, (command, targets) in targets_by_agent.items():
            files, errors, changed = [], [], 0
            for target in targets:
                try:
                    plan = target.plan(url, model, limits)
                    if plan is None:
                        continue
                    if agent in selected and plan.action == action:
                        plan.apply()
                        changed += 1
                        plan.action = 'current'
                    files.append({'path': str(plan.path), 'status': plan.action})
                except ConfigError as error:
                    errors.append(f'{target.path.name}: {error}')
                except (OSError, TypeError, KeyError, AttributeError):
                    errors.append(f'{target.path.name}: could not read or write this configuration.')
                except (tomlkit.exceptions.TOMLKitError, YAMLError, ValueError):
                    errors.append(f'{target.path.name}: could not parse this configuration.')
            if rules_error and '--append-system-prompt' in command:
                errors.append(rules_error)
            results.append({'id': agent, 'name': AGENTS[agent], 'command': command,
                            'fullAccessCommand': self.full_access_command(agent, command),
                            'files': files, 'errors': errors, 'changed': changed})
        return results
