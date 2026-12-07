import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import tomlkit
from ruamel.yaml import YAML

from agent_configs import AGENTS, RULES_MARKER, AgentConfigs, agent_limits


class AgentConfigTests(unittest.TestCase):
    def test_add_and_update_all_profiles_preserves_other_settings(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            home = root / 'home'
            configs = AgentConfigs(home, root / 'app files', root / 'models')
            managed = home / '.omp' / 'agent' / 'models.yml'
            managed.parent.mkdir(parents=True)
            original = '# Personal config\nproviders:\n  another:\n    baseUrl: https://example.invalid/v1\n'
            managed.write_text(original, encoding='utf-8')
            endpoint = 'http://127.0.0.1:8092'
            alias = 'qwen4-mod'
            preview = configs.review(endpoint, alias)
            self.assertEqual({item['id'] for item in preview}, set(AGENTS))
            self.assertEqual(managed.read_text(encoding='utf-8'), original)
            self.assertFalse((home / '.codex').exists())

            added = configs.review(endpoint, alias, 'add', AGENTS)
            self.assertTrue(all(item['changed'] == len(item['files']) and not item['errors'] for item in added), added)
            self.assertIn(original, managed.read_text(encoding='utf-8'))
            backups = list(managed.parent.glob('models.yml.qwen4-backup-*'))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding='utf-8'), original)

            new_endpoint = 'http://127.0.0.1:8095'
            updated = configs.review(new_endpoint, alias, 'update', AGENTS)
            self.assertTrue(all(item['changed'] == 1 and not item['errors'] for item in updated), updated)
            for item in updated:
                for file in item['files']:
                    if file['path'].endswith('.claude.json'):
                        continue  # Claude Code's own state file holds no endpoint.
                    text = Path(file['path']).read_text(encoding='utf-8')
                    self.assertIn(new_endpoint, text)
                    self.assertIn(alias, text)
                    self.assertNotIn(endpoint, text)
            unchanged = configs.review(new_endpoint, alias, 'update', AGENTS)
            self.assertTrue(all(item['changed'] == 0 and not item['errors'] for item in unchanged))

    def test_never_replaces_remote_provider_or_exposes_parse_errors(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            home = Path(directory)
            configs = AgentConfigs(home, home / 'app data', home / 'models')
            path = home / 'app data' / 'agent-profiles' / 'pi-agent' / 'models.json'
            path.parent.mkdir(parents=True)
            body = json.dumps({'providers': {'qwen4-gguf': {'baseUrl': 'https://example.invalid/v1'}}})
            path.write_text(body, encoding='utf-8')
            results = configs.review('http://127.0.0.1:8092', 'qwen4-mod', 'update', ['pi'])
            pi = next(item for item in results if item['id'] == 'pi')
            self.assertIn('non-local', pi['errors'][0])
            self.assertEqual(path.read_text(encoding='utf-8'), body)
            path.write_text('{"secret-value-here', encoding='utf-8')
            results = configs.review('http://127.0.0.1:8092', 'qwen4-mod', 'update', ['pi'])
            self.assertNotIn('secret-value-here', str(results))


    def test_agents_learn_the_real_context_and_get_working_rules(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            home = root / 'home'
            configs = AgentConfigs(home, root / 'app files', root / 'models')
            endpoint = 'http://127.0.0.1:8092'
            added = configs.review(endpoint, 'qwen4-mod', 'add', AGENTS, 65536)
            self.assertTrue(all(not item['errors'] for item in added), added)
            limits = agent_limits(65536)
            self.assertEqual(limits, {'context': 65536, 'output': 16384, 'compactAt': 49152})

            codex = tomlkit.parse((root / 'app files' / 'agent-profiles' / 'codex-home' / 'config.toml').read_text(encoding='utf-8'))
            self.assertEqual((codex['model_context_window'], codex['model_auto_compact_token_limit']), (65536, 49152))
            self.assertTrue(codex['developer_instructions'].startswith(RULES_MARKER))
            self.assertEqual(codex['model_reasoning_effort'], 'none')  # The server runs with reasoning off.
            self.assertEqual(codex['model_providers']['qwen4_mod']['stream_idle_timeout_ms'], 900000)
            claude = json.loads((root / 'app files' / 'agent-profiles' / 'claude.json').read_text(encoding='utf-8'))
            self.assertEqual(claude['env']['CLAUDE_CODE_MAX_CONTEXT_TOKENS'], '65536')
            self.assertEqual(claude['env']['CLAUDE_CODE_MAX_OUTPUT_TOKENS'], '16384')
            self.assertEqual(claude['env']['MAX_THINKING_TOKENS'], '0')
            omp = YAML().load((home / '.omp' / 'agent' / 'models.yml').read_text(encoding='utf-8'))
            self.assertFalse(omp['providers']['qwen4-gguf']['models'][0]['compat']['supportsReasoningEffort'])
            hermes = YAML().load((home / '.hermes' / 'profiles' / 'qwen4-mod' / 'config.yaml').read_text(encoding='utf-8'))
            self.assertEqual(hermes['model']['context_length'], 65536)
            self.assertTrue(hermes['agent']['system_prompt'].startswith(RULES_MARKER))
            self.assertEqual(hermes['agent']['reasoning_effort'], 'none')
            pi = json.loads((root / 'app files' / 'agent-profiles' / 'pi-agent' / 'models.json').read_text(encoding='utf-8'))
            self.assertEqual(pi['providers']['qwen4-gguf']['models'][0]['contextWindow'], 65536)
            opencode = json.loads((home / '.config' / 'opencode' / 'opencode.json').read_text(encoding='utf-8'))
            self.assertEqual(opencode['provider']['qwen4-gguf']['models']['qwen4-mod']['limit'],
                             {'context': 65536, 'output': 16384})

            rules = root / 'app files' / 'agent-profiles' / 'working-rules.md'
            self.assertTrue(rules.read_text(encoding='utf-8').startswith(RULES_MARKER))
            commands = {item['id']: item['command'] for item in added}
            # Codex and Claude Code run in their own settings folders, away from the user's skills and plugins.
            self.assertIn('CODEX_HOME=', commands['codex'])
            self.assertIn('--ask-for-approval on-request', commands['codex'])
            full = {item['id']: item['fullAccessCommand'] for item in added}
            self.assertIn('codex --dangerously-bypass-approvals-and-sandbox', full['codex'])
            self.assertNotIn('--sandbox', full['codex'])
            self.assertIn('claude --dangerously-skip-permissions --settings', full['claude'])
            self.assertIsNone(full['pi'])
            self.assertIn('CLAUDE_CONFIG_DIR=', commands['claude'])
            self.assertIn('--agent-dir', commands['pi'])
            self.assertFalse((home / '.codex').exists())
            self.assertFalse((home / '.pi').exists())  # Pi is only kept in sync there if it was set up there before.
            self.assertTrue(json.loads((root / 'app files' / 'agent-profiles' / 'claude-home' / '.claude.json')
                                       .read_text(encoding='utf-8'))['hasCompletedOnboarding'])
            self.assertIn('--thinking off --offline', commands['omp'])
            for agent in ('claude', 'omp', 'pi'):
                self.assertIn('--append-system-prompt', commands[agent])
                self.assertIn(str(rules), commands[agent])

            # Loading the model with another context marks every agent for update.
            changed = configs.review(endpoint, 'qwen4-mod', None, (), 131072)
            for item in changed:
                self.assertIn('update', {file['status'] for file in item['files']}, item['id'])
            configs.review(endpoint, 'qwen4-mod', 'update', AGENTS, 131072)
            codex = tomlkit.parse((root / 'app files' / 'agent-profiles' / 'codex-home' / 'config.toml').read_text(encoding='utf-8'))
            self.assertEqual(codex['model_context_window'], 131072)

    def test_user_instructions_are_never_replaced(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            home = Path(directory)
            configs = AgentConfigs(home, home / 'app data', home / 'models')
            path = home / 'app data' / 'agent-profiles' / 'codex-home' / 'config.toml'
            path.parent.mkdir(parents=True)
            path.write_text('developer_instructions = "My own rules"\n', encoding='utf-8')
            configs.review('http://127.0.0.1:8092', 'qwen4-mod', 'update', ['codex'], 65536)
            codex = tomlkit.parse(path.read_text(encoding='utf-8'))
            self.assertEqual(codex['developer_instructions'], 'My own rules')
            self.assertEqual(codex['model_context_window'], 65536)

    def test_small_contexts_still_leave_room_to_reply(self):
        self.assertEqual(agent_limits(8192)['output'], 2048)
        self.assertEqual(agent_limits(1048576)['output'], 16384)
        self.assertEqual(agent_limits(100)['context'], 4096)


if __name__ == '__main__':
    unittest.main()
