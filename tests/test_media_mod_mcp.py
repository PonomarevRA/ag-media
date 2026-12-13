"""Verify the shipped MCP process exposes the real mod settings and test operations."""
import json
import os
from pathlib import Path
import sys
import wave
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


class MediaModMcpTests(IsolatedAsyncioTestCase):
    async def test_fresh_mcp_client_can_create_enable_configure_and_execute_template(self):
        """Run actual typed tools across stdio with isolated external configuration."""
        with TemporaryDirectory() as folder:
            work = Path(folder)
            params = StdioServerParameters(command=sys.executable,
                args=[str(ROOT / 'voice_mcp.py'), '--graph-root', str(work / 'graphs'), '--studio-data', str(work / 'studio')],
                cwd=ROOT, env={**os.environ, 'VOICE_MEDIA_MODS_DIR': str(work / 'mods')})
            async with stdio_client(params) as streams, ClientSession(*streams) as session:
                await session.initialize()
                names = {tool.name for tool in (await session.list_tools()).tools}
                self.assertTrue({'media_mods_pipeline', 'media_mods_contracts', 'media_mods_list', 'media_mods_rescan', 'media_mods_enable', 'media_mods_select',
                                 'media_mods_configure', 'media_mods_template', 'media_mods_test'} <= names)
                async def call(name, arguments=None):
                    result = await session.call_tool(name, arguments or {})
                    self.assertFalse(result.isError, result.content)
                    return json.loads(next(item.text for item in result.content if hasattr(item, 'text')))
                pipeline = await call('media_mods_pipeline')
                self.assertEqual(len(pipeline['nodes']), 8)
                changed = await call('media_mods_pipeline', {'dependencies': {}, 'expectedRevision': 0})
                self.assertEqual(changed['revision'], 1)
                contracts = await call('media_mods_contracts')
                self.assertTrue(any(item['id'] == 'studio.asr' for item in contracts['contracts']))
                self.assertIn('media_synthesize', names)
                self.assertTrue({'media_models_compare', 'media_models_install', 'media_models_packages'} <= names)
                onnx = work / 'object.onnx'
                onnx.write_bytes(b'\x08fixture')
                imported = await call('media_models_install', {'id': 'test.object', 'capability': 'vision.objects',
                                                               'path': str(onnx)})
                self.assertFalse(imported['enabled'])
                listed = await call('media_models_list', {'task': 'objects', 'language': 'en', 'memoryMiB': 512})
                record = next(item for item in listed['providers'] if item['id'] == 'test.object')
                self.assertEqual((record['sizeBytes'], record['installed']), (onnx.stat().st_size, True))
                template = await call('media_mods_template', {'id': 'local.asr', 'template': 'whisper-local'})
                adapter = next(row for row in template['mods'] if row['id'] == 'local.asr')
                await call('media_mods_enable', {'id': 'local.asr', 'fingerprint': adapter['fingerprint']})
                current = await call('media_models_list', {'capability': 'speech.asr'})
                await call('media_mods_select', {'capability': 'speech.asr', 'id': 'local.asr',
                                                'modelId': 'ggml-small-q5_1.bin', 'expectedRevision': current['revision']})
                choices = await call('media_models_list', {'capability': 'speech.asr'})
                chosen, = [item for item in choices['providers'] if item['selected']]
                self.assertEqual(chosen['modelId'], 'ggml-small-q5_1.bin')
                await call('media_mods_select', {'capability': 'speech.asr'})
                converted = await call('media_mods_template', {'id': 'mcp.adapter', 'template': 'asr-seconds'})
                adapter = next(row for row in converted['mods'] if row['id'] == 'mcp.adapter')
                self.assertFalse(adapter['enabled'])
                self.assertEqual(adapter['manifest']['capabilities'][0]['contract'], {'id': 'studio.asr', 'version': 1})
                audio = work / 'example.wav'
                with wave.open(str(audio), 'wb') as stream:
                    stream.setparams((1, 2, 16000, 0, 'NONE', ''))
                    stream.writeframes(bytes(32000))
                another = await call('media_mods_template', {'id': 'test.second', 'template': 'asr-seconds'})
                second = next(row for row in another['mods'] if row['id'] == 'test.second')
                for provider in (adapter, second):
                    await call('media_mods_enable', {'id': provider['id'], 'fingerprint': provider['fingerprint']})
                comparison = await call('media_models_compare', {
                    'capability': 'speech.asr', 'source': str(audio), 'reference': 'Example vendor transcript',
                    'candidates': [{'id': adapter['id']}, {'id': second['id']}]})
                self.assertEqual([row['loss'] for row in comparison['results']], [0, 0])
                self.assertFalse((await call('media_models_list'))['selections'])
                catalog = await call('media_mods_template', {'id': 'mcp.fixture'})
                row = next(row for row in catalog['mods'] if row['id'] == 'mcp.fixture')
                await call('media_mods_enable', {'id': row['id'], 'fingerprint': row['fingerprint']})
                await call('media_mods_configure', {'id': row['id'], 'settings': {'minimumLength': 4}})
                value = await call('media_mods_test', {'id': row['id'], 'capability': 'analysis.word-count',
                                                      'payload': {'transcript': 'one seven thirty'}})
                self.assertEqual(value['result']['wordCount'], 2)
                item = next(item for item in value['modProvenance'] if item['modId'] == 'mcp.fixture')
                self.assertEqual(item['settings'], {'minimumLength': 4})
