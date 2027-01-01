"""Offline protocol tests: SDK imports and model responses are stubbed, never sent."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def load_script(name):
    path = Path(__file__).with_name(name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        'openai': SimpleNamespace(OpenAI=Mock()),
        'dotenv': SimpleNamespace(load_dotenv=lambda: None),
    }):
        spec.loader.exec_module(module)
    return module


v1 = load_script('agent_workflow_demo')
v2 = load_script('agent_workflow_v2')
from chapter8.app.receipt_ocr import parse_receipt


class Message:
    def __init__(self, content=None, calls=()):
        self.content = content
        self.tool_calls = [SimpleNamespace(
            id=call_id, type='function',
            function=SimpleNamespace(name=name, arguments=args),
        ) for call_id, name, args in calls]

    def model_dump(self, exclude_none=True):
        result = {'role': 'assistant'}
        if self.content is not None:
            result['content'] = self.content
        if self.tool_calls:
            result['tool_calls'] = [
                {'id': tc.id, 'type': tc.type, 'function': {
                    'name': tc.function.name, 'arguments': tc.function.arguments,
                }} for tc in self.tool_calls
            ]
        return result


class FakeCompletions:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        pending = []
        for message in kwargs['messages']:
            if message['role'] == 'assistant':
                pending.extend(tc['id'] for tc in message.get('tool_calls', []))
            elif message['role'] == 'tool':
                assert message['tool_call_id'] in pending, 'orphan tool result'
                pending.remove(message['tool_call_id'])
        assert not pending, 'missing tool result'
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(choices=[SimpleNamespace(message=response)])


def agent_with(*responses, cls=v2.MultimodalAgentV2):
    agent = cls.__new__(cls)
    completions = FakeCompletions(*responses)
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    agent.model_id = 'offline-test'
    return agent, completions


class AgentTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'AGENT_RECEIPT_OCR': '0'})
        env.start()
        self.addCleanup(env.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.image = Path(self.temp.name) / 'sample.png'
        self.image.write_bytes(b'offline fixture; not decoded by a model')

    def test_multiple_tools_keep_image_and_assistant_calls(self):
        calls = [('lookup', 'knowledge_lookup', '{"error_keywords":"E42"}'),
                 ('extract', 'structured_extract', '{"fields":["amount"]}')]
        agent, api = agent_with(Message(None, calls), Message('Tools are not implemented.'))
        result = agent.run(str(self.image), 'Explain')
        self.assertEqual(result['final_answer'], 'Tools are not implemented.')
        messages = api.requests[1]['messages']
        self.assertEqual(messages[:2], api.requests[0]['messages'])
        self.assertEqual(messages[2], Message(None, calls).model_dump())
        self.assertEqual([m['tool_call_id'] for m in messages[3:]], ['lookup', 'extract'])
        self.assertNotIn('messages', result)
        self.assertEqual(json.loads(result['tool_outputs'][0]['output'])['status'], 'not_found')
        self.assertEqual(json.loads(result['tool_outputs'][1]['output'])['status'], 'not_implemented')

    def test_no_tools_returns_original_answer_without_second_call(self):
        agent, api = agent_with(Message('Direct answer'))
        self.assertEqual(agent.run(str(self.image), 'Explain')['final_answer'], 'Direct answer')
        self.assertEqual(len(api.requests), 1)

    def test_empty_question_makes_no_request(self):
        agent, api = agent_with()
        self.assertEqual(agent.run(str(self.image), '  ')['status'], 'error')
        self.assertEqual(api.requests, [])

    def test_bad_arguments_return_errors_and_allow_other_tools(self):
        bad = ['{', '[]', 'null', '{}', '{"fields":"amount"}',
               '{"fields":[1]}', '{"fields":[]}', '{"fields":[" "]}']
        for args in bad:
            with self.subTest(args=args):
                calls = [('bad', 'structured_extract', args),
                         ('good', 'knowledge_lookup', '{"error_keywords":"E42"}')]
                agent, api = agent_with(Message(None, calls), Message('Could not extract.'))
                result = agent.run(str(self.image), 'Explain')
                self.assertEqual(json.loads(result['tool_outputs'][0]['output'])['status'], 'error')
                self.assertEqual(json.loads(result['tool_outputs'][1]['output'])['status'], 'not_found')
                self.assertEqual(api.requests[1]['messages'][2]['tool_calls'][0]['function']['arguments'], args)

    def test_invalid_lookup_arguments(self):
        agent, _ = agent_with()
        for args in ('{}', '{"error_keywords":2}', '{"error_keywords":" "}'):
            out = agent.execute_tools([{'id': 'x', 'name': 'knowledge_lookup', 'arguments': args}])
            self.assertEqual(json.loads(out[0]['output'])['status'], 'error')

    def test_unknown_tool_is_not_dispatched(self):
        agent, _ = agent_with(Message(None, [('x', '__getattribute__', '{}')]), Message('Unknown tool.'))
        out = agent.run(str(self.image), 'Explain')['tool_outputs'][0]
        self.assertIn('Unknown tool', json.loads(out['output'])['error'])

    def test_tool_exception_becomes_paired_error(self):
        agent, _ = agent_with(Message(None, [('x', 'knowledge_lookup', '{"error_keywords":"E42"}')]), Message('Failed.'))
        agent.knowledge_lookup = Mock(side_effect=RuntimeError('offline failure'))
        out = agent.run(str(self.image), 'Explain')['tool_outputs'][0]
        self.assertEqual(json.loads(out['output'])['error'], 'offline failure')

    def test_placeholders_never_fabricate_values(self):
        agent, _ = agent_with()
        out = json.loads(agent.structured_extract(['amount', 'date', 'merchant']))
        self.assertEqual(out['values'], {'amount': None, 'date': None, 'merchant': None})
        self.assertEqual(out['status'], 'not_implemented')
        self.assertEqual(json.loads(agent.knowledge_lookup('E42'))['status'], 'not_found')
        known = json.loads(agent.knowledge_lookup('E_DB_CONNECT'))
        self.assertEqual(known['status'], 'ok')
        self.assertTrue(known['matches'])

    def test_receipt_uses_labels_and_pixel_evidence(self):
        def block(text, y, x=0, score=1.0):
            return {'text': text, 'bbox': [x, y, x + 60, y + 12], 'score': score}

        fields = ['总金额', 'date', 'merchant_name']
        rows = [block('TOTAL CNY 88.00', 62, score=0.72), block('SUBTOTAL CNY 23.45', 42),
                block('DEMO STORE', 0), block('2025-02-29', 20)]
        partial = parse_receipt(fields, rows)
        self.assertEqual(partial['status'], 'partial')
        self.assertEqual(partial['values'], {'总金额': None, 'date': None, 'merchant_name': 'DEMO STORE'})
        self.assertIsNone(partial['evidence']['总金额'])
        rows.extend([block('2024-02-29', 32), block('58.60', 80, 135),
                     block('CNY', 79, 70), block('TOTAL', 80)])
        result = parse_receipt(fields, rows)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['values']['总金额'], '58.60')
        self.assertEqual(result['evidence']['总金额']['boxes'][2], [135, 80, 195, 92])
        rows.append(block('TOTAL CNY 87.90', 100))
        self.assertEqual(parse_receipt(['amount'], rows)['status'], 'not_found')

    @patch.dict(os.environ, {'AGENT_RECEIPT_OCR': '1'})
    def test_extract_uses_only_current_image(self):
        args = json.dumps({'fields': ['amount'], 'image_path': 'other.png', 'amount': '999.99'})
        agent, _ = agent_with(Message(None, [('x', 'structured_extract', args)]), Message('58.60'))
        with patch.object(v2, 'read_receipt', return_value={'source': 'RapidOCR', 'values': {'amount': '58.60'}}) as read:
            result = agent.run(str(self.image), 'amount')
        read.assert_called_once_with(str(self.image), ['amount'])
        self.assertEqual(json.loads(result['tool_outputs'][0]['output'])['values']['amount'], '58.60')
        self.assertEqual(result['final_answer'], '总金额：58.60')

    @patch.dict(os.environ, {'AGENT_RECEIPT_OCR': '1'})
    def test_hidden_total_cannot_be_reintroduced_in_summary(self):
        args = json.dumps({'fields': ['amount', 'total 123.00']})
        agent, api = agent_with(Message(None, [('x', 'structured_extract', args)]), Message('58.60'))
        result = parse_receipt(['amount', 'total 123.00'], [])
        with patch.object(v2, 'read_receipt', return_value=result):
            response = agent.run(str(self.image), 'amount')
        self.assertEqual(len(api.requests), 1)
        self.assertIn('总金额：未识别', response['final_answer'])
        self.assertNotIn('58.60', response['final_answer'])
        self.assertNotIn('123.00', response['final_answer'])
        self.assertEqual(agent.summarize('amount', {}, response['tool_outputs']), response['final_answer'])

    def test_length_limited_tool_message_is_never_executed(self):
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=Message(None, [('t', 'knowledge_lookup', '{"error_keywords":"E42"}')]),
            finish_reason='length')])
        agent, _ = agent_with()
        with patch.object(agent.client.chat.completions, 'create', return_value=response), \
                patch.object(agent, 'knowledge_lookup') as lookup, self.assertRaisesRegex(ValueError, '长度'):
            agent.run(str(self.image), 'Explain')
        lookup.assert_not_called()

    def test_missing_image_makes_no_request(self):
        agent, api = agent_with()
        with self.assertRaises(FileNotFoundError):
            agent.run(str(self.image) + '.missing', 'Explain')
        self.assertEqual(api.requests, [])

    def test_empty_model_answer_fails_explicitly(self):
        for content in (None, '', ' '):
            with self.subTest(content=content):
                agent, _ = agent_with(Message(content))
                with self.assertRaisesRegex(ValueError, 'no answer'):
                    agent.run(str(self.image), 'Explain')

    def test_empty_final_answer_fails_explicitly(self):
        agent, _ = agent_with(Message(None, [('x', 'knowledge_lookup', '{"error_keywords":"E42"}')]), Message(None))
        with self.assertRaisesRegex(ValueError, 'no final answer'):
            agent.run(str(self.image), 'Explain')

    def test_main_reports_path_error_as_json(self):
        for module in (v1, v2):
            with self.subTest(module=module.__name__):
                stream = io.StringIO()
                with patch.object(module, 'resolve_image_path', side_effect=FileNotFoundError('missing image')), contextlib.redirect_stdout(stream):
                    self.assertEqual(module.main(), 1)
                self.assertEqual(json.loads(stream.getvalue())['status'], 'error')

    def test_main_reports_api_error_as_json(self):
        for module, cls in ((v1, v1.MultimodalAgent), (v2, v2.MultimodalAgentV2)):
            agent, _ = agent_with(RuntimeError('offline API failure'), cls=cls)
            stream = io.StringIO()
            with patch.object(module, 'resolve_image_path', return_value=self.image), patch.object(module, cls.__name__, return_value=agent), contextlib.redirect_stdout(stream):
                self.assertEqual(module.main(), 1)
            self.assertEqual(json.loads(stream.getvalue())['error'], 'offline API failure')

    def test_main_success_and_empty_question_exit_codes(self):
        for module, cls in ((v1, v1.MultimodalAgent), (v2, v2.MultimodalAgentV2)):
            for question, expected in (('Explain', 0), (' ', 1)):
                agent, _ = agent_with(Message('Answer'), cls=cls)
                with patch.dict('os.environ', {'QUESTION': question}), patch.object(module, 'resolve_image_path', return_value=self.image), patch.object(module, cls.__name__, return_value=agent), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(module.main(), expected)

    def test_v1_can_route_a_receipt_with_only_english_amount_labels(self):
        agent, _ = agent_with(cls=v1.MultimodalAgent)
        for label in ('SUBTOTAL，55.28，TAX 6%，3.32', 'Total CNY 87.90', '小票'):
            self.assertEqual(agent.decide_tools(label), ['structured_extract'])
        self.assertEqual(agent.decide_tools('DEMO STORE 招牌'), [])

    def test_v1_rejects_missing_perception(self):
        agent, _ = agent_with(Message(None), cls=v1.MultimodalAgent)
        with self.assertRaisesRegex(ValueError, 'no perception summary'):
            agent.run(str(self.image), 'Explain')

    def test_crop_requires_ordered_unit_coordinates(self):
        agent, _ = agent_with()
        for box in ([100, 100, 500, 500], [0.7, 0, 0.1, 1], [0, -0.1, 0.5, 0.5]):
            with self.subTest(box=box), self.assertRaisesRegex(ValueError, 'coordinates'):
                agent.crop_image(str(self.image), box)

    def test_crop_image_and_bounded_multiturn_loop(self):
        # Generate a tiny real PNG via sample_images so PIL can crop it offline.
        docs_dir = Path(__file__).resolve().parents[2]
        if str(docs_dir) not in sys.path:
            sys.path.insert(0, str(docs_dir))
        from sample_images import Canvas

        real_png = Path(self.temp.name) / 'real.png'
        real_png.write_bytes(Canvas(40, 20, (255, 255, 255)).png())

        turn1 = Message(None, [('c1', 'crop_image', '{"bbox":[0.0,0.0,0.5,0.5]}')])
        turn2 = Message(None, [('k1', 'knowledge_lookup', '{"error_keywords":"E_DB_CONNECT"}')])
        turn3 = Message('Zoomed in and matched E_DB_CONNECT.')
        agent, api = agent_with(turn1, turn2, turn3)
        result = agent.run(str(real_png), 'Inspect top-left', max_turns=2)

        self.assertEqual(result['final_answer'], 'Zoomed in and matched E_DB_CONNECT.')
        self.assertEqual(len(api.requests), 3)
        self.assertEqual(json.loads(result['tool_outputs'][0]['output'])['status'], 'ok')
        self.assertEqual(json.loads(result['tool_outputs'][0]['output'])['crop_size'], [20, 10])
        self.assertEqual(json.loads(result['tool_outputs'][1]['output'])['status'], 'ok')
        # Final turn omits tools to guarantee termination.
        self.assertNotIn('tools', api.requests[2])
        # Second request carries the cropped image data URL for active perception.
        user_followup = [m for m in api.requests[1]['messages'] if m['role'] == 'user'][-1]
        self.assertTrue(any(p.get('type') == 'image_url' for p in user_followup['content']))


if __name__ == '__main__':
    unittest.main()
