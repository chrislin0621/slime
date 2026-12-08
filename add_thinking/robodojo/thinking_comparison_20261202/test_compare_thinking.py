import unittest
import compare_thinking as ct


class ComparisonTest(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(ct.category('<function=view_image>'), 'vision')
        self.assertEqual(ct.category('<function=write_stdin>'), 'poll')
        self.assertEqual(ct.category('python scripts/env.py exec submission/solution.py'), 'action')
        self.assertEqual(ct.category('<tool_call><function=exec_command>cat x'), 'planning')
        self.assertEqual(ct.category('Done'), 'completion')

    def test_lengths_and_prefix(self):
        spec = [{'conversation_index': 3, 'minimum_words': 55}]
        valid = {'thinking': [{'conversation_index': 3, 'evidence_indices': [1, 2],
                               'thinking': ' '.join(['evidence'] * 70)}]}
        self.assertEqual(len(ct.validate_entries(valid, spec)), 1)
        valid['thinking'][0]['evidence_indices'] = [4]
        with self.assertRaisesRegex(ValueError, 'future'):
            ct.validate_entries(valid, spec)

    def test_too_short_rejected(self):
        value = {'thinking': [{'conversation_index': 3, 'evidence_indices': [1], 'thinking': 'Too short.'}]}
        with self.assertRaisesRegex(ValueError, 'minimum'):
            ct.validate_entries(value, [{'conversation_index': 3, 'minimum_words': 55}])

    def test_blind_sample(self):
        data = ct.rt.load_json(ct.ROOT.parent / 'robodojo_train_1.txt')
        specs = ct.specs(data)
        cases = ct.choose_cases(specs)
        self.assertEqual(len(specs), 105)
        self.assertEqual(len(cases), 24)
        self.assertEqual(cases, sorted(set(cases)))
        self.assertIn(211, cases)

    def test_redaction(self):
        self.assertEqual(ct.safe({'x': ['test-secret']}, 'test-secret'), {'x': ['[redacted]']})

    def test_judge_can_cite_later_message_to_demonstrate_hindsight(self):
        value = {'ratings': [{'candidate_id': 'A', 'conversation_index': 3,
                              'scores': dict.fromkeys(ct.DIMENSIONS, 3),
                              'issues': [{'severity': 'major', 'category': 'hindsight',
                                          'explanation': 'The rationale imports the later result.',
                                          'source_indices': [2, 4]}]}],
                 'summaries': [{'candidate_id': 'A', 'strengths': 'Concrete.',
                                'weaknesses': 'Future leakage at case 3.'}]}
        ct.validate_judgment(value, [3], ['A'], source_message_count=5)
        value['ratings'][0]['issues'][0]['source_indices'] = [5]
        with self.assertRaisesRegex(ValueError, 'invalid source'):
            ct.validate_judgment(value, [3], ['A'], source_message_count=5)

    def test_only_thinking_changes(self):
        source = {'id': 'demo', 'images': ['unchanged.png'], 'conversations': [
            {'from': 'human', 'value': 'Task'},
            {'from': 'gpt', 'value': '<think>\n\n</think>\n<tool_call>original action</tool_call>'},
            {'from': 'observation', 'value': 'Original feedback'}]}
        entry = {'conversation_index': 1, 'evidence_indices': [0],
                 'thinking': 'A supported synthetic explanation.'}
        output = ct.rt.insert_annotations(source, [entry])
        self.assertEqual(output['images'], source['images'])
        self.assertEqual(output['conversations'][0], source['conversations'][0])
        self.assertEqual(output['conversations'][2], source['conversations'][2])
        self.assertTrue(output['conversations'][1]['value'].endswith(
            '\n<tool_call>original action</tool_call>'))
        self.assertEqual(source['conversations'][1]['value'],
                         '<think>\n\n</think>\n<tool_call>original action</tool_call>')


if __name__ == '__main__':
    unittest.main()
