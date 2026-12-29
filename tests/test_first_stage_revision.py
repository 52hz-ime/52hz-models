import json
import unittest

from experiments.first_stage_revision import proposal_request


class FirstStageRevisionTests(unittest.TestCase):
    def test_proposal_sees_only_input_and_background_and_does_not_copy_source_fields(self):
        row = {'keys': 'mingtina', 'context': '', 'memory': [], 'expected': '明天'}
        request = proposal_request(row)
        self.assertEqual(json.loads(request['messages'][-1]['content']),
                         {'keys': 'mingtina', 'context': '', 'memory': []})
        fields = request['response_format']['json_schema']['schema']['properties']['segments']['items']['properties']
        self.assertEqual(set(fields), {'kind', 'value'})


if __name__ == '__main__':
    unittest.main()
