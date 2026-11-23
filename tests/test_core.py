"""CPU checks for the reusable data, prompting, selection, and stopping logic."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from saf.common import ROOT
from saf.annotation.masks import point_groups, encode_candidate, deduplicate
from saf.bloom.prompt_bank import scenarios, prompt
from saf.training.policy import Plateau

class CoreTests(unittest.TestCase):
    def test_vocabularies(self):
        web = json.loads((ROOT/'configs/fruits/webfruits.json').read_text())
        ood = json.loads((ROOT/'configs/fruits/webood.json').read_text())
        self.assertEqual(len(web), 127)
        self.assertEqual(len(ood), 38)
        self.assertFalse(web.keys() & ood.keys())
        self.assertTrue(all(v['search_keywords'] and v['flickr_keywords'] for v in web.values()))

    def test_coordinate_axes_and_groups(self):
        result = point_groups({'instances': [{'points': [{'x': 500, 'y': 250}, {'x': 1000, 'y': 1000}]}]}, 200, 100)
        np.testing.assert_equal(result[0], [[100, 25], [199, 99]])
        self.assertEqual(len(point_groups({'points': [{'x': 100, 'y': 400}]} ,200,100)), 1)
        with self.assertRaises(ValueError):
            point_groups({'points': [{'x': 1001, 'y': 0}]}, 200, 100)
        with self.assertRaises(ValueError):
            point_groups({'invalid_response': []}, 200, 100)

    def test_symmetric_dedup_not_containment(self):
        whole = np.ones((10, 10), dtype=bool)
        small = np.zeros_like(whole); small[:2, :2] = True
        a = encode_candidate(whole, .9, 'a')
        b = encode_candidate(whole, .8, 'b')
        c = encode_candidate(small, .7, 'c')
        self.assertEqual([x['prompt'] for x in deduplicate([b, c, a])], ['a', 'c'])
        boundary = whole.copy(); boundary[0] = False
        d = encode_candidate(boundary, .6, 'd')
        self.assertEqual(len(deduplicate([a, d])), 2)  # Strict >90%, not >=90%.

    def test_bloom_bank(self):
        conditions = scenarios()[:20]
        self.assertEqual(len({x['id'] for x in conditions}), 20)
        self.assertEqual(len({x['group'] for x in conditions}), 6)
        profiles = json.loads((ROOT/'configs/bloom_profiles.json').read_text())
        for species in profiles.values():
            for condition in conditions:
                self.assertGreater(len(prompt(species, {}, condition)), 100)

    def test_joint_stopping_and_restore(self):
        p = Plateau(5)
        p.update(1., 10.)
        for i in range(1, 6):
            self.assertFalse(p.update(1., 10. - i)[1])
        q = Plateau(); q.load_state_dict(p.state_dict())
        for _ in range(4):
            self.assertFalse(q.update(1., 5.)[1])
        self.assertTrue(q.update(1., 5.)[1])

if __name__ == '__main__':
    unittest.main()
