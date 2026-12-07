import unittest

import numpy as np

from src.accuracy_sections import aggregate
from src.accuracy_train import family_order, targets


class AccuracyTests(unittest.TestCase):
    def test_exact_section_max_and_top_two(self):
        score = np.asarray([.9,.1,.5,.49,.48,.7],dtype="float32")
        owners = np.asarray([0,0,1,1,1,2])
        np.testing.assert_allclose(aggregate(score,owners,3,"max"),[.9,.5,.7])
        np.testing.assert_allclose(aggregate(score,owners,3,"top-two"),[.5,.495,.7])

    def test_cleaned_supervision_preserves_positives_and_contradictions(self):
        t = {"positive_ids":["good"],"requirements":["a","b"],"judgments":{
            "unknown":{"supported":1,"contradicted":0,"cells":{"b":{"label":"unknown"}}},
            "incompatible":{"supported":1,"contradicted":1,"cells":{"b":{"label":"contradicted"}}},
        }}
        self.assertEqual(targets(t,"good",True),(1.,1.))
        self.assertEqual(targets(t,"unknown",True),(.3,.25))
        self.assertEqual(targets(t,"unknown",False),(.3,1.))
        self.assertEqual(targets(t,"incompatible",True),(0.,1.))

    def test_family_first_order_is_deterministic_and_nested(self):
        rows = [{"id":str(i),"family":str(i%4)} for i in range(24)]
        ordered = family_order(rows,42)
        self.assertEqual(ordered,family_order(list(reversed(rows)),42))
        self.assertEqual(len({r["family"] for r in ordered[:4]}),4)


if __name__=="__main__":
    unittest.main()
