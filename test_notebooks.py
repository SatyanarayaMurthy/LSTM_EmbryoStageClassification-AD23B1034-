"""Fast structural and utility tests; full notebook training requires external data."""
import ast,json,tempfile,unittest
from pathlib import Path
import numpy as np
from research_utils import assert_disjoint, class_weights_for, natural_key, paired_files, mask_scores
class NotebookTests(unittest.TestCase):
    def test_code_cells_compile(self):
        for f in Path(__file__).parent.glob("*.ipynb"):
            with self.subTest(notebook=f.name):
                d=json.loads(f.read_text(encoding="utf-8"))
                for i,c in enumerate(d["cells"]):
                    if c["cell_type"]=="code":
                        compile("".join(c["source"]),f"{f.name} cell {i}","exec")
                        self.assertEqual(c["outputs"],[])
    def test_group_disjoint(self):
        assert_disjoint([1,2],[3],[4])
        with self.assertRaises(ValueError): assert_disjoint([1],[1])
    def test_weights_and_frame_order(self):
        self.assertTrue(np.isfinite(class_weights_for([0,0,2],3)).all())
        self.assertEqual(sorted(["frame10.png","frame2.png"],key=natural_key),["frame2.png","frame10.png"])
    def test_mask_metrics_pairing(self):
        self.assertEqual(mask_scores([0,1],[0,1]),(1.,1.))
        self.assertEqual(mask_scores([0,0],[0,0]),(1.,1.))
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"images",Path(tmp)/"masks";a.mkdir();b.mkdir()
            (a/"x.png").touch();(b/"x_mask.png").touch()
            self.assertEqual(paired_files(a,b),[("x.png","x_mask.png")])
if __name__=="__main__":unittest.main()
