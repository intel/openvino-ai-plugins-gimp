"""get_sr runs the weights that belong to the chosen model (sr_1032 used to run the 1033 weights)."""
import os
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

try:
    from gimpopenvino.plugins.openvino_utils.tools import superresolution_ov
except Exception as error:  # cv2/torch/openvino not installed
    superresolution_ov = None
    IMPORT_ERROR = error


@unittest.skipIf(superresolution_ov is None, "superresolution_ov needs cv2, torch and openvino")
class Sr1032Tests(unittest.TestCase):
    def run_model(self, name, factor, scale):
        image = np.zeros((10, 10, 3), np.uint8)
        calls = []

        def fake_run(img, path, device, model_name):
            calls.append(os.path.basename(path))
            return np.zeros((10 * factor, 10 * factor, 3), np.uint8)

        with mock.patch.object(superresolution_ov, "run", fake_run):
            out = superresolution_ov.get_sr(image, scale, model_name=name, weight_path="w", device="CPU")
        return calls, out

    def test_sr_1032_uses_its_own_weights_and_4x_factor(self):
        calls, out = self.run_model("sr_1032", 4, 2)
        self.assertEqual(calls, ["single-image-super-resolution-1032.xml"])
        self.assertEqual(out.shape[:2], (20, 20))

    def test_sr_1033_still_uses_the_1033_weights(self):
        calls, out = self.run_model("sr_1033", 3, 2)
        self.assertEqual(calls, ["single-image-super-resolution-1033.xml"])
        self.assertEqual(out.shape[:2], (20, 20))


if __name__ == "__main__":
    unittest.main()
