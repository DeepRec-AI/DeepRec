# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================
"""Regression tests for the standalone DIEN feature examples."""

import importlib
import unittest


class DienAucTest(unittest.TestCase):
  """Check the same evaluation contract in every standalone example."""

  def test_rankings_and_ties(self):
    """Equal scores share a threshold regardless of input order."""
    cases = (
        ([(0.9, 1), (0.1, 0)], 1.0),
        ([(0.9, 0), (0.1, 1)], 0.0),
        ([(0.5, 1), (0.5, 0)], 0.5),
        ([(0.9, 1), (0.5, 0), (0.5, 1), (0.1, 0)], 0.875),
    )
    features = (
        'adamasync_optimizer',
        'dynamic_dimension_embedding_variable',
        'embedding_variable',
        'multihash_variable',
    )
    for feature in features:
      utils = importlib.import_module(
          f'modelzoo.features.{feature}.dien.script.utils')
      for records, expected in cases:
        with self.subTest(feature=feature, records=records):
          self.assertAlmostEqual(utils.calc_auc(records), expected)
          self.assertAlmostEqual(utils.calc_auc(records[::-1]), expected)


if __name__ == '__main__':
  unittest.main()
