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
"""Regression tests for the DIN and DIEN review preprocessing scripts."""

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest


class ProcessDataTest(unittest.TestCase):
  """Check the category field on both sides of a sampled pair."""

  def test_missing_item_metadata(self):
    """With two items each is the only possible negative for the other."""
    reviews = [
        {
            'reviewerID': 'user',
            'asin': item,
            'overall': 5,
            'unixReviewTime': time,
        }
        for time, item in enumerate(('known', 'missing'), start=1)
    ]
    metadata = {'asin': 'known', 'categories': [['Books', 'History']]}
    for model in ('din', 'dien'):
      script = (pathlib.Path(__file__).resolve().parent / model / 'data' /
                'script' / 'process_data.py')
      with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / 'meta').write_text(json.dumps(metadata), encoding='utf-8')
        (root / 'reviews').write_text(
            '\n'.join(map(json.dumps, reviews)), encoding='utf-8')
        subprocess.run([sys.executable, str(script), 'meta', 'reviews'],
                       cwd=tmp, check=True, timeout=10)
        rows = (root / 'jointed-new').read_text(encoding='utf-8').splitlines()
        fields = [line.split('\t') for line in rows]
        self.assertEqual([(row[0], row[2], row[5]) for row in fields], [
            ('0', 'missing', 'default_cat'),
            ('1', 'known', 'History'),
            ('0', 'known', 'History'),
            ('1', 'missing', 'default_cat'),
        ])


if __name__ == '__main__':
  unittest.main()
