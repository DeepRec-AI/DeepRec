# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""End-to-end tests for DIEN history generation."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class HistoryBehaviorListTest(unittest.TestCase):
  """Checks the files consumed by DIEN negative sampling."""

  def test_interleaved_reviews_keep_first_seen_items_and_categories(self):
    """Deduplicate per user without losing category alignment."""
    script = Path(__file__).resolve().with_name('history_behavior_list.py')
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      (root / 'item2catmap.txt').write_text('a\tbooks\nb\tgames\n')
      (root / 'reviews-info').write_text(
          'u1\tb\nu2\ta\nu1\tc\nu1\tb\nu2\ta\nu1\ta\n')
      subprocess.check_call([sys.executable, str(script)], cwd=directory)
      histories = (root / 'user_history_behavior.txt').read_text().splitlines()

    self.assertCountEqual(histories, [
        'u1\tb\x02c\x02a\tgames\x02Unknown\x02books',
        'u2\ta\tbooks',
    ])


if __name__ == '__main__':
  unittest.main()
