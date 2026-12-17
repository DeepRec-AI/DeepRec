"""Build aligned item and category histories for DIEN negative sampling."""

from collections import OrderedDict


def main():
  """Write each user's distinct items and categories in first-review order."""
  item_to_cate_map = {}
  with open('item2catmap.txt', 'r', encoding='utf-8') as mapping:
    for line in mapping:
      item, category = line.strip().split('\t')[:2]
      item_to_cate_map[item] = category

  user_history_behavior = {}
  with open('reviews-info', 'r', encoding='utf-8') as reviews:
    for line in reviews:
      uid, item = line.strip().split('\t')[:2]
      user_history_behavior.setdefault(uid, []).append(item)

  with open('user_history_behavior.txt', 'w', encoding='utf-8') as output:
    for index, (uid, items) in enumerate(user_history_behavior.items()):
      # Build an ordered index for just the user being written.
      unique_items = OrderedDict.fromkeys(items)
      itemstr = '\x02'.join(unique_items)
      catestr = '\x02'.join(item_to_cate_map.get(i, 'Unknown')
                            for i in unique_items)
      if index:
        output.write('\n')
      output.write('\t'.join((uid, itemstr, catestr)))


if __name__ == '__main__':
  main()
