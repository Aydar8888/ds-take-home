import random


def permute(rows, epoch):
    rng = random.Random(723 + epoch)
    for original in rows:
        indices = list(range(len(original['options'])))
        rng.shuffle(indices)
        row = dict(original)
        for field in ['options', 'pos']:
            row[field] = [original[field][i] for i in indices]
        row['focus'] = indices.index(original['focus'])
        row['label'] = ['NONE', *row['options']].index(row['gold'])
        yield row
