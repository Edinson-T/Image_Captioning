"""Karpathy split and a vocabulary fitted only on training captions."""
from collections import Counter
import json
from pathlib import Path

from PIL import Image
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


SPECIAL = ['<pad>', '<bos>', '<eos>', '<unk>']


def load_split(path):
    with open(path, encoding='utf-8') as stream:
        records = json.load(stream)['images']
    splits = {name: [] for name in ('train', 'val', 'test')}
    seen = set()
    for record in records:
        name = record['filename']
        split = record['split']
        if split not in splits or name in seen:
            raise ValueError(f'Unexpected split or repeated image: {split}, {name}')
        captions = [[token.lower() for token in row['tokens']]
                    for row in record['sentences']]
        if not captions or any(not caption for caption in captions):
            raise ValueError(f'Missing caption for {name}')
        splits[split].append((name, captions))
        seen.add(name)
    if not all(splits.values()):
        raise ValueError('Expected nonempty train, val and test splits')
    return splits


def vocabulary(records, minimum=3):
    counts = Counter(word for _, captions in records for caption in captions for word in caption)
    return SPECIAL + sorted(word for word, count in counts.items()
                            if count >= minimum and word not in SPECIAL)


class Images(Dataset):
    def __init__(self, root, records, transform, vocab, length, captions=None, augment=False):
        self.root = Path(root)
        self.records = records
        self.transform = transform
        self.vocab = {word: i for i, word in enumerate(vocab)}
        self.length = length
        self.captions = captions
        self.augment = augment
        # Captions with a direction word cannot safely describe a reflected image.
        self.can_flip = [not any({'left', 'right'}.intersection(words) for words in refs)
                         for _, refs in records] if augment else []

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        name, references = self.records[index]
        with Image.open(self.root / name) as image:
            image = image.convert('RGB')
            if self.augment and self.can_flip[index] and torch.rand(()).item() < .5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image = self.transform(image)
        tokens = [torch.tensor([1, *(self.vocab.get(word, 3)
                                    for word in words[:self.length - 2]), 2])
                  for words in references[:self.captions]]
        return image, tokens, name, [' '.join(words) for words in references]


def collate(batch):
    images, tokens, names, references = zip(*batch)
    owners = torch.repeat_interleave(torch.arange(len(batch)),
                                     torch.tensor([len(group) for group in tokens]))
    captions = pad_sequence([tokens for group in tokens for tokens in group], batch_first=True)
    return torch.stack(images), captions, owners, names, references
