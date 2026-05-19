"""IOI (Indirect Object Identification) synthetic dataset.

Generates sentences of the form:
  "When [A] and [B] went to the store, [B] gave a drink to [A]"

The model must predict [A] (the indirect object) at the final position.
The known circuit from Wang et al. (2022) involves:
  - Duplicate token heads: detect that [B] appears twice
  - S-inhibition heads: suppress the repeated name [B]
  - Name mover heads: copy the non-repeated name [A] to output

This provides ground truth for validating the dynamic graph's
committed topology.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


NAMES = [
    "Alice", "Bob", "Charlie", "Diana", "Eve", "Frank",
    "Grace", "Henry", "Iris", "Jack", "Kate", "Leo",
    "Mary", "Nick", "Olivia", "Paul", "Quinn", "Rose",
    "Sam", "Tom", "Uma", "Victor", "Wendy", "Zara",
]

TEMPLATES = [
    "When {A} and {B} went to the store , {B} gave a drink to",
    "When {A} and {B} went to the park , {B} gave a ball to",
    "When {A} and {B} went to the office , {B} gave a letter to",
    "When {A} and {B} arrived at the party , {B} handed a gift to",
    "When {A} and {B} walked to the cafe , {B} offered a coffee to",
    "After {A} and {B} entered the room , {B} passed a note to",
    "After {A} and {B} sat at the table , {B} slid a card to",
    "While {A} and {B} were at the market , {B} tossed a coin to",
    "While {A} and {B} stood in the hall , {B} threw a key to",
    "Before {A} and {B} left the house , {B} gave a book to",
]


@dataclass
class IOIVocab:
    """Small vocabulary for IOI task."""
    tokens: list[str]
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]
    pad_id: int
    name_ids: list[int]

    @staticmethod
    def build() -> "IOIVocab":
        # Collect all unique words from templates + names
        words = set(NAMES)
        for t in TEMPLATES:
            for w in t.replace("{A}", "X").replace("{B}", "X").split():
                words.add(w)

        tokens = ["<pad>"] + sorted(words)
        token_to_id = {t: i for i, t in enumerate(tokens)}
        id_to_token = {i: t for i, t in enumerate(tokens)}
        name_ids = [token_to_id[n] for n in NAMES]

        return IOIVocab(
            tokens=tokens,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
            pad_id=0,
            name_ids=name_ids,
        )

    def encode(self, words: list[str]) -> list[int]:
        return [self.token_to_id[w] for w in words]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.id_to_token[i] for i in ids]

    @property
    def size(self) -> int:
        return len(self.tokens)


class IOIDataset(Dataset):
    """Generates IOI sentences with known answer.

    Each sample: (input_ids, target_id, metadata)
      input_ids: token IDs for the sentence (up to "to")
      target_id: token ID for the correct answer (name A)
      metadata: dict with name_A, name_B, template_idx,
                position of A's first appearance, B's appearances
    """

    def __init__(self, n_samples: int = 10000, seed: int = 42):
        self.vocab = IOIVocab.build()
        self.samples = []
        rng = random.Random(seed)

        for _ in range(n_samples):
            # Pick two distinct names
            name_a, name_b = rng.sample(NAMES, 2)
            template = rng.choice(TEMPLATES)

            sentence = template.format(A=name_a, B=name_b)
            words = sentence.split()
            input_ids = self.vocab.encode(words)
            target_id = self.vocab.token_to_id[name_a]

            # Find positions of names
            a_positions = [i for i, w in enumerate(words) if w == name_a]
            b_positions = [i for i, w in enumerate(words) if w == name_b]

            self.samples.append({
                "input_ids": input_ids,
                "target_id": target_id,
                "name_a": name_a,
                "name_b": name_b,
                "a_positions": a_positions,
                "b_positions": b_positions,
            })

        # Find max length for padding
        self.max_len = max(len(s["input_ids"]) for s in self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        ids = s["input_ids"]
        # Pad to max length
        padded = ids + [self.vocab.pad_id] * (self.max_len - len(ids))
        return (
            torch.tensor(padded, dtype=torch.long),
            torch.tensor(s["target_id"], dtype=torch.long),
            len(ids),  # actual length (for masking)
        )

    @property
    def vocab_size(self) -> int:
        return self.vocab.size

    @property
    def n_names(self) -> int:
        return len(NAMES)
