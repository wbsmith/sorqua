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

TEMPLATES_2NAME = [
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

TEMPLATES_4NAME = [
    "When {A} and {B} met {C} and {D} at the store , {B} gave a drink to",
    "When {A} and {B} met {C} and {D} at the park , {B} gave a ball to",
    "After {A} and {B} saw {C} and {D} in the office , {B} gave a letter to",
    "After {A} and {B} joined {C} and {D} at the party , {B} handed a gift to",
    "While {A} and {B} waited with {C} and {D} at the cafe , {B} offered a coffee to",
    "Before {A} and {B} left {C} and {D} at the room , {B} passed a note to",
    "When {C} saw {A} and {B} with {D} at the table , {B} slid a card to",
    "After {D} and {C} met {A} and {B} at the market , {B} tossed a coin to",
    "While {C} and {A} stood with {B} and {D} in the hall , {B} threw a key to",
    "Before {D} met {A} and {B} and {C} at the house , {B} gave a book to",
]

# Default templates (for backward compat)
TEMPLATES = TEMPLATES_2NAME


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
        # Collect all unique words from all templates + names
        words = set(NAMES)
        for templates in [TEMPLATES_2NAME, TEMPLATES_4NAME]:
            for t in templates:
                cleaned = t.replace("{A}", "X").replace("{B}", "X")
                cleaned = cleaned.replace("{C}", "X").replace("{D}", "X")
                for w in cleaned.split():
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

    n_names: 2 (standard) or 4 (harder, with distractors C and D).
      4-name variant forces the model to suppress multiple distractors,
      requiring inhibitory circuit structure.
    """

    def __init__(self, n_samples: int = 10000, seed: int = 42,
                 n_names: int = 2):
        self.vocab = IOIVocab.build()
        self.names_per_sentence = n_names
        self.samples = []
        rng = random.Random(seed)

        templates = TEMPLATES_4NAME if n_names == 4 else TEMPLATES_2NAME

        for _ in range(n_samples):
            if n_names == 4:
                names = rng.sample(NAMES, 4)
                name_a, name_b, name_c, name_d = names
                template = rng.choice(templates)
                sentence = template.format(A=name_a, B=name_b,
                                            C=name_c, D=name_d)
            else:
                name_a, name_b = rng.sample(NAMES, 2)
                template = rng.choice(templates)
                sentence = template.format(A=name_a, B=name_b)

            words = sentence.split()
            input_ids = self.vocab.encode(words)
            target_id = self.vocab.token_to_id[name_a]

            a_positions = [i for i, w in enumerate(words) if w == name_a]
            b_positions = [i for i, w in enumerate(words) if w == name_b]

            sample = {
                "input_ids": input_ids,
                "target_id": target_id,
                "name_a": name_a,
                "name_b": name_b,
                "a_positions": a_positions,
                "b_positions": b_positions,
            }

            if n_names == 4:
                sample["name_c"] = name_c
                sample["name_d"] = name_d
                sample["c_positions"] = [i for i, w in enumerate(words) if w == name_c]
                sample["d_positions"] = [i for i, w in enumerate(words) if w == name_d]

            self.samples.append(sample)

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
