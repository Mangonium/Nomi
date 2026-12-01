
import json
import re
from collections import Counter

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<USER>", "<ASSISTANT>", "<END>"]

class NomiTokenizer:
    """Small BPE tokenizer written for Nomi. Special conversation markers stay intact."""

    def __init__(self):
        self.vocab = list(SPECIAL_TOKENS)
        self.merges = []
        self.token_to_id = {}

    def _split(self, text):
        pattern = "(" + "|".join(re.escape(x) for x in SPECIAL_TOKENS) + ")"
        parts = re.split(pattern, text)
        pieces = []
        for part in parts:
            if not part:
                continue
            if part in SPECIAL_TOKENS:
                pieces.append(part)
            else:
                # Keep words, numbers, and punctuation as separate BPE units.
                for item in re.findall(r"[a-zA-Z]+|[0-9]+|[^a-zA-Z0-9\s]|\s+", part.lower()):
                    if item.isspace():
                        pieces.append("▁")
                    else:
                        pieces.extend(list(item))
        return pieces

    def train(self, texts, max_merges=500, min_frequency=2):
        words = []
        for text in texts:
            words.extend(self._split(text))
        # Keep each ordinary text run together, but stop at chat markers so
        # token merges can never cross from one speaker turn into another.
        sequences = []
        current = []
        for piece in words:
            if piece in SPECIAL_TOKENS:
                if current:
                    sequences.append(current)
                    current = []
            else:
                current.append(piece)
        if current:
            sequences.append(current)
        merges = []
        for _ in range(max_merges):
            pair_counts = Counter()
            for seq in sequences:
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += 1
            if not pair_counts:
                break
            pair, freq = pair_counts.most_common(1)[0]
            if freq < min_frequency:
                break
            merged = pair[0] + pair[1]
            merges.append([pair[0], pair[1]])
            new_sequences = []
            for seq in sequences:
                out, i = [], 0
                while i < len(seq):
                    if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                new_sequences.append(out)
            sequences = new_sequences
        self.merges = merges
        tokens = set(SPECIAL_TOKENS)
        for seq in sequences:
            tokens.update(seq)
        # Include all base characters so unseen combinations can fall back.
        for text in texts:
            tokens.update(p for p in self._split(text) if p not in SPECIAL_TOKENS)
        self.vocab = SPECIAL_TOKENS + sorted(tokens - set(SPECIAL_TOKENS))
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}

    def encode(self, text):
        pieces = self._split(text)
        for left, right in self.merges:
            merged = left + right
            out, i = [], 0
            while i < len(pieces):
                if i < len(pieces) - 1 and pieces[i] == left and pieces[i + 1] == right:
                    out.append(merged)
                    i += 2
                else:
                    out.append(pieces[i])
                    i += 1
            pieces = out
        unk = self.token_to_id.get("<UNK>", 1)
        return [self.token_to_id.get(p, unk) for p in pieces]

    def decode(self, ids):
        out = []
        for idx in ids:
            if 0 <= int(idx) < len(self.vocab):
                token = self.vocab[int(idx)]
                if token not in SPECIAL_TOKENS:
                    out.append(token)
        return "".join(out).replace("▁", " ").strip()

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "merges": self.merges}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        obj = cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        obj.vocab = data["vocab"]
        obj.merges = data["merges"]
        obj.token_to_id = {t: i for i, t in enumerate(obj.vocab)}
        return obj
