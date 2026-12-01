"""A tiny, dependency-free retrieval layer for Nomi's example conversations."""
import json
import math
import re
from collections import Counter
from pathlib import Path

STOP_WORDS = {
    "a", "an", "and", "are", "about", "can", "could", "do", "does", "for",
    "from", "give", "help", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "please", "tell", "that", "the", "to", "what", "when", "where",
    "why", "with", "would", "you", "your",
}


def _words(text):
    words = re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)
    normalized = []
    for word in words:
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word not in STOP_WORDS:
            normalized.append(word)
    return normalized


def _features(text):
    words = _words(text)
    features = {f"w:{word}" for word in words}
    features.update(f"b:{left}_{right}" for left, right in zip(words, words[1:]))
    return features


class ExampleMemory:
    """Find a close authored example and reuse its reply for familiar questions."""

    def __init__(self, data_dir):
        self.examples = []
        self.known_words = set()
        seen = set()
        for data_path in sorted(Path(data_dir).glob("training_data*.jsonl")):
            with data_path.open("r", encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    messages = item.get("messages", [])
                    for message in messages:
                        if isinstance(message, dict) and isinstance(message.get("content"), str):
                            self.known_words.update(_words(message["content"]))
                    for index, message in enumerate(messages[:-1]):
                        following = messages[index + 1]
                        if message.get("role") != "user" or following.get("role") != "assistant":
                            continue
                        prompt = message.get("content", "").strip()
                        answer = following.get("content", "").strip()
                        key = prompt.casefold()
                        if prompt and answer and key not in seen:
                            seen.add(key)
                            self.examples.append({
                                "prompt": prompt,
                                "answer": answer,
                                "features": _features(prompt),
                            })

        document_frequency = Counter()
        for example in self.examples:
            document_frequency.update(example["features"])
        self.idf = {
            feature: 1.0 + math.log((len(self.examples) + 1) / (count + 1))
            for feature, count in document_frequency.items()
        }
        self.norms = [
            math.sqrt(sum(self.idf[feature] ** 2 for feature in item["features"]))
            for item in self.examples
        ]

    def find_example(self, query, threshold=0.5):
        query_features = _features(query)
        if not query_features:
            return None
        query_words = {feature for feature in query_features if feature.startswith("w:")}
        query_norm = math.sqrt(sum(self.idf.get(feature, 1.0) ** 2 for feature in query_features))
        if not query_norm:
            return None
        best_example, best_score = None, 0.0
        for example, example_norm in zip(self.examples, self.norms):
            shared = query_features.intersection(example["features"])
            if not shared or not example_norm:
                continue
            shared_words = {feature for feature in shared if feature.startswith("w:")}
            # A single common topic word is not enough to reuse a whole answer.
            # This avoids, for example, answering a dog-party request with the
            # definition of "budget" just because both prompts mention money.
            if len(query_words) >= 4 and (len(shared_words) < 2 or len(shared_words) / len(query_words) < 0.4):
                continue
            dot = sum(self.idf.get(feature, 1.0) ** 2 for feature in shared)
            score = dot / (query_norm * example_norm)
            if score > best_score:
                best_example, best_score = example, score
        if best_example is None or best_score < threshold:
            return None
        return {"prompt": best_example["prompt"], "answer": best_example["answer"], "score": best_score}

    def find(self, query, threshold=0.5):
        """Return the authored reply for legacy example-only mode."""
        example = self.find_example(query, threshold)
        return example["answer"] if example else None

    def sounds_like_learned_text(self, text, max_unknown_ratio=0.28):
        """Reject generations dominated by words absent from Nomi's training text."""
        words = _words(text)
        if len(words) < 2:
            return True
        unknown = sum(word not in self.known_words for word in words)
        checked = len(words)
        return checked == 0 or unknown / checked <= max_unknown_ratio
