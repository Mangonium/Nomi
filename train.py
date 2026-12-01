"""Train Nomi on the project's original conversation examples."""
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import NomiModel
from tokenizer import NomiTokenizer

BASE = Path(__file__).resolve().parent
DATA_FILES = sorted(BASE.glob("training_data*.jsonl"))
TOKENIZER_FILE = BASE / "tokenizer.json"
MODEL_FILE = BASE / "nomi_model.pth"
BATCH_SIZE = 8
MAX_SEQUENCE = 160
MAX_STEPS = 1200
EVALUATE_EVERY = 100
PATIENCE = 4

# Small GRU batches run much more efficiently without a large CPU thread pool.
torch.set_num_threads(1)


def load_conversations():
    unique_conversations = {}
    for data_file in DATA_FILES:
        with data_file.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {data_file.name}, line {line_number}: {exc}") from exc
                messages = item.get("messages") if isinstance(item, dict) else None
                if not isinstance(messages, list) or len(messages) < 2 or len(messages) % 2:
                    raise ValueError(
                        f"{data_file.name}, line {line_number} needs complete user/assistant message pairs"
                    )
                for index, message in enumerate(messages):
                    if (
                        not isinstance(message, dict)
                        or message.get("role") not in ("user", "assistant")
                        or message.get("role") != ("user" if index % 2 == 0 else "assistant")
                        or not isinstance(message.get("content"), str)
                        or not message["content"].strip()
                    ):
                        raise ValueError(f"Invalid chat message in {data_file.name}, line {line_number}")
                key = json.dumps(messages, ensure_ascii=True, sort_keys=True).lower()
                unique_conversations.setdefault(key, messages)
    conversations = list(unique_conversations.values())
    if len(conversations) < 10:
        raise ValueError("Add at least 10 conversations before training.")
    return conversations


def serialize(messages):
    parts = []
    for message in messages:
        marker = "<USER>" if message["role"] == "user" else "<ASSISTANT>"
        parts.extend((marker, " ", message["content"].strip(), " "))
    parts.append("<END>")
    return "".join(parts)


def build_training_stream(conversations, tokenizer):
    """Return token ids with loss enabled only for assistant replies."""
    samples = []
    for messages in conversations:
        token_ids, loss_mask = [], []
        for message in messages:
            marker = "<USER>" if message["role"] == "user" else "<ASSISTANT>"
            is_assistant = message["role"] == "assistant"
            marker_ids = tokenizer.encode(marker + " ")
            content_ids = tokenizer.encode(message["content"].strip() + " ")
            token_ids.extend(marker_ids)
            loss_mask.extend([0] * len(marker_ids))
            token_ids.extend(content_ids)
            loss_mask.extend([int(is_assistant)] * len(content_ids))
        end_ids = tokenizer.encode("<END>")
        token_ids.extend(end_ids)
        loss_mask.extend([1] * len(end_ids))
        if len(token_ids) > 2:
            samples.append((token_ids, loss_mask))
    return samples


def make_batch(samples, device):
    max_len = min(max(len(ids) for ids, _ in samples), MAX_SEQUENCE)
    if max_len < 2:
        return None, None
    x = torch.zeros((len(samples), max_len - 1), dtype=torch.long)
    y = torch.full((len(samples), max_len - 1), -100, dtype=torch.long)
    for row, (ids, mask) in enumerate(samples):
        ids, mask = ids[:max_len], mask[:max_len]
        usable = len(ids) - 1
        x[row, :usable] = torch.tensor(ids[:-1])
        targets = torch.tensor(ids[1:])
        target_mask = torch.tensor(mask[1:], dtype=torch.bool)
        targets[~target_mask] = -100
        y[row, :usable] = targets
    return x.to(device), y.to(device)


@torch.inference_mode()
def evaluate(model, samples, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(samples), BATCH_SIZE):
        x, y = make_batch(samples[start:start + BATCH_SIZE], device)
        logits, _ = model(x)
        count = int((y != -100).sum().item())
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_loss += float(loss.item())
        total_tokens += count
    return total_loss / max(total_tokens, 1)


def main():
    random.seed(42)
    torch.manual_seed(42)
    conversations = load_conversations()
    random.shuffle(conversations)
    validation_count = max(1, round(len(conversations) * 0.1))
    validation_conversations = conversations[:validation_count]
    train_conversations = conversations[validation_count:]

    # Learn the tokenizer from training data only, keeping the validation set unseen.
    tokenizer = NomiTokenizer()
    tokenizer.train([serialize(c) for c in train_conversations], max_merges=750, min_frequency=2)
    train_samples = build_training_stream(train_conversations, tokenizer)
    validation_samples = build_training_stream(validation_conversations, tokenizer)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NomiModel(len(tokenizer.vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.02)
    print(f"Conversations: {len(conversations)} ({len(train_conversations)} train, {len(validation_conversations)} validation)")
    print(f"Vocabulary: {len(tokenizer.vocab)} tokens")
    print(f"Device: {device}")
    print("Training with validation-based early stopping...")

    started = time.time()
    best_validation = float("inf")
    best_step = 0
    best_state = None
    stale_evaluations = 0
    final_step = 0

    for step in range(1, MAX_STEPS + 1):
        model.train()
        chosen = random.choices(train_samples, k=BATCH_SIZE)
        x, y = make_batch(chosen, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=-100,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_step = step

        if step == 1 or step % EVALUATE_EVERY == 0:
            validation_loss = evaluate(model, validation_samples, device)
            print(f"Step {step:4d}/{MAX_STEPS} | train {loss.item():.4f} | validation {validation_loss:.4f}")
            if validation_loss < best_validation - 0.002:
                best_validation = validation_loss
                best_step = step
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                stale_evaluations = 0
            else:
                stale_evaluations += 1
                if stale_evaluations >= PATIENCE:
                    print("Stopping early: validation quality stopped improving.")
                    break

    if best_state is None:
        best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    checkpoint = {
        "model_state": best_state,
        "vocab_size": len(tokenizer.vocab),
        "embedding_dim": 128,
        "hidden_dim": 256,
        "layers": 2,
        "training_conversations": len(train_conversations),
        "validation_conversations": len(validation_conversations),
        "best_validation_loss": best_validation,
        "best_training_step": best_step,
        "training_steps": final_step,
    }

    # Stage both artifacts first so an interrupted training run does not leave
    # a half-written model or tokenizer behind.
    tokenizer_tmp = TOKENIZER_FILE.with_suffix(".json.tmp")
    model_tmp = MODEL_FILE.with_suffix(".pth.tmp")
    tokenizer.save(tokenizer_tmp)
    torch.save(checkpoint, model_tmp)
    tokenizer_tmp.replace(TOKENIZER_FILE)
    model_tmp.replace(MODEL_FILE)
    print(f"Saved best checkpoint to {MODEL_FILE}")
    print(f"Best validation loss: {best_validation:.4f}")
    print(f"Training time: {time.time() - started:.1f} seconds")


if __name__ == "__main__":
    main()
