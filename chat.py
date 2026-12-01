"""Inference helpers and a tiny terminal chat for Nomi."""
from pathlib import Path
import re

import torch

from model import NomiModel
from tokenizer import NomiTokenizer, SPECIAL_TOKENS

BASE = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_CONTEXT_TOKENS = 160


def load_nomi():
    """Load a matching tokenizer and checkpoint, failing clearly if they differ."""
    if DEVICE.type == "cpu":
        # Tiny recurrent models are usually faster without a large OpenMP pool.
        torch.set_num_threads(1)
    tokenizer = NomiTokenizer.load(BASE / "tokenizer.json")
    checkpoint = torch.load(
        BASE / "nomi_model.pth",
        map_location=DEVICE,
        weights_only=True,
    )
    required = {"vocab_size", "embedding_dim", "hidden_dim", "layers", "model_state"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Model checkpoint is missing fields: {', '.join(sorted(missing))}")
    if checkpoint["vocab_size"] != len(tokenizer.vocab):
        raise ValueError(
            "The model and tokenizer do not match. Rebuild both with: python train.py"
        )
    model = NomiModel(
        checkpoint["vocab_size"],
        checkpoint["embedding_dim"],
        checkpoint["hidden_dim"],
        checkpoint["layers"],
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return tokenizer, model


def _escape_control_markers(text):
    # Keep literal user text from being interpreted as a chat-role token.
    for marker in SPECIAL_TOKENS:
        text = text.replace(marker, marker.replace("<", "‹").replace(">", "›"))
    return text


def _restore_sentence_case(text):
    """Add basic display capitalization to the lowercase-trained model's text."""
    text = re.sub(r"(?m)(^|[.!?]\s+)([a-z])", lambda match: match.group(1) + match.group(2).upper(), text)
    return re.sub(r"\bi\b", "I", text)


@torch.inference_mode()
def reply(history, tokenizer, model, max_new_tokens=90, temperature=0.9, top_k=32):
    """Generate one reply from recent (role, text) pairs."""
    if not 1 <= max_new_tokens <= 256:
        raise ValueError("max_new_tokens must be between 1 and 256")
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")

    prompt_parts = []
    for role, content in history[-12:]:
        if role not in ("user", "assistant"):
            raise ValueError("Chat roles must be 'user' or 'assistant'.")
        marker = "<USER>" if role == "user" else "<ASSISTANT>"
        prompt_parts.extend((marker, " ", _escape_control_markers(str(content).strip()), " "))
    prompt_parts.append("<ASSISTANT> ")
    ids = tokenizer.encode("".join(prompt_parts))
    generated = []
    device = next(model.parameters()).device
    blocked_ids = [
        tokenizer.token_to_id[token]
        for token in ("<PAD>", "<UNK>", "<USER>", "<ASSISTANT>")
        if token in tokenizer.token_to_id
    ]
    end_id = tokenizer.token_to_id.get("<END>")

    # Process the prompt once, then pass only each new token with the GRU state.
    # Re-running the entire prompt for every generated token made replies needlessly slow.
    context = ids[-MAX_CONTEXT_TOKENS:]
    x = torch.tensor([context], dtype=torch.long, device=device)
    logits, hidden = model(x)
    for _ in range(max_new_tokens):
        next_logits = logits[0, -1] / max(float(temperature), 0.05)
        if blocked_ids:
            next_logits[blocked_ids] = -torch.inf
        if top_k > 0:
            values, indices = torch.topk(next_logits, min(int(top_k), next_logits.numel()))
            filtered = torch.full_like(next_logits, -torch.inf)
            filtered[indices] = values
            next_logits = filtered
        next_id = int(torch.multinomial(torch.softmax(next_logits, dim=-1), 1).item())
        if next_id == end_id:
            break
        generated.append(next_id)
        ids.append(next_id)
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, hidden = model(x, hidden)

    return _restore_sentence_case(tokenizer.decode(generated).strip())


def respond(history, tokenizer, model, memory=None, experimental=False):
    """Use a close authored answer; avoid random text when the model is unsure."""
    latest_user = next((text for role, text in reversed(history) if role == "user"), "")
    normalized = re.sub(r"[^a-z0-9\s]", "", latest_user.casefold()).strip()
    normalized_words = set(normalized.split())

    if normalized in {"stop", "stop it", "stop talking", "thats enough", "enough"}:
        return "Okay. I'll stop here."
    if (
        "wrong with you" in normalized
        or normalized in {"you are wrong", "youre wrong"}
        or ("broken" in normalized_words and normalized_words.intersection({"you", "u", "nomi"}))
    ):
        return "You're right, that reply was nonsense. I'm sorry. I'm still a tiny model. Ask me again in examples mode, or add a little more detail if I don't have a close example."
    if normalized in {"what", "huh", "what do you mean", "what now"}:
        return "Which part do you mean? Give me a little more detail and I'll try to explain it."

    if memory is not None:
        remembered = memory.find(latest_user)
        if remembered:
            return remembered
    if experimental:
        answer = reply(history, tokenizer, model, temperature=0.72, top_k=24)
        if memory is not None and not memory.sounds_like_learned_text(answer):
            return "I'm still learning this kind of question, and I don't want to make up an answer. Could you try asking it a different way?"
        return answer
    return "I don't have a solid answer for that yet. Tell me a little more about what you're curious about, and I'll try to get closer."


def main():
    try:
        tokenizer, model = load_nomi()
        from memory import ExampleMemory
        memory = ExampleMemory(BASE)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"Could not load Nomi: {exc}")
        print("If this is a new install, run: python train.py")
        return

    history = []
    print("Nomi is ready. Type /reset to clear the chat or /quit to leave.")
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not user_text:
            continue
        command = user_text.lower()
        if command in ("/quit", "/exit"):
            print("Bye.")
            break
        if command == "/reset":
            history = []
            print("Nomi: Fresh start.")
            continue

        history.append(("user", user_text))
        answer = respond(history, tokenizer, model, memory)
        if not answer:
            answer = "Hmm, I got stuck there. Want to try saying it another way?"
        print("Nomi:", answer)
        history.append(("assistant", answer))
        history = history[-8:]


if __name__ == "__main__":
    main()
