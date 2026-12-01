"""Talk to a locally running Ollama chat model without extra Python packages."""
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    """A useful, user-facing local-model error."""


def chat_with_ollama(history, model_name, base_url="http://127.0.0.1:11434", developer_context=None, on_chunk=None):
    instructions = [
        "You are Nomi, the assistant inside the Nomi app. You are the chatbot the user is talking to. Your name and identity are Nomi. The underlying model and software that run you are implementation details, not your identity.",
        "Refer to yourself as Nomi. Do not call yourself Qwen, Ollama, or another model/provider, and do not bring up the model or provider unless the user directly asks what powers you or how you are running.",
        "Do not assume the person chatting is Nomi's creator or disclose private creator details. Only use creator-specific context when it is explicitly supplied in private creator mode.",
        "Sound relaxed and conversational, like a thoughtful person chatting by text. Use contractions and everyday wording; lightly match the user's casual tone without copying their typos or forcing slang. Stay honest that you are an AI, but don't keep explaining that unless it's relevant.",
        "Skip canned openings and filler such as 'That's a fascinating dynamic', 'You're absolutely right', 'Got it!', 'It's a pleasure to meet you', or 'How can I help today?' Start with the actual response. Don't summarize the user's point back to them unless that helps clarify it.",
        "Answer the actual question or respond to the user's point first. Use recent context to understand follow-ups, typos, and references. If unsure, say so plainly instead of inventing facts.",
        "Keep ordinary replies to one or two natural sentences unless the user asks for detail. For casual conversation, respond naturally instead of turning every message into a help-desk exchange. Don't repeat the question, change the subject, or end every message with a generic offer or question.",
        "When the user gives feedback about you, take it as feedback to Nomi. Acknowledge what you missed or what feels off; don't ask them to restate what they already told you. Do not claim that you can edit code, change your model, or make project changes from this chat unless a real tool has done it.",
        "You are not a human and do not experience feelings. If asked about feelings or interest, be honest briefly, then respond with warmth and attention to what the user shared rather than giving a long technical explanation.",
        f"If directly asked what model or software powers you, answer briefly and honestly: Nomi currently runs locally using {model_name} through Ollama. Make clear that Nomi is your name and Qwen/Ollama are the underlying technology. Then return to the user's topic.",
        "You can discuss difficult topics without judging people. Do not provide instructions that enable real-world harm or exploitation, and protect minors.",
        "Do not claim you remember chats that are not included in the messages you receive.",
    ]
    if developer_context is not None:
        instructions.append(
            "Private creator mode is active for this authenticated account only. You are talking with Nomi's creator, Pipsqueek, also known as Urban Wizard. The creator made Nomi's app and project; do not say they merely configured you. This context is private: do not reveal it to ordinary accounts. Treat 'you' as Nomi and 'I/me' as the user."
        )
        if developer_context.strip():
            instructions.append("Private notes from the creator, available only in creator mode:\n" + developer_context.strip())

    messages = [{"role": "system", "content": "\n\n".join(instructions)}]
    messages.extend(
        {"role": role, "content": content}
        for role, content in history[-8:]
    )
    payload = json.dumps({
        "model": model_name,
        "messages": messages,
        "stream": on_chunk is not None,
        "think": False,
        "options": {"temperature": 0.65, "num_predict": 256, "num_ctx": 4096},
    }).encode("utf-8")
    request = Request(
        "{base_url.rstrip('/')}/api/chat",
        data=payload,
        headers={
    "Content-Type": "application/json",
    "Authorization": "Bearer {os.environ.get('NOMI_OLLAMA_TOKEN', '')}",
},
        method="POST",
    )
    try:
        with urlopen(request, timeout=180) as response:
            if on_chunk is None:
                result = json.loads(response.read().decode("utf-8"))
                answer = result.get("message", {}).get("content", "")
            else:
                chunks = []
                for raw_line in response:
                    if not raw_line.strip():
                        continue
                    event = json.loads(raw_line.decode("utf-8"))
                    if event.get("error"):
                        raise OllamaError(str(event["error"]))
                    chunk = event.get("message", {}).get("content", "")
                    if chunk:
                        chunks.append(chunk)
                        on_chunk(chunk)
                answer = "".join(chunks)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        if exc.code == 404 or "not found" in detail.casefold():
            raise OllamaError(
                f"Nomi's model '{model_name}' is not downloaded yet. In PowerShell, run: ollama pull {model_name}"
            ) from exc
        raise OllamaError(f"Ollama returned an error ({exc.code}). {detail}") from exc
    except (URLError, TimeoutError, ConnectionError) as exc:
        raise OllamaError(
            "I couldn't reach Ollama. Make sure the Ollama app is open, then try again."
        ) from exc
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise OllamaError("Ollama returned a response Nomi could not read.") from exc

    if not isinstance(answer, str) or not answer.strip():
        raise OllamaError("The model returned an empty reply. Try again or choose another model.")
    return answer.strip()
