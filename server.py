"""Serve Nomi's browser app and local Ollama model on this computer only."""
import json
import os
import threading
import webbrowser
from http.cookies import SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from accounts import AccountError, AccountStore
from ollama_backend import OllamaError, chat_with_ollama

BASE = Path(__file__).resolve().parent
WEB_DIR = BASE / "web"
HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8000"))
OLLAMA_HOST = os.environ.get("NOMI_OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL_NAME = os.environ.get("NOMI_MODEL", "qwen3.5:2b").strip() or "qwen3.5:2b"
DEFAULT_ENGINE = os.environ.get("NOMI_ENGINE", "ollama").strip().lower()
if DEFAULT_ENGINE not in ("nomi", "ollama"):
    DEFAULT_ENGINE = "ollama"
MAX_BODY_BYTES = 64_000
MAX_ACCOUNT_BODY_BYTES = 5_000_000
MAX_MESSAGES = 16
MAX_MESSAGE_CHARS = 3_000
MODEL_LOCK = threading.Lock()
NATIVE_RUNTIME = None
NATIVE_MEMORY = None


class NativeModelError(RuntimeError):
    """A useful message when Nomi's own experimental model cannot load."""


def chat_with_native(history):
    global NATIVE_RUNTIME, NATIVE_MEMORY
    if NATIVE_RUNTIME is None:
        try:
            from chat import load_nomi, respond
            from memory import ExampleMemory
            tokenizer, model = load_nomi()
            NATIVE_MEMORY = ExampleMemory(BASE)
            NATIVE_RUNTIME = (tokenizer, model, respond)
        except (ImportError, FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
            raise NativeModelError(
                "Nomi's own model could not load. Install its Python dependency with: python -m pip install -r requirements.txt"
            ) from exc
    tokenizer, model, respond = NATIVE_RUNTIME
    try:
        return respond(history, tokenizer, model, NATIVE_MEMORY, experimental=True)
    except Exception as exc:
        raise NativeModelError("Nomi's experimental model hit a problem while generating a reply.") from exc


class NomiHandler(SimpleHTTPRequestHandler):
    server_version = "NomiLocal/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def do_GET(self):
        if self.path == "/api/health":
            self._json(200, {"ok": True, "defaultEngine": DEFAULT_ENGINE,
                             "nativeAvailable": (BASE / "nomi_model.pth").is_file() and (BASE / "tokenizer.json").is_file(),
                             "model": MODEL_NAME})
            return
        if self.path == "/api/account":
            user = self._current_user()
            self._json(200, {"loggedIn": bool(user), "username": user["username"] if user else None,
                             "isDeveloper": bool(user and user["is_developer"])})
            return
        if self.path == "/api/developer/note":
            user = self._current_user()
            if not user or not user["is_developer"]:
                self._json(403, {"error": "Creator access is required."})
                return
            self._json(200, {"note": ACCOUNTS.developer_note(user["id"])})
            return
        if self.path == "/api/conversations":
            user = self._current_user()
            if not user:
                self._json(401, {"error": "Sign in to view saved chats."})
                return
            self._json(200, {"conversations": ACCOUNTS.conversations(user["id"])})
            return
        super().do_GET()

    def do_POST(self):
        if self.path in ("/api/register", "/api/login"):
            try:
                payload = self._read_json()
                if not isinstance(payload, dict):
                    raise ValueError("Send an account name and password.")
                if self.path == "/api/register":
                    result = ACCOUNTS.register(payload.get("username", ""), payload.get("password", ""))
                else:
                    result = ACCOUNTS.login(payload.get("username", ""), payload.get("password", ""))
                self._json(200, {"loggedIn": True, "username": result["username"], "isDeveloper": bool(result.get("is_developer"))}, {
                    "Set-Cookie": f"nomi_session={result['token']}; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000"
                })
            except (ValueError, AccountError) as exc:
                self._json(400, {"error": str(exc)})
            return
        if self.path == "/api/developer/claim":
            user = self._current_user()
            if not user:
                self._json(401, {"error": "Sign in before claiming creator access."})
                return
            try:
                payload = self._read_json()
                ACCOUNTS.claim_developer(user["id"], payload.get("creatorKey") if isinstance(payload, dict) else None)
                self._json(200, {"isDeveloper": True})
            except (ValueError, AccountError) as exc:
                self._json(400, {"error": str(exc)})
            return
        if self.path == "/api/logout":
            token = self._session_token()
            ACCOUNTS.logout(token)
            self._json(200, {"loggedIn": False}, {
                "Set-Cookie": "nomi_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
            })
            return
        if self.path != "/api/chat":
            self._json(404, {"error": "That route does not exist."})
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._json(415, {"error": "Send chat messages as JSON."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "The message size was not valid."})
            return
        if size <= 0 or size > MAX_BODY_BYTES:
            self._json(413, {"error": "That message is too large. Try a shorter one."})
            return

        try:
            payload = self._read_json(size)
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
            messages = payload.get("messages")
            if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_MESSAGES:
                raise ValueError("Please send a recent conversation with at least one message.")

            history = []
            total_chars = 0
            previous_role = None
            for item in messages:
                if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
                    raise ValueError("A message needs a user or assistant role.")
                role = item["role"]
                content = item.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Messages cannot be empty.")
                if len(content) > MAX_MESSAGE_CHARS:
                    raise ValueError(f"Keep each message under {MAX_MESSAGE_CHARS:,} characters.")
                if previous_role is not None and role == previous_role:
                    raise ValueError("Chat messages need to alternate between user and assistant.")
                previous_role = role
                total_chars += len(content)
                history.append((role, content.strip()))
            if history[-1][0] != "user":
                raise ValueError("The last message needs to be from you.")
            if total_chars > 12_000:
                raise ValueError("That conversation is too long. Start a fresh chat and try again.")

            engine = payload.get("engine", DEFAULT_ENGINE)
            if engine not in ("nomi", "ollama"):
                raise ValueError("Choose Nomi's own model or the optional Ollama model.")
            with MODEL_LOCK:
                if engine == "nomi":
                    answer = chat_with_native(history[-12:])
                else:
                    user = self._current_user()
                    private_context = ACCOUNTS.developer_note(user["id"]) if user and user["is_developer"] else None
                    self._stream_ollama(history[-12:], private_context)
                    return
            if not answer:
                answer = "Hmm, I got stuck there. Want to try saying it another way?"
            self._json(200, {"reply": answer})
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            self._json(400, {"error": str(exc)})
        except OllamaError as exc:
            self._json(503, {"error": str(exc)})
        except NativeModelError as exc:
            self._json(503, {"error": str(exc)})
        except Exception:
            self._json(500, {"error": "Nomi ran into a problem while replying. Try restarting the local app."})

    def _stream_ollama(self, history, developer_context):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-transform")
        self.send_header("Connection", "close")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        def write_event(event):
            self.wfile.write(json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n")
            self.wfile.flush()

        try:
            answer = chat_with_ollama(
                history, MODEL_NAME, OLLAMA_HOST, developer_context,
                on_chunk=lambda chunk: write_event({"token": chunk}),
            )
            if answer:
                write_event({"done": True})
            else:
                write_event({"error": "Nomi got stuck before finishing that reply. Try again."})
        except OllamaError as exc:
            try:
                write_event({"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        except (BrokenPipeError, ConnectionResetError, OSError):
            # The browser closed its stream. The upstream Ollama response closes with it.
            pass
        except Exception:
            try:
                write_event({"error": "Nomi ran into a problem while replying. Try restarting the local app."})
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    def do_PUT(self):
        if self.path == "/api/developer/note":
            user = self._current_user()
            if not user or not user["is_developer"]:
                self._json(403, {"error": "Creator access is required."})
                return
            try:
                payload = self._read_json()
                ACCOUNTS.save_developer_note(user["id"], payload.get("note") if isinstance(payload, dict) else None)
                self._json(200, {"ok": True})
            except (ValueError, AccountError) as exc:
                self._json(400, {"error": str(exc)})
            return
        if self.path != "/api/conversations":
            self._json(404, {"error": "That route does not exist."})
            return
        user = self._current_user()
        if not user:
            self._json(401, {"error": "Sign in to save chats."})
            return
        try:
            payload = self._read_json(max_bytes=MAX_ACCOUNT_BODY_BYTES)
            ACCOUNTS.save_conversations(user["id"], payload.get("conversations") if isinstance(payload, dict) else None)
            self._json(200, {"ok": True})
        except (ValueError, AccountError) as exc:
            self._json(400, {"error": str(exc)})

    def do_DELETE(self):
        prefix = "/api/conversations/"
        if not self.path.startswith(prefix):
            self._json(404, {"error": "That route does not exist."})
            return
        user = self._current_user()
        if not user:
            self._json(401, {"error": "Sign in to delete saved chats."})
            return
        chat_id = unquote(self.path[len(prefix):])
        ACCOUNTS.delete_conversation(user["id"], chat_id)
        self._json(200, {"ok": True})

    def _read_json(self, known_size=None, max_bytes=MAX_BODY_BYTES):
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise ValueError("Send data as JSON.")
        try:
            size = known_size if known_size is not None else int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("The request size was not valid.") from exc
        if size <= 0 or size > max_bytes:
            raise ValueError("That request is too large.")
        try:
            return json.loads(self.rfile.read(size).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("The request JSON could not be read.") from exc

    def _session_token(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
            return cookie["nomi_session"].value if "nomi_session" in cookie else ""
        except Exception:
            return ""

    def _current_user(self):
        return ACCOUNTS.user_for_token(self._session_token())

    def _json(self, status, value, headers=None):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, header_value in (headers or {}).items():
            self.send_header(name, header_value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Keep private chat text and API request details out of the terminal.
        if not self.path.startswith("/api/"):
            super().log_message(format, *args)


if __name__ == "__main__":
    ACCOUNTS = AccountStore(BASE / "nomi_data.sqlite3")

    print(f"Nomi is running at http://localhost:{PORT}")
    if DEFAULT_ENGINE == "nomi":
        print("Default reply engine: Nomi's own experimental model")
        print(f"Optional comparison engine: Ollama model {MODEL_NAME}")
    else:
        print(f"Default reply engine: Ollama model {MODEL_NAME}")
        print("Optional comparison engine: Nomi's own experimental model")
    print("This server only accepts connections from this computer. Press Ctrl+C to stop.")
    if ACCOUNTS.creator_key:
        print(f"One-time creator access code: {ACCOUNTS.creator_key}")
        print("Keep this code private and enter it in your signed-in account's creator access section.")
    try:
        server = ThreadingHTTPServer((HOST, PORT), NomiHandler)
    except OSError as exc:
        raise SystemExit(f"Could not use port {PORT}. Close another Nomi window, then try again.") from exc
    browser = threading.Timer(1.0, webbrowser.open, args=(f"http://localhost:{PORT}",))
    browser.daemon = True
    browser.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nNomi stopped.")
    finally:
        server.server_close()
