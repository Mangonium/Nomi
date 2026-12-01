"""Local-only account storage for the Nomi prototype."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path

ITERATIONS = 310_000
SESSION_SECONDS = 30 * 24 * 60 * 60
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_]{3,24}$")


class AccountError(ValueError):
    pass


class AccountStore:
    def __init__(self, path: Path):
        self.path = path
        self.creator_key_path = path.with_name("nomi_creator_key.txt")
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    is_developer INTEGER NOT NULL DEFAULT 0,
                    developer_note TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    messages TEXT NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS conversation_user_date
                    ON conversations(user_id, updated_at DESC);
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(users)")}
            if "is_developer" not in columns:
                db.execute("ALTER TABLE users ADD COLUMN is_developer INTEGER NOT NULL DEFAULT 0")
            if "developer_note" not in columns:
                db.execute("ALTER TABLE users ADD COLUMN developer_note TEXT NOT NULL DEFAULT ''")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_nomi_developer ON users(is_developer) WHERE is_developer = 1")
            creator_exists = db.execute("SELECT 1 FROM users WHERE is_developer = 1 LIMIT 1").fetchone()
        self.creator_key = ""
        if creator_exists:
            self.creator_key_path.unlink(missing_ok=True)
        else:
            if not self.creator_key_path.exists():
                self.creator_key_path.write_text(secrets.token_urlsafe(18), encoding="utf-8")
            self.creator_key = self.creator_key_path.read_text(encoding="utf-8").strip()

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @staticmethod
    def _token_hash(token):
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _new_session(self, user_id):
        token = secrets.token_urlsafe(32)
        with self._connect() as db:
            db.execute("DELETE FROM sessions WHERE expires_at < ?", (int(time.time()),))
            db.execute("INSERT INTO sessions VALUES (?, ?, ?)",
                       (self._token_hash(token), user_id, int(time.time()) + SESSION_SECONDS))
        return token

    def register(self, username, password, creator_key=""):
        if not isinstance(username, str):
            raise AccountError("Enter a username using letters, numbers, or underscores.")
        username = username.strip()
        if not USERNAME_RE.fullmatch(username):
            raise AccountError("Username must be 3–24 characters using letters, numbers, or underscores.")
        if not isinstance(password, str) or len(password) < 10 or len(password) > 256:
            raise AccountError("Choose a password between 10 and 256 characters.")
        salt = os.urandom(16)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
        is_developer = False
        if creator_key:
            if not self.creator_key or not hmac.compare_digest(str(creator_key), self.creator_key):
                raise AccountError("That creator access code is not valid.")
            is_developer = True
        try:
            with self._connect() as db:
                cursor = db.execute("INSERT INTO users(username, salt, password_hash, is_developer) VALUES (?, ?, ?, ?)",
                                    (username, salt, digest, int(is_developer)))
                user_id = cursor.lastrowid
        except sqlite3.IntegrityError as exc:
            raise AccountError("That username is already in use on this computer.") from exc
        if is_developer:
            self.creator_key_path.unlink(missing_ok=True)
            self.creator_key = ""
        return {"username": username, "token": self._new_session(user_id), "is_developer": is_developer}

    def login(self, username, password):
        if not isinstance(username, str) or not isinstance(password, str):
            raise AccountError("Username or password is incorrect.")
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE username = ? COLLATE NOCASE", (username.strip(),)).fetchone()
        if not row:
            raise AccountError("Username or password is incorrect.")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), row["salt"], ITERATIONS)
        if not hmac.compare_digest(digest, row["password_hash"]):
            raise AccountError("Username or password is incorrect.")
        return {"username": row["username"], "token": self._new_session(row["id"]),
                "is_developer": bool(row["is_developer"])}

    def user_for_token(self, token):
        if not token:
            return None
        with self._connect() as db:
            row = db.execute("""SELECT users.id, users.username, users.is_developer FROM sessions
                JOIN users ON users.id = sessions.user_id
                WHERE sessions.token_hash = ? AND sessions.expires_at > ?""",
                (self._token_hash(token), int(time.time()))).fetchone()
        return dict(row) if row else None

    def claim_developer(self, user_id, creator_key):
        if not self.creator_key or not isinstance(creator_key, str) or not hmac.compare_digest(creator_key, self.creator_key):
            raise AccountError("That creator access code is not valid.")
        try:
            with self._connect() as db:
                db.execute("UPDATE users SET is_developer = 1 WHERE id = ?", (user_id,))
        except sqlite3.IntegrityError as exc:
            raise AccountError("Creator access has already been claimed on this computer.") from exc
        self.creator_key_path.unlink(missing_ok=True)
        self.creator_key = ""

    def developer_note(self, user_id):
        with self._connect() as db:
            row = db.execute("SELECT developer_note FROM users WHERE id = ? AND is_developer = 1", (user_id,)).fetchone()
        if not row:
            raise AccountError("Developer access is required.")
        return row["developer_note"]

    def save_developer_note(self, user_id, note):
        if not isinstance(note, str) or len(note) > 2000:
            raise AccountError("Keep the private creator note under 2,000 characters.")
        with self._connect() as db:
            cursor = db.execute("UPDATE users SET developer_note = ? WHERE id = ? AND is_developer = 1", (note.strip(), user_id))
        if cursor.rowcount != 1:
            raise AccountError("Developer access is required.")

    def logout(self, token):
        if token:
            with self._connect() as db:
                db.execute("DELETE FROM sessions WHERE token_hash = ?", (self._token_hash(token),))

    def conversations(self, user_id):
        with self._connect() as db:
            rows = db.execute("SELECT id, title, messages, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC LIMIT 12",
                              (user_id,)).fetchall()
        result = []
        for row in rows:
            result.append({"id": row["id"], "title": row["title"],
                           "messages": json.loads(row["messages"]), "updatedAt": row["updated_at"]})
        return result

    def save_conversations(self, user_id, conversations):
        if not isinstance(conversations, list) or len(conversations) > 12:
            raise AccountError("You can save up to 12 chats.")
        clean = []
        seen = set()
        for item in conversations:
            if not isinstance(item, dict):
                raise AccountError("A chat could not be saved.")
            chat_id, title, messages = item.get("id"), item.get("title"), item.get("messages")
            if not isinstance(chat_id, str) or not re.fullmatch(r"[a-zA-Z0-9-]{1,80}", chat_id) or chat_id in seen:
                raise AccountError("A chat id was not valid.")
            if not isinstance(title, str) or len(title) > 120 or not isinstance(messages, list) or len(messages) > 60:
                raise AccountError("A chat is too long to save.")
            safe_messages = []
            for message in messages:
                if (not isinstance(message, dict) or message.get("role") not in ("user", "assistant")
                        or not isinstance(message.get("content"), str) or len(message["content"]) > 3000):
                    raise AccountError("A chat message could not be saved.")
                safe_messages.append({"role": message["role"], "content": message["content"]})
            seen.add(chat_id)
            clean.append((chat_id, title, json.dumps(safe_messages, ensure_ascii=False),
                          int(item.get("updatedAt", time.time() * 1000))))
        with self._connect() as db:
            db.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))
            db.executemany("INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
                           [(cid, user_id, title, messages, updated) for cid, title, messages, updated in clean])

    def delete_conversation(self, user_id, chat_id):
        with self._connect() as db:
            db.execute("DELETE FROM conversations WHERE user_id = ? AND id = ?", (user_id, chat_id))
