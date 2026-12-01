# Nomi web app

The browser UI talks to the local Python server. The server sends recent chat messages to Ollama on this computer and shows Nomi's reply. Nomi's system prompt sets the name and tone; the chosen model is the engine underneath.

Chat history is saved in this browser's local storage. Use **Clear chats** to remove it.

The top bar shows which local model Nomi uses. If a reply says the model is missing, download the configured model with Ollama, then try again.

The server is local-only. For public hosting, use a secured production deployment and do not expose the local Ollama API directly to the internet.
