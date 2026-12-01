const form = document.querySelector('#chat-form');
const input = document.querySelector('#message-input');
const sendButton = document.querySelector('#send-button');
const messagesNode = document.querySelector('#messages');
const welcome = document.querySelector('#welcome');
const sidebar = document.querySelector('#sidebar');
const conversationList = document.querySelector('#conversation-list');
const activeTitle = document.querySelector('#active-title');
const notice = document.querySelector('#notice');
const modelLabel = document.querySelector('#model-label');
const engineToggle = document.querySelector('#engine-toggle');

const STORAGE_KEY = 'nomi-local-conversations-v1';
const MAX_SAVED_CONVERSATIONS = 12;
const MAX_SAVED_MESSAGES = 30;
let conversations = [];
let activeId = null;
let account = null;
let accountIsDeveloper = false;
let selectedEngine = sessionStorage.getItem('nomi-engine') || 'ollama';
let availableEngines = { nomi: true, ollama: true };
let sending = false;
let noticeTimer;
let saveTimer;

function makeId() {
  return globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function makeConversation() {
  const conversation = { id: makeId(), title: 'New conversation', messages: [], updatedAt: Date.now() };
  conversations.unshift(conversation);
  activeId = conversation.id;
  return conversation;
}

function activeConversation() {
  return conversations.find((item) => item.id === activeId) || makeConversation();
}

function showNotice(text) {
  notice.textContent = text;
  notice.hidden = false;
  window.clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => { notice.hidden = true; }, 6000);
}

function loadState() {
  try {
    localStorage.removeItem(STORAGE_KEY);
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || '{}');
    if (saved.version === 1 && Array.isArray(saved.conversations)) {
      conversations = saved.conversations
        .filter((item) => item && typeof item.id === 'string' && Array.isArray(item.messages))
        .slice(0, MAX_SAVED_CONVERSATIONS);
      activeId = conversations.some((item) => item.id === saved.activeId) ? saved.activeId : null;
    }
  } catch {
    conversations = [];
    activeId = null;
    showNotice('Saved chat history could not be read. Start a fresh chat.');
  }
  if (!activeId) makeConversation();
}

function saveState() {
  conversations = conversations
    .filter((item) => item.messages.length > 0 || item.id === activeId)
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, MAX_SAVED_CONVERSATIONS);
  const state = {
      version: 1,
      activeId,
      conversations: conversations.map((item) => ({
        ...item,
        messages: item.messages.slice(-MAX_SAVED_MESSAGES)
      }))
    };
  if (!account) {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
      showNotice('Your browser could not keep this guest chat. You can still talk while this tab stays open.');
    }
    return;
  }
  window.clearTimeout(saveTimer);
  saveTimer = window.setTimeout(async () => {
    try {
      const response = await fetch('/api/conversations', {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ conversations: state.conversations })
      });
      if (!response.ok) throw new Error('Saved chats could not be updated.');
    } catch (error) { showNotice(error.message); }
  }, 300);
}

function titleFor(conversation) {
  const first = conversation.messages.find((item) => item.role === 'user')?.content || '';
  return first.length > 32 ? `${first.slice(0, 31).trimEnd()}…` : (first || 'New conversation');
}

function addMessage(role, text, extraClass = '') {
  const row = document.createElement('div');
  row.className = `message ${role} ${extraClass}`.trim();
  if (role === 'assistant') {
    const mark = document.createElement('img');
    mark.className = 'message-mark';
    mark.src = 'nomi-mark.svg';
    mark.alt = '';
    row.append(mark);
  }
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  row.append(bubble);
  messagesNode.append(row);
  document.querySelector('#chat').scrollTop = document.querySelector('#chat').scrollHeight;
  return row;
}

function renderMessages() {
  const conversation = activeConversation();
  messagesNode.replaceChildren();
  conversation.messages.forEach((message) => addMessage(message.role, message.content));
  welcome.hidden = conversation.messages.length > 0;
  activeTitle.textContent = conversation.messages.length ? titleFor(conversation) : 'New conversation';
  document.querySelector('#chat').scrollTop = document.querySelector('#chat').scrollHeight;
}

function renderConversationList() {
  conversationList.replaceChildren();
  conversations
    .filter((item) => item.messages.length > 0)
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .forEach((conversation) => {
      const row = document.createElement('div');
      row.className = `conversation-row${conversation.id === activeId ? ' active' : ''}`;
      const dot = document.createElement('span');
      dot.className = 'conversation-dot';
      const label = document.createElement('span');
      label.className = 'conversation-title';
      label.textContent = titleFor(conversation);
      const select = document.createElement('button');
      select.type = 'button'; select.className = 'conversation';
      select.append(dot, label);
      select.addEventListener('click', () => selectConversation(conversation.id));
      const remove = document.createElement('button');
      remove.type = 'button'; remove.className = 'delete-conversation';
      remove.textContent = '×'; remove.title = 'Delete chat';
      remove.setAttribute('aria-label', `Delete chat: ${titleFor(conversation)}`);
      remove.addEventListener('click', (event) => { event.stopPropagation(); deleteConversation(conversation.id); });
      row.append(select, remove);
      conversationList.append(row);
    });
  const empty = !conversations.some((item) => item.messages.length > 0);
  if (empty) {
    const hint = document.createElement('p');
    hint.className = 'empty-list-hint';
    hint.textContent = 'Your chats will show up here.';
    conversationList.append(hint);
  }
}

function selectConversation(id) {
  activeId = id;
  saveState();
  renderConversationList();
  renderMessages();
  sidebar.classList.remove('open');
}

async function submitMessage(text) {
  const clean = text.trim();
  if (!clean || sending) return;
  const conversation = activeConversation();
  conversation.messages.push({ role: 'user', content: clean });
  conversation.title = titleFor(conversation);
  conversation.updatedAt = Date.now();
  const requestId = conversation.id;
  const requestEngine = selectedEngine;
  saveState();
  renderConversationList();
  renderMessages();
  input.value = '';
  input.style.height = 'auto';
  sending = true;
  input.disabled = true;
  sendButton.disabled = true;
  const typing = requestId === activeId ? addMessage('assistant', 'Thinking', 'typing') : null;

  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: conversation.messages.slice(-12), engine: requestEngine })
    });
    let answer = '';
    if (response.headers.get('Content-Type')?.includes('application/x-ndjson')) {
      if (!response.ok || !response.body) throw new Error('Nomi could not start the reply stream.');
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      const bubble = typing?.querySelector('.bubble');
      let pending = '';
      let finished = false;
      const consumeLine = (line) => {
        if (!line.trim()) return;
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        if (typeof event.token === 'string') {
          answer += event.token;
          if (bubble) {
            bubble.textContent = answer;
            document.querySelector('#chat').scrollTop = document.querySelector('#chat').scrollHeight;
          }
        }
        if (event.done) finished = true;
      };
      while (true) {
        const { value, done } = await reader.read();
        pending += decoder.decode(value || new Uint8Array(), { stream: !done });
        const lines = pending.split('\n');
        pending = lines.pop() || '';
        lines.forEach(consumeLine);
        if (done) break;
      }
      if (pending.trim()) consumeLine(pending);
      if (!finished) throw new Error(answer ? "Nomi's reply was interrupted. Try again." : 'Nomi ended the reply before sending any text. Try again.');
    } else {
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Nomi could not reply.');
      answer = result.reply || '';
    }
    answer = answer || 'Hmm, I got stuck there. Want to try saying it another way?';
    conversation.messages.push({ role: 'assistant', content: answer });
    conversation.updatedAt = Date.now();
    saveState();
    if (requestId === activeId) {
      typing?.remove();
      renderMessages();
      renderConversationList();
    }
  } catch (error) {
    conversation.messages.pop();
    saveState();
    if (requestId === activeId) {
      typing?.remove();
      renderMessages();
      input.value = clean;
      input.style.height = 'auto';
      input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
      sendButton.disabled = false;
      const message = error instanceof TypeError
        ? 'Could not reach Nomi. Check that the local app is still running.'
        : (error.message || 'Nomi could not reply just now.');
      showNotice(message);
    }
  } finally {
    sending = false;
    input.disabled = false;
    sendButton.disabled = !input.value.trim();
    if (requestId === activeId) input.focus();
  }
}

function startNewConversation() {
  makeConversation();
  saveState();
  renderConversationList();
  renderMessages();
  sidebar.classList.remove('open');
  input.focus();
}

function clearSavedConversations() {
  const hasChats = conversations.some((item) => item.messages.length > 0);
  if (hasChats && !window.confirm(account ? 'Delete all chats saved to this local account?' : 'Clear all guest chats from this tab?')) return;
  conversations = [];
  makeConversation();
  try {
    sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    showNotice('This browser would not clear its saved chat storage.');
  }
  renderConversationList();
  renderMessages();
  if (account) saveState();
  showNotice(account ? 'All chats deleted from this account.' : 'Guest chats cleared.');
}

function deleteConversation(id) {
  if (!window.confirm('Delete this chat? This cannot be undone.')) return;
  conversations = conversations.filter((item) => item.id !== id);
  if (activeId === id) makeConversation();
  saveState(); renderConversationList(); renderMessages();
  showNotice('Chat deleted.');
}

async function restoreAccount() {
  try {
    const response = await fetch('/api/account');
    const status = await response.json();
    if (!status.loggedIn) { loadState(); return; }
    const saved = await fetch('/api/conversations');
    const result = await saved.json();
    if (!saved.ok) throw new Error(result.error || 'Could not load saved chats.');
    account = status.username;
    accountIsDeveloper = Boolean(status.isDeveloper);
    if (accountIsDeveloper) {
      const privateSettings = await fetch('/api/developer/note');
      const settings = await privateSettings.json();
      if (!privateSettings.ok) throw new Error(settings.error || 'Could not load creator notes.');
      document.querySelector('#developer-note').value = settings.note || '';
    }
    conversations = result.conversations || [];
    activeId = conversations[0]?.id || null;
    if (!activeId) makeConversation();
    updateAccountUI();
  } catch (error) {
    loadState(); showNotice(error.message || 'Could not check for a local account.');
  }
  renderConversationList(); renderMessages();
}

function updateAccountUI() {
  const signed = Boolean(account);
  document.querySelector('#account-name').textContent = signed ? account : 'Guest space';
  document.querySelector('#account-caption').textContent = signed ? 'Chats saved on this computer' : 'Chats clear when this tab closes';
  document.querySelector('#account-avatar').textContent = signed ? account[0].toUpperCase() : '?';
  document.querySelector('#storage-note').textContent = signed
    ? 'Your chats are saved on this computer. Nomi is not hosted online yet.'
    : 'Guest chats last only until you close this tab. Create an account to save chats on this computer.';
  document.querySelector('#clear-chats').title = signed ? 'Delete all chats saved to this local account' : 'Clear guest chats from this tab';
  document.querySelector('#account-auth-view').hidden = signed;
  document.querySelector('#account-signed-view').hidden = !signed;
  document.querySelector('#creator-claim').hidden = !signed || accountIsDeveloper;
  document.querySelector('#developer-tools').hidden = !signed || !accountIsDeveloper;
  document.querySelector('#signed-in-as').textContent = `Signed in as ${account}. Your chats are stored on this computer.`;
}

function updateEngineUI() {
  const useOwnModel = selectedEngine === 'nomi';
  const modelName = modelLabel.dataset.model || 'QWEN';
  modelLabel.textContent = useOwnModel ? 'YOUR MODEL · EXPERIMENTAL' : `OLLAMA · ${modelName}`;
  engineToggle.textContent = useOwnModel ? 'Use Qwen' : 'Try Nomi model';
  engineToggle.title = useOwnModel ? 'Switch to Qwen through Ollama for stronger replies' : 'Switch to Nomi’s own experimental model';
  engineToggle.disabled = !availableEngines[useOwnModel ? 'ollama' : 'nomi'];
  document.querySelector('.composer-hint').textContent = useOwnModel
    ? 'Running Nomi’s own small model, trained from this project.'
    : 'Running Qwen through Ollama on this computer.';
}

let accountMode = 'login';
function setAccountMode(mode) {
  accountMode = mode;
  document.querySelectorAll('.account-tab').forEach((tab) => tab.classList.toggle('active', tab.dataset.mode === mode));
  const create = mode === 'register';
  document.querySelector('#account-submit').textContent = create ? 'Create account' : 'Sign in';
  document.querySelector('#account-title').textContent = create ? 'Make a local account' : 'Welcome back';
  document.querySelector('#account-password').autocomplete = create ? 'new-password' : 'current-password';
  document.querySelector('#account-help').textContent = create
    ? 'Use 10 or more characters. Keep it somewhere safe; this prototype has no password reset.'
    : 'Use the password you chose for this computer.';
  document.querySelector('#account-error').hidden = true;
}

input.addEventListener('input', () => {
  sendButton.disabled = sending || !input.value.trim();
  input.style.height = 'auto';
  input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
});
input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    if (!sendButton.disabled) submitMessage(input.value);
  }
});
form.addEventListener('submit', (event) => {
  event.preventDefault();
  submitMessage(input.value);
});
document.querySelectorAll('[data-prompt]').forEach((button) => {
  button.addEventListener('click', () => submitMessage(button.dataset.prompt));
});
document.querySelector('#new-chat').addEventListener('click', startNewConversation);
document.querySelector('#clear-chats').addEventListener('click', clearSavedConversations);
engineToggle.addEventListener('click', () => {
  selectedEngine = selectedEngine === 'nomi' ? 'ollama' : 'nomi';
  sessionStorage.setItem('nomi-engine', selectedEngine);
  updateEngineUI();
  showNotice(selectedEngine === 'nomi'
    ? 'Nomi is using its own experimental model now. Replies may be rough while we train it further.'
    : 'Nomi is using Qwen through Ollama for more capable replies.');
});
fetch('/api/health')
  .then((response) => response.json())
  .then((status) => {
    if (status.ok) {
      if (!sessionStorage.getItem('nomi-engine') && status.defaultEngine) selectedEngine = status.defaultEngine;
      availableEngines.nomi = Boolean(status.nativeAvailable);
      availableEngines.ollama = Boolean(status.model);
      modelLabel.dataset.model = status.model || 'QWEN';
      updateEngineUI();
    }
  })
  .catch(() => { modelLabel.textContent = selectedEngine === 'nomi' ? 'YOUR MODEL · EXPERIMENTAL' : 'LOCAL AI'; });
const menuToggle = document.querySelector('#menu-toggle');
menuToggle.addEventListener('click', () => {
  const open = sidebar.classList.toggle('open');
  menuToggle.setAttribute('aria-expanded', String(open));
  menuToggle.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
});
document.addEventListener('pointerdown', (event) => {
  if (sidebar.classList.contains('open') && !sidebar.contains(event.target) && !menuToggle.contains(event.target)) {
    sidebar.classList.remove('open');
    menuToggle.setAttribute('aria-expanded', 'false');
    menuToggle.setAttribute('aria-label', 'Open menu');
  }
});
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') {
    sidebar.classList.remove('open');
    menuToggle.setAttribute('aria-expanded', 'false');
    menuToggle.setAttribute('aria-label', 'Open menu');
  }
});

document.querySelector('#account-button').addEventListener('click', () => {
  document.querySelector('#account-dialog').hidden = false;
  document.querySelector('#account-error').hidden = true;
  document.querySelector('#account-auth-view').hidden = Boolean(account);
  document.querySelector('#account-signed-view').hidden = !account;
  document.querySelector('#account-password').value = '';
  document.querySelector('#account-dialog').querySelector(account ? '#account-logout' : '#account-username').focus();
});
document.querySelector('#account-close').addEventListener('click', () => { document.querySelector('#account-dialog').hidden = true; });
document.querySelector('#account-dialog').addEventListener('click', (event) => {
  if (event.target.id === 'account-dialog') event.currentTarget.hidden = true;
});
document.querySelectorAll('.account-tab').forEach((tab) => tab.addEventListener('click', () => setAccountMode(tab.dataset.mode)));
document.querySelector('#account-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const errorNode = document.querySelector('#account-error');
  const submit = document.querySelector('#account-submit');
  errorNode.hidden = true; submit.disabled = true;
  try {
    const response = await fetch(`/api/${accountMode === 'register' ? 'register' : 'login'}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: document.querySelector('#account-username').value, password: document.querySelector('#account-password').value })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Could not sign in.');
    account = result.username;
    accountIsDeveloper = Boolean(result.isDeveloper);
    sessionStorage.removeItem(STORAGE_KEY);
    if (accountIsDeveloper) {
      const privateSettings = await fetch('/api/developer/note');
      const settings = await privateSettings.json();
      if (!privateSettings.ok) throw new Error(settings.error || 'Could not load creator notes.');
      document.querySelector('#developer-note').value = settings.note || '';
    }
    const loaded = await fetch('/api/conversations');
    const saved = await loaded.json();
    if (!loaded.ok) throw new Error(saved.error || 'Account opened, but chats could not be loaded.');
    conversations = saved.conversations || [];
    activeId = conversations[0]?.id || null;
    if (!activeId) makeConversation();
    updateAccountUI(); renderConversationList(); renderMessages();
    document.querySelector('#account-dialog').hidden = true;
    showNotice(`Signed in as ${account}. Guest chats were cleared and were not copied to the account.`);
  } catch (error) {
    errorNode.textContent = error.message || 'Could not connect to Nomi.'; errorNode.hidden = false;
  } finally { submit.disabled = false; }
});
document.querySelector('#account-logout').addEventListener('click', async () => {
  window.clearTimeout(saveTimer);
  try { await fetch('/api/logout', { method: 'POST' }); } catch { /* The local session will expire if Nomi is offline. */ }
  account = null; accountIsDeveloper = false; conversations = []; activeId = null; makeConversation();
  document.querySelector('#developer-note').value = '';
  updateAccountUI(); renderConversationList(); renderMessages();
  document.querySelector('#account-dialog').hidden = true;
  showNotice('Signed out. Guest chats will clear when this tab closes.');
});
document.querySelector('#creator-claim-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = document.querySelector('#creator-claim-button');
  const error = document.querySelector('#creator-error');
  button.disabled = true; error.hidden = true;
  try {
    const response = await fetch('/api/developer/claim', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ creatorKey: document.querySelector('#creator-key').value.trim() })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Could not unlock creator access.');
    accountIsDeveloper = true;
    document.querySelector('#creator-key').value = '';
    const privateSettings = await fetch('/api/developer/note');
    const settings = await privateSettings.json();
    if (!privateSettings.ok) throw new Error(settings.error || 'Creator access unlocked, but notes could not be loaded.');
    document.querySelector('#developer-note').value = settings.note || '';
    updateAccountUI();
    showNotice('Creator mode is unlocked for this account.');
  } catch (errorValue) {
    error.textContent = errorValue.message || 'Could not unlock creator access.'; error.hidden = false;
  } finally { button.disabled = false; }
});
document.querySelector('#developer-save').addEventListener('click', async () => {
  const status = document.querySelector('#developer-status');
  status.textContent = 'Saving…';
  try {
    const response = await fetch('/api/developer/note', {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ note: document.querySelector('#developer-note').value })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Could not save notes.');
    status.textContent = 'Saved privately for creator chats.';
  } catch (error) { status.textContent = error.message || 'Could not save notes.'; }
});
updateAccountUI();
updateEngineUI();
restoreAccount().then(() => { renderConversationList(); renderMessages(); });
