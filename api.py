"""
FastAPI web server for the D&D 5e Rules Engine.

Exposes a single POST /query endpoint and serves a simple chat UI at /.
Conversation history is maintained per session via a cookie.
"""

import os
import uuid
from pathlib import Path

import anthropic
from fastapi import FastAPI, Cookie, Request, Response
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from src.rag.vectorstore import VectorStore
from src.engine.query_engine import QueryEngine

CHROMA_DIR = os.environ.get("CHROMA_DIR", "data/chroma_52")

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="D&D 5e Rules Engine")
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    lambda req, exc: JSONResponse(
        status_code=429,
        content={"answer": "You've sent a lot of questions! Please wait a while before asking more.", "cost_usd": 0.0},
    ),
)

# One VectorStore shared across all sessions
_store = VectorStore(persist_dir=CHROMA_DIR)

# In-memory session store: session_id -> QueryEngine
_sessions: dict[str, QueryEngine] = {}


def _get_engine(session_id: str) -> QueryEngine:
    if session_id not in _sessions:
        _sessions[session_id] = QueryEngine(_store)
    return _sessions[session_id]


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    cost_usd: float
    sources: list[str] = []


@app.post("/query", response_model=QueryResponse)
@limiter.limit("20/hour")
def query(
    request: Request,
    req: QueryRequest,
    response: Response,
    session_id: str | None = Cookie(default=None),
):
    if not session_id:
        session_id = str(uuid.uuid4())
        response.set_cookie("session_id", session_id, max_age=3600)

    engine = _get_engine(session_id)
    try:
        result = engine.query(req.question)
    except anthropic.RateLimitError:
        return JSONResponse(
            status_code=503,
            content={"answer": "The service is temporarily unavailable due to high demand. Please try again in a moment.", "cost_usd": 0.0},
        )
    except anthropic.APIStatusError as e:
        if e.status_code == 529:  # overloaded
            return JSONResponse(
                status_code=503,
                content={"answer": "The service is temporarily unavailable. Please try again in a moment.", "cost_usd": 0.0},
            )
        if e.status_code in (400, 402):  # billing / credits exhausted
            return JSONResponse(
                status_code=503,
                content={"answer": "The service is temporarily unavailable (billing issue). Please try again later.", "cost_usd": 0.0},
            )
        raise
    return QueryResponse(answer=result.answer, cost_usd=result.total_cost_usd, sources=result.sources)


@app.post("/reset")
def reset(session_id: str | None = Cookie(default=None)):
    if session_id and session_id in _sessions:
        _sessions[session_id].reset_conversation()
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(_CHAT_HTML)


_CHAT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>D&D 5e Rules Engine</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/9.1.6/marked.min.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: Georgia, serif;
    background: #1a1510;
    color: #e8dcc8;
    height: 100dvh;
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  header {
    width: 100%;
    max-width: 760px;
    padding: 1.2rem 1rem 0.6rem;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }
  h1 { font-size: 1.3rem; color: #c9a84c; letter-spacing: 0.03em; }
  footer {
    width: 100%;
    max-width: 760px;
    padding: 0.4rem 1rem 0.8rem;
    text-align: center;
    font-size: 0.72rem;
    color: #a09070;
  }
  footer a { color: #a09070; text-decoration: underline; }
  footer a:hover { color: #c9a84c; }
  #reset-btn {
    font-size: 0.75rem;
    color: #a09070;
    background: none;
    border: 1px solid #5a5040;
    border-radius: 4px;
    padding: 0.25rem 0.6rem;
    cursor: pointer;
  }
  #reset-btn:hover { color: #c9a84c; border-color: #c9a84c; }
  #reset-btn:focus-visible { outline: 2px solid #c9a84c; outline-offset: 2px; }
  #chat {
    flex: 1;
    width: 100%;
    max-width: 760px;
    overflow-y: auto;
    padding: 1rem;
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }
  .msg { display: flex; flex-direction: column; gap: 0.25rem; max-width: 90%; }
  .msg.user { align-self: flex-end; align-items: flex-end; }
  .msg.assistant { align-self: flex-start; }
  .bubble {
    padding: 0.65rem 0.9rem;
    border-radius: 10px;
    line-height: 1.6;
    white-space: pre-wrap;
    font-size: 0.95rem;
  }
  .user .bubble { background: #2e2515; border: 1px solid #4a3a20; color: #e8dcc8; }
  .assistant .bubble { background: #22190e; border: 1px solid #3a3020; color: #e8dcc8; }
  .meta { font-size: 0.7rem; color: #a09070; padding: 0 0.2rem; }
  .sources { margin-top: 0.3rem; }
  .sources-toggle { background: none; border: none; color: #a09070; font-size: 0.7rem; cursor: pointer; padding: 0 0.2rem; }
  .sources-toggle:hover { color: #c9a84c; }
  .sources-list { margin: 0.2rem 0 0 0.6rem; padding: 0; list-style: none; }
  .sources-list li { font-size: 0.65rem; color: #806a50; font-family: monospace; line-height: 1.6; }
  .hidden { display: none; }
  .copy-btn {
    font-size: 0.7rem;
    color: #a09070;
    background: none;
    border: 1px solid #3a3020;
    border-radius: 4px;
    padding: 0.15rem 0.5rem;
    cursor: pointer;
    margin-top: 0.15rem;
    align-self: flex-start;
  }
  .copy-btn:hover { color: #c9a84c; border-color: #c9a84c; }
  .copy-btn:focus-visible { outline: 2px solid #c9a84c; outline-offset: 2px; }
  #input-row {
    width: 100%;
    max-width: 760px;
    padding: 0.75rem 1rem 1.2rem;
    display: flex;
    gap: 0.5rem;
  }
  #question {
    flex: 1;
    background: #22190e;
    border: 1px solid #3a3020;
    border-radius: 8px;
    color: #e8dcc8;
    font-family: inherit;
    font-size: 0.95rem;
    padding: 0.6rem 0.8rem;
    resize: none;
    min-height: 44px;
    max-height: 160px;
  }
  #question:focus { outline: none; border-color: #c9a84c; }
  #send-btn {
    background: #c9a84c;
    color: #1a1510;
    border: none;
    border-radius: 8px;
    padding: 0 1.1rem;
    font-size: 1rem;
    cursor: pointer;
    font-weight: bold;
    align-self: flex-end;
    height: 44px;
  }
  #send-btn:disabled { opacity: 0.4; cursor: default; }
  #send-btn:not(:disabled):hover { background: #e0bf6a; }
  #send-btn:focus-visible { outline: 2px solid #e8dcc8; outline-offset: 2px; }
  .thinking { color: #a09070; font-style: italic; font-size: 0.9rem; padding: 0.4rem 0; }
  .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; border: 0; }
  .bubble p { margin: 0 0 0.6em; }
  .bubble p:last-child { margin-bottom: 0; }
  .bubble ul, .bubble ol { margin: 0.3em 0 0.6em 1.4em; }
  .bubble li { margin-bottom: 0.2em; }
  .bubble strong { color: #e8dcc8; font-weight: bold; }
  .bubble em { font-style: italic; }
  .bubble code { font-family: monospace; background: #2e2515; padding: 0.1em 0.3em; border-radius: 3px; font-size: 0.9em; }
  .bubble pre { background: #2e2515; padding: 0.6em 0.8em; border-radius: 6px; overflow-x: auto; margin: 0.4em 0; }
  .bubble pre code { background: none; padding: 0; }
  .bubble hr { border: none; border-top: 1px solid #3a3020; margin: 0.6em 0; }
  .bubble h1, .bubble h2, .bubble h3 { color: #c9a84c; margin: 0.6em 0 0.3em; font-size: 1em; font-weight: bold; }
  .bubble table { border-collapse: collapse; margin: 0.4em 0; font-size: 0.9em; }
  .bubble th, .bubble td { border: 1px solid #3a3020; padding: 0.3em 0.6em; }
  .bubble th { background: #2e2515; color: #c9a84c; }
</style>
</head>
<body>
<header>
  <h1>⚔ D&D 5e Rules Engine</h1>
  <button id="reset-btn" onclick="resetConversation()">New conversation</button>
</header>
<div id="chat" role="log" aria-live="polite" aria-label="Conversation">
  <div class="msg assistant">
    <div class="bubble">Ask me anything about D&amp;D 5e rules — spells, monsters, conditions, class features, or general mechanics. I'll answer from the System Reference Document.</div>
  </div>
</div>
<div id="input-row">
  <label for="question" class="sr-only">Ask a rules question</label>
  <textarea id="question" placeholder="Ask a rules question…" rows="1" oninput="autoResize(this)" aria-label="Ask a rules question"></textarea>
  <button id="send-btn" onclick="sendQuery()" aria-label="Submit question">Ask</button>
</div>
<footer>Comments, bugs, or feature requests? <a href="mailto:lerlatrw0@mozmail.com">lerlatrw0@mozmail.com</a></footer>
<script>
const chat = document.getElementById('chat');
const questionEl = document.getElementById('question');
const sendBtn = document.getElementById('send-btn');

questionEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendQuery(); }
});

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 160) + 'px';
}

marked.setOptions({ breaks: true, gfm: true });

function addMessage(role, text, meta, sources) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  if (role === 'assistant') {
    bubble.innerHTML = marked.parse(text);
  } else {
    bubble.textContent = text;
  }
  div.appendChild(bubble);
  if (sources && sources.length > 0) {
    const srcDiv = document.createElement('div');
    srcDiv.className = 'sources';
    const toggle = document.createElement('button');
    toggle.className = 'sources-toggle';
    toggle.textContent = `Sources (${sources.length})`;
    const list = document.createElement('ul');
    list.className = 'sources-list hidden';
    sources.forEach(s => {
      const li = document.createElement('li');
      li.textContent = s;
      list.appendChild(li);
    });
    toggle.onclick = () => {
      list.classList.toggle('hidden');
      toggle.textContent = list.classList.contains('hidden')
        ? `Sources (${sources.length})`
        : `Sources (${sources.length}) ▲`;
    };
    srcDiv.appendChild(toggle);
    srcDiv.appendChild(list);
    div.appendChild(srcDiv);
  }
  if (meta) {
    const m = document.createElement('div');
    m.className = 'meta';
    m.textContent = meta;
    div.appendChild(m);
  }
  if (role === 'assistant') {
    const copyBtn = document.createElement('button');
    copyBtn.className = 'copy-btn';
    copyBtn.textContent = 'Copy';
    copyBtn.setAttribute('aria-label', 'Copy answer to clipboard');
    copyBtn.onclick = () => {
      navigator.clipboard.writeText(bubble.innerText).then(() => {
        copyBtn.textContent = 'Copied';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1500);
      });
    };
    div.appendChild(copyBtn);
  }
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

async function sendQuery() {
  const q = questionEl.value.trim();
  if (!q) return;
  questionEl.value = '';
  questionEl.style.height = 'auto';
  sendBtn.disabled = true;

  addMessage('user', q);

  const thinking = document.createElement('div');
  thinking.className = 'thinking';
  thinking.textContent = 'Consulting the SRD…';
  chat.appendChild(thinking);
  chat.scrollTop = chat.scrollHeight;

  const start = Date.now();
  const timer = setInterval(() => {
    const s = Math.floor((Date.now() - start) / 1000);
    thinking.textContent = `Consulting the SRD… (${s}s)`;
  }, 1000);

  try {
    const res = await fetch('/query', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: q}),
      credentials: 'include',
    });
    const data = await res.json();
    clearInterval(timer);
    thinking.remove();
    const elapsed = ((Date.now() - start) / 1000).toFixed(1);
    addMessage('assistant', data.answer || 'No response received. Please try again.', `${elapsed}s`, data.sources || []);
  } catch (err) {
    clearInterval(timer);
    thinking.remove();
    addMessage('assistant', 'Error: ' + err.message);
  }
  sendBtn.disabled = false;
  questionEl.focus();
}

function resetConversation() {
  fetch('/reset', {method: 'POST', credentials: 'include'});
  chat.innerHTML = '<div class="msg assistant"><div class="bubble">Conversation reset. Ask me anything about D&amp;D 5e rules.</div></div>';
}
</script>
</body>
</html>
"""
