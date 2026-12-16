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


class LookupRequest(BaseModel):
    query: str
    category: str = "any"
    filter_term: str = ""  # prefer passages whose section contains this term


@app.post("/builder/lookup")
@limiter.limit("60/hour")
def builder_lookup(request: Request, req: LookupRequest):
    """Lightweight RAG lookup for the character builder — no LLM, just passages."""
    n = 8 if req.filter_term else 3
    hits = _store.query(req.query, n_results=n, category_filter=None if req.category == "any" else req.category)
    term = req.filter_term.lower()
    if term:
        matched = [h for h in hits if term in h["metadata"].get("section", "").lower()]
        hits = matched[:2] if matched else hits[:2]
    else:
        hits = hits[:3]
    passages = [
        {"section": h["metadata"].get("section", "SRD"), "text": h["text"][:600]}
        for h in hits
    ]
    return {"passages": passages}


@app.get("/builder", response_class=HTMLResponse)
def builder():
    return HTMLResponse(_BUILDER_HTML)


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
  <a href="/builder" style="font-size:0.8rem;color:#a09070;text-decoration:none;margin-left:0.5rem" onmouseover="this.style.color='#c9a84c'" onmouseout="this.style.color='#a09070'">Character Builder →</a>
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

_BUILDER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Character Builder — D&D 5e SRD</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/9.1.6/marked.min.js"></script>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: Georgia, serif; background: #1a1510; color: #e8dcc8; min-height: 100dvh; display: flex; flex-direction: column; align-items: center; }
header { width: 100%; max-width: 820px; padding: 1.2rem 1rem 0.6rem; display: flex; align-items: baseline; gap: 1rem; border-bottom: 1px solid #3a3020; }
header h1 { font-size: 1.3rem; color: #c9a84c; letter-spacing: 0.03em; }
header a { font-size: 0.8rem; color: #a09070; text-decoration: none; }
header a:hover { color: #c9a84c; }
main { width: 100%; max-width: 820px; padding: 1.5rem 1rem 2rem; flex: 1; }

/* Progress bar */
.progress { display: flex; gap: 0.25rem; margin-bottom: 0.5rem; }
.step-dot { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 0.3rem; cursor: pointer; padding-bottom: 0.3rem; }
.step-dot-bar { width: 100%; height: 4px; border-radius: 2px; background: #3a3020; transition: background 0.2s; }
.step-dot.done .step-dot-bar { background: #c9a84c; }
.step-dot.active .step-dot-bar { background: #e8c060; }
.step-dot:hover .step-dot-bar { background: #b08030; }
.step-dot-label { font-size: 0.6rem; color: #806a50; text-transform: uppercase; letter-spacing: 0.05em; white-space: nowrap; transition: color 0.2s; }
.step-dot.active .step-dot-label { color: #e8c060; }
.step-dot.done .step-dot-label { color: #a09070; }
.step-dot:hover .step-dot-label { color: #c9a84c; }

/* Step titles */
.step-label { font-size: 0.75rem; color: #a09070; margin-bottom: 1.2rem; text-transform: uppercase; letter-spacing: 0.08em; }

/* Form elements */
.field { margin-bottom: 1.2rem; }
.field label { display: block; font-size: 0.85rem; color: #c9a84c; margin-bottom: 0.4rem; }
.field input, .field select, .field textarea {
  width: 100%; background: #2e2515; border: 1px solid #4a3a20; color: #e8dcc8;
  padding: 0.5rem 0.7rem; border-radius: 4px; font-family: Georgia, serif; font-size: 0.95rem;
}
.field input:focus, .field select:focus, .field textarea:focus { outline: none; border-color: #c9a84c; }
.field textarea { resize: vertical; min-height: 60px; }
.field .hint { font-size: 0.72rem; color: #806a50; margin-top: 0.3rem; }

/* Ability scores grid */
.ability-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem; }
.ability-cell { background: #2e2515; border: 1px solid #4a3a20; border-radius: 6px; padding: 0.6rem; text-align: center; }
.ability-cell label { font-size: 0.75rem; color: #c9a84c; display: block; margin-bottom: 0.3rem; }
.ability-cell input { width: 100%; background: none; border: none; border-bottom: 1px solid #4a3a20; color: #e8dcc8; font-size: 1.3rem; font-family: Georgia, serif; text-align: center; }
.ability-cell input:focus { outline: none; border-color: #c9a84c; }
.ability-cell .mod { font-size: 0.75rem; color: #a09070; margin-top: 0.2rem; }

/* Placeholder badge */
.placeholder-badge { display: inline-block; background: #3a2e10; border: 1px dashed #c9a84c; color: #c9a84c; font-size: 0.7rem; padding: 0.1rem 0.4rem; border-radius: 3px; margin-left: 0.4rem; vertical-align: middle; }

/* Info panel */
.info-panel { background: #22190e; border: 1px solid #3a3020; border-radius: 6px; padding: 0.9rem 1rem; margin-top: 0.8rem; font-size: 0.82rem; line-height: 1.6; color: #c8b898; }
.info-panel .info-title { font-size: 0.72rem; color: #806a50; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.4rem; }
.info-panel.loading { color: #806a50; }
.skill-picker { display: grid; grid-template-columns: 1fr 1fr; gap: 0.15rem 1rem; margin-top: 0.4rem; }
.skill-check { display: flex; align-items: center; gap: 0.4rem; font-size: 0.82rem; color: #c8b898; cursor: pointer; padding: 0.1rem 0; }
.skill-check input { accent-color: #c9a84c; cursor: pointer; }
.gen-tab { background: #2a2010; border: 1px solid #3a3020; color: #a09070; padding: 0.35rem 0.8rem; border-radius: 4px; cursor: pointer; font-size: 0.8rem; transition: all 0.2s; }
.gen-tab:hover { border-color: #c9a84c; color: #c9a84c; }
.gen-tab.active { background: #3a2c10; border-color: #c9a84c; color: #e8c060; }
.std-pool { display: flex; gap: 0.5rem; margin-bottom: 0.8rem; flex-wrap: wrap; }
.std-chip { background: #3a2c10; border: 1px solid #c9a84c; color: #e8c060; padding: 0.2rem 0.6rem; border-radius: 4px; font-weight: bold; font-size: 0.9rem; }
.std-chip.used { background: #22190e; border-color: #3a3020; color: #806a50; text-decoration: line-through; }
.pb-btn { background: #2a2010; border: 1px solid #3a3020; color: #c9a84c; width: 1.6rem; height: 1.6rem; border-radius: 3px; cursor: pointer; font-size: 1rem; line-height: 1; display: flex; align-items: center; justify-content: center; }
.pb-btn:hover:not(:disabled) { border-color: #c9a84c; background: #3a2c10; }
.pb-btn:disabled { opacity: 0.35; cursor: default; }
.btn-secondary { background: #2a2010; border: 1px solid #c9a84c; color: #c9a84c; padding: 0.4rem 1rem; border-radius: 4px; cursor: pointer; font-size: 0.9rem; }
.btn-secondary:hover { background: #3a2c10; }
.prof-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 0.5rem 1.5rem; font-size: 0.82rem; margin-bottom: 0.4rem; }
.prof-label { font-size: 0.7rem; color: #806a50; text-transform: uppercase; letter-spacing: 0.06em; }
.prof-val { color: #c8b898; }
.info-panel p { margin: 0.3em 0; }
.info-panel strong { color: #e8dcc8; }
.info-panel em { font-style: italic; }
.info-panel ul, .info-panel ol { margin: 0.3em 0 0.3em 1.4em; }
.info-panel li { margin-bottom: 0.15em; }
.info-panel h4, .info-panel h5, .info-panel h6 { font-size: 0.82rem; color: #c9a84c; margin: 0.5em 0 0.2em; }
.info-panel table { border-collapse: collapse; font-size: 0.78rem; margin: 0.4em 0; }
.info-panel th, .info-panel td { border: 1px solid #4a3a20; padding: 0.2em 0.5em; }
.info-panel th { background: #2e2515; color: #c9a84c; }

/* Sheet (final step) */
.sheet { background: #22190e; border: 1px solid #3a3020; border-radius: 8px; padding: 1.2rem; }
.sheet-name { font-size: 1.5rem; color: #c9a84c; margin-bottom: 0.4rem; }
.sheet-sub { font-size: 0.85rem; color: #a09070; margin-bottom: 1.2rem; }
.stat-row { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }
.stat-box { background: #2e2515; border: 1px solid #4a3a20; border-radius: 6px; padding: 0.5rem 0.8rem; text-align: center; min-width: 90px; }
.stat-box .stat-val { font-size: 1.3rem; color: #e8dcc8; }
.stat-box .stat-name { font-size: 0.65rem; color: #806a50; text-transform: uppercase; letter-spacing: 0.06em; }
.section-title { font-size: 0.75rem; color: #c9a84c; text-transform: uppercase; letter-spacing: 0.08em; margin: 1rem 0 0.5rem; border-bottom: 1px solid #3a3020; padding-bottom: 0.3rem; }
.trait-list { list-style: none; }
.trait-list li { font-size: 0.85rem; padding: 0.25rem 0; border-bottom: 1px solid #2e2515; color: #c8b898; }
.trait-list li:last-child { border-bottom: none; }

/* Buttons */
.btn-row { display: flex; gap: 0.8rem; margin-top: 1.5rem; justify-content: flex-end; }
button { font-family: Georgia, serif; cursor: pointer; }
.btn { background: #2e2515; border: 1px solid #4a3a20; color: #c9a84c; padding: 0.5rem 1.2rem; border-radius: 4px; font-size: 0.9rem; }
.btn:hover { background: #3a2e10; border-color: #c9a84c; }
.btn-primary { background: #3a2e10; border: 1px solid #c9a84c; color: #c9a84c; padding: 0.5rem 1.4rem; border-radius: 4px; font-size: 0.9rem; }
.btn-primary:hover { background: #4a3a18; }
.btn-sm { font-size: 0.75rem; padding: 0.3rem 0.8rem; }
</style>
</head>
<body>
<header>
  <h1>⚔ Character Builder</h1>
  <a href="/">← Rules Engine</a>
  <span style="flex:1"></span>
  <button class="btn btn-sm" onclick="clearCharacter()">New Character</button>
</header>
<main>
  <div class="progress" id="progress"></div>
  <div class="step-label" id="stepLabel"></div>
  <div id="stepContent"></div>
  <div class="btn-row">
    <button class="btn" id="btnBack" onclick="prevStep()">Back</button>
    <button class="btn-primary" id="btnNext" onclick="nextStep()">Next</button>
  </div>
</main>

<script>
// ── Data model ──────────────────────────────────────────────────────────────
const SRD_CLASSES = {
  Barbarian: { hit_die: 12, saves: ["STR","CON"], primary: "STR" },
  Bard:      { hit_die: 8,  saves: ["DEX","CHA"], primary: "CHA" },
  Cleric:    { hit_die: 8,  saves: ["WIS","CHA"], primary: "WIS" },
  Druid:     { hit_die: 8,  saves: ["INT","WIS"], primary: "WIS" },
  Fighter:   { hit_die: 10, saves: ["STR","CON"], primary: "STR" },
  Monk:      { hit_die: 8,  saves: ["STR","DEX"], primary: "DEX" },
  Paladin:   { hit_die: 10, saves: ["WIS","CHA"], primary: "CHA" },
  Ranger:    { hit_die: 10, saves: ["STR","DEX"], primary: "DEX" },
  Rogue:     { hit_die: 8,  saves: ["DEX","INT"], primary: "DEX" },
  Sorcerer:  { hit_die: 6,  saves: ["CON","CHA"], primary: "CHA" },
  Warlock:   { hit_die: 8,  saves: ["WIS","CHA"], primary: "CHA" },
  Wizard:    { hit_die: 6,  saves: ["INT","WIS"], primary: "INT" },
};

const SRD_SPECIES = ["Dragonborn","Dwarf","Elf","Gnome","Goliath","Halfling","Human","Orc","Tiefling"];
const SRD_BACKGROUNDS = ["Acolyte","Criminal","Sage","Soldier"];

const SPELL_SLOTS = {
  Bard:    [[2],[3,2],[4,3,2],[4,3,3,1],[4,3,3,2,1],[4,3,3,3,1,1],[4,3,3,3,2,1,1],[4,3,3,3,2,2,1,1],[4,3,3,3,2,2,1,1,1],[4,3,3,3,2,2,2,1,1],[4,3,3,3,3,2,2,1,1],[4,3,3,3,3,2,2,2,1],[4,3,3,3,3,2,2,2,1],[4,3,3,3,3,2,2,2,1,1],[4,3,3,3,3,2,2,2,1,1],[4,3,3,3,3,2,2,2,1,1],[4,3,3,3,3,2,2,2,1,1],[4,3,3,3,3,3,2,2,1,1],[4,3,3,3,3,3,2,2,2,1],[4,3,3,3,3,3,2,2,2,2]],
  Cleric:  null, // same as full caster below
  Druid:   null,
  Paladin: null, // half caster
  Ranger:  null,
  Sorcerer:null,
  Warlock: null, // pact slots, special
  Wizard:  null,
};
// Full caster slots (Cleric, Druid, Sorcerer, Wizard, Bard)
const FULL_CASTER_SLOTS = [[2],[3,2],[4,3,2],[4,3,3,1],[4,3,3,2,1],[4,3,3,3,1,1],[4,3,3,3,2,1,1],[4,3,3,3,2,2,1,1],[4,3,3,3,2,2,1,1,1],[4,3,3,3,2,2,2,1,1],[4,3,3,3,3,2,2,1,1],[4,3,3,3,3,2,2,2,1],[4,3,3,3,3,2,2,2,1],[4,3,3,3,3,2,2,2,1,1],[4,3,3,3,3,2,2,2,1,1],[4,3,3,3,3,2,2,2,1,1],[4,3,3,3,3,2,2,2,1,1],[4,3,3,3,3,3,2,2,1,1],[4,3,3,3,3,3,2,2,2,1],[4,3,3,3,3,3,2,2,2,2]];
const HALF_CASTER_SLOTS  = [[],[2],[3],[3,2],[4,2],[4,3],[4,3,2],[4,3,3],[4,3,3,1],[4,3,3,2],[4,3,3,2,1],[4,3,3,2,1],[4,3,3,2,1],[4,3,3,2,1],[4,3,3,2,1],[4,3,3,2,1],[4,3,3,2,1],[4,3,3,3,1],[4,3,3,3,2],[4,3,3,3,2]];
const WARLOCK_SLOTS = [[1,1],[2,1],[2,2],[2,2],[3,2],[3,2],[4,2],[4,2],[5,2],[5,2],[5,3],[5,3],[5,3],[5,3],[5,3],[5,3],[5,4],[5,4],[5,4],[5,4]];

const FULL_CASTERS  = new Set(["Bard","Cleric","Druid","Sorcerer","Wizard"]);
const HALF_CASTERS  = new Set(["Paladin","Ranger"]);

const PROF_BONUS = [2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,6,6,6,6];

// SRD 5.2.1 species traits (hardcoded — RAG data for some species has chunking errors)
const SPECIES_TRAITS = {
  Dragonborn: {
    size:"Medium", speed:"30 ft.",
    traits:[
      {name:"Draconic Ancestry", desc:"Choose a dragon type; determines your Breath Weapon damage type and Damage Resistance."},
      {name:"Breath Weapon", desc:"Replace one attack with a 15-ft Cone or 30-ft Line (5 ft wide). Each creature makes a Dex save (DC 8 + CON mod + PB) or takes 1d10 damage (your ancestry type); half on success. Damage increases: 2d10 at level 5, 3d10 at level 11, 4d10 at level 17."},
      {name:"Damage Resistance", desc:"Resistance to the damage type matching your Draconic Ancestry."},
      {name:"Darkvision", desc:"60 ft."},
      {name:"Draconic Flight", desc:"Starting at level 5: Bonus Action to sprout spectral wings for 10 minutes (once per Long Rest), gaining a Fly Speed equal to your Speed."},
    ]
  },
  Dwarf: {
    size:"Medium", speed:"30 ft.",
    traits:[
      {name:"Darkvision", desc:"120 ft."},
      {name:"Dwarven Resilience", desc:"Resistance to Poison damage; Advantage on saves to avoid or end the Poisoned condition."},
      {name:"Dwarven Toughness", desc:"HP maximum +1, and +1 again each time you gain a level."},
      {name:"Stonecunning", desc:"As a Bonus Action, gain Tremorsense 60 ft. for 10 minutes (PB uses per Long Rest)."},
    ]
  },
  Elf: {
    size:"Medium", speed:"30 ft.",
    traits:[
      {name:"Darkvision", desc:"60 ft."},
      {name:"Fey Ancestry", desc:"Advantage on saves to avoid or end the Charmed condition."},
      {name:"Keen Senses", desc:"Proficiency in Perception."},
      {name:"Trance", desc:"Don't need to sleep; 4-hour trance counts as a Long Rest."},
      {name:"Elven Lineage", desc:"Choose High Elf (Prestidigitation + Detect Magic/Misty Step/Fireball by level), Wood Elf (Druidcraft + Longstrider/Pass without Trace/Conjure Woodland Beings), or Drow (Dancing Lights + Faerie Fire/Darkness/Conjure Minor Elementals). INT, WIS, or CHA is your spellcasting ability."},
    ]
  },
  Gnome: {
    size:"Small", speed:"30 ft.",
    traits:[
      {name:"Darkvision", desc:"60 ft."},
      {name:"Gnomish Cunning", desc:"Advantage on INT, WIS, and CHA saving throws."},
      {name:"Gnomish Lineage", desc:"Choose Forest Gnome (Minor Illusion cantrip + Speak with Animals, Misty Step by level) or Rock Gnome (Mending & Prestidigitation cantrips + grant allies Advantage on INT checks once per Long Rest)."},
    ]
  },
  Goliath: {
    size:"Medium", speed:"35 ft.",
    traits:[
      {name:"Giant Ancestry", desc:"Choose one power (PB uses, regain on Long Rest): Cloud's Jaunt (teleport 30 ft as Bonus Action), Fire's Burn (+1d10 Fire on hit), Frost's Chill (+1d6 Cold on hit, reduce speed 10 ft), Hill's Tumble (knock Large or smaller creature Prone on hit), Stone's Endurance (Reaction: roll 1d12 + CON mod, reduce damage by that amount), Storm's Thunder (Reaction: 1d8 Thunder to attacker within 60 ft)."},
      {name:"Large Form", desc:"Starting at level 5: Bonus Action to become Large for 10 minutes (once per Long Rest). While Large: Advantage on Strength checks, Speed +10 ft."},
      {name:"Powerful Build", desc:"Advantage on checks to end the Grappled condition. Count as one size larger for carrying capacity."},
    ]
  },
  Halfling: {
    size:"Small", speed:"30 ft.",
    traits:[
      {name:"Brave", desc:"Advantage on saves to avoid or end the Frightened condition."},
      {name:"Halfling Nimbleness", desc:"Move through the space of any creature larger than you."},
      {name:"Luck", desc:"When you roll a 1 on the d20 of a D20 Test, reroll and use the new roll."},
      {name:"Naturally Stealthy", desc:"Can Hide when behind a creature that is at least one size larger."},
    ]
  },
  Human: {
    size:"Medium or Small", speed:"30 ft.",
    traits:[
      {name:"Resourceful", desc:"Gain Heroic Inspiration whenever you finish a Long Rest."},
      {name:"Skillful", desc:"Gain proficiency in one skill of your choice."},
      {name:"Versatile", desc:"Gain one Origin feat of your choice (Skilled recommended)."},
    ]
  },
  Orc: {
    size:"Medium", speed:"30 ft.",
    traits:[
      {name:"Adrenaline Rush", desc:"Take Dash as a Bonus Action; gain Temporary HP equal to your PB. PB uses per Short or Long Rest."},
      {name:"Darkvision", desc:"120 ft."},
      {name:"Relentless Endurance", desc:"When reduced to 0 HP but not killed outright, drop to 1 HP instead (once per Long Rest)."},
    ]
  },
  Tiefling: {
    size:"Medium or Small", speed:"30 ft.",
    traits:[
      {name:"Darkvision", desc:"60 ft."},
      {name:"Fiendish Legacy", desc:"Choose Abyssal (Poison resistance + Poison Spray/Ray of Sickness/Hold Person/Fly), Chthonic (Necrotic resistance + Chill Touch/False Life/Ray of Enfeeblement/Banishment), or Infernal (Fire resistance + Fire Bolt/Hellish Rebuke/Darkness/Fireball). CHA is your spellcasting ability."},
      {name:"Otherworldly Presence", desc:"Know the Thaumaturgy cantrip (CHA spellcasting ability)."},
    ]
  },
};

// SRD 5.2.1 class proficiencies
const CLASS_PROFS = {
  Barbarian: { armor:["Light","Medium","Shields"], weapons:["Simple","Martial"], tools:[] },
  Bard:      { armor:["Light"],                   weapons:["Simple"], tools:["3 Musical Instruments (your choice)"] },
  Cleric:    { armor:["Light","Medium","Shields"], weapons:["Simple"], tools:[] },
  Druid:     { armor:["Light","Shields"],          weapons:["Simple"], tools:["Herbalism Kit"] },
  Fighter:   { armor:["Light","Medium","Heavy","Shields"], weapons:["Simple","Martial"], tools:[] },
  Monk:      { armor:[],                           weapons:["Simple","Martial weapons with Light property"], tools:["Artisan's Tools or Musical Instrument (one choice)"] },
  Paladin:   { armor:["Light","Medium","Heavy","Shields"], weapons:["Simple","Martial"], tools:[] },
  Ranger:    { armor:["Light","Medium","Shields"], weapons:["Simple","Martial"], tools:[] },
  Rogue:     { armor:["Light"],                   weapons:["Simple","Martial weapons with Finesse or Light property"], tools:["Thieves' Tools"] },
  Sorcerer:  { armor:[],                           weapons:["Simple"], tools:[] },
  Warlock:   { armor:["Light"],                   weapons:["Simple"], tools:[] },
  Wizard:    { armor:[],                           weapons:["Simple"], tools:[] },
};

// SRD 5.2.1 background data
const BG_DATA = {
  Acolyte: { ab:["INT","WIS","CHA"], feat:"Magic Initiate (Cleric)", tools:["Calligrapher's Supplies"] },
  Criminal: { ab:["DEX","CON","INT"], feat:"Alert",                   tools:["Thieves' Tools"] },
  Sage:     { ab:["CON","INT","WIS"], feat:"Magic Initiate (Wizard)", tools:["Calligrapher's Supplies"] },
  Soldier:  { ab:["STR","DEX","CON"], feat:"Savage Attacker",         tools:["Gaming Set (your choice)"] },
};

function abilityMod(score) { return Math.floor((score - 10) / 2); }
function modStr(n) { return (n >= 0 ? "+" : "") + n; }

// ── Character state ──────────────────────────────────────────────────────────
const STEPS = ["Name & Basics","Species","Class","Ability Scores","Background","Equipment & Notes","Character Sheet"];
let current = 0;
let ch = loadCharacter();

const ELF_LINEAGES = [
  {name:"Drow",     l1:"Darkvision 120 ft + Dancing Lights cantrip", l3:"Faerie Fire",  l5:"Darkness"},
  {name:"High Elf", l1:"Prestidigitation cantrip (swap on Long Rest)", l3:"Detect Magic", l5:"Misty Step"},
  {name:"Wood Elf", l1:"Speed 35 ft + Druidcraft cantrip",           l3:"Longstrider",  l5:"Pass without Trace"},
];
const GOLIATH_ANCESTRIES = [
  {name:"Cloud's Jaunt (Cloud Giant)", desc:"Teleport 30 ft as Bonus Action."},
  {name:"Fire's Burn (Fire Giant)",    desc:"+1d10 Fire damage on a hit."},
  {name:"Frost's Chill (Frost Giant)", desc:"+1d6 Cold on a hit and reduce target speed by 10 ft."},
  {name:"Hill's Tumble (Hill Giant)",  desc:"Knock Large or smaller target Prone on a hit."},
  {name:"Stone's Endurance (Stone Giant)", desc:"Reaction: roll 1d12 + CON mod and reduce incoming damage by that amount."},
  {name:"Storm's Thunder (Storm Giant)", desc:"Reaction: deal 1d8 Thunder to an attacker within 60 ft."},
];
const GNOME_LINEAGES = [
  {name:"Forest Gnome", desc:"Minor Illusion cantrip + Speak with Animals (PB uses/Long Rest)."},
  {name:"Rock Gnome",   desc:"Mending & Prestidigitation cantrips + create Tiny clockwork devices."},
];
const TIEFLING_LEGACIES = [
  {name:"Abyssal", resist:"Poison", l1:"Poison Spray cantrip", l3:"Ray of Sickness", l5:"Hold Person"},
  {name:"Chthonic", resist:"Necrotic", l1:"Chill Touch cantrip", l3:"False Life", l5:"Ray of Enfeeblement"},
  {name:"Infernal", resist:"Fire",    l1:"Fire Bolt cantrip",   l3:"Hellish Rebuke", l5:"Darkness"},
];

const DRAGON_ANCESTRY = [
  {name:"Black",   damage:"Acid"},    {name:"Blue",    damage:"Lightning"},
  {name:"Brass",   damage:"Fire"},    {name:"Bronze",  damage:"Lightning"},
  {name:"Copper",  damage:"Acid"},    {name:"Gold",    damage:"Fire"},
  {name:"Green",   damage:"Poison"},  {name:"Red",     damage:"Fire"},
  {name:"Silver",  damage:"Cold"},    {name:"White",   damage:"Cold"},
];

const CLASS_SKILLS = {
  Barbarian: { count:2, from:["Animal Handling","Athletics","Intimidation","Nature","Perception","Survival"] },
  Bard:      { count:3, from:["Acrobatics","Animal Handling","Arcana","Athletics","Deception","History","Insight","Intimidation","Investigation","Medicine","Nature","Perception","Performance","Persuasion","Religion","Sleight of Hand","Stealth","Survival"] },
  Cleric:    { count:2, from:["History","Insight","Medicine","Persuasion","Religion"] },
  Druid:     { count:2, from:["Animal Handling","Arcana","Insight","Medicine","Nature","Perception","Religion","Survival"] },
  Fighter:   { count:2, from:["Acrobatics","Animal Handling","Athletics","History","Insight","Intimidation","Perception","Survival"] },
  Monk:      { count:2, from:["Acrobatics","Athletics","History","Insight","Religion","Stealth"] },
  Paladin:   { count:2, from:["Athletics","Insight","Intimidation","Medicine","Persuasion","Religion"] },
  Ranger:    { count:3, from:["Animal Handling","Athletics","Insight","Investigation","Nature","Perception","Stealth","Survival"] },
  Rogue:     { count:4, from:["Acrobatics","Athletics","Deception","Insight","Intimidation","Investigation","Perception","Performance","Persuasion","Sleight of Hand","Stealth"] },
  Sorcerer:  { count:2, from:["Arcana","Deception","Insight","Intimidation","Persuasion","Religion"] },
  Warlock:   { count:2, from:["Arcana","Deception","History","Intimidation","Investigation","Nature","Religion"] },
  Wizard:    { count:2, from:["Arcana","History","Insight","Investigation","Medicine","Religion"] },
};

const BG_SKILLS = {
  Acolyte:  ["Insight","Religion"],
  Criminal: ["Deception","Stealth"],
  Sage:     ["Arcana","History"],
  Soldier:  ["Athletics","Intimidation"],
};

function defaultCharacter() {
  return {
    name: "", pronouns: "", alignment: "",
    species: "", species_srd: true, species_notes: "",
    dragon_ancestry: "", elf_lineage: "", goliath_ancestry: "", gnome_lineage: "", tiefling_legacy: "",
    cls: "", cls_srd: true, level: 1, subclass: "", subclass_srd: false,
    skill_profs: [],
    background: "", background_srd: true,
    abilities: { STR: 10, DEX: 10, CON: 10, INT: 10, WIS: 10, CHA: 10 },
    equipment: "", notes: "",
    placeholders: [],
  };
}

function loadCharacter() {
  try { return Object.assign(defaultCharacter(), JSON.parse(localStorage.getItem("dnd_char") || "{}")); }
  catch { return defaultCharacter(); }
}

function saveCharacter() {
  localStorage.setItem("dnd_char", JSON.stringify(ch));
}

function clearCharacter() {
  if (!confirm("Start a new character? Current character will be cleared.")) return;
  localStorage.removeItem("dnd_char");
  ch = defaultCharacter();
  current = 0;
  render();
}

// ── Navigation ───────────────────────────────────────────────────────────────
function stepFilled(i) {
  switch(i) {
    case 0: return !!ch.name;
    case 1: return !!ch.species;
    case 2: return !!ch.cls;
    case 3: return Object.values(ch.abilities).some(v => v !== 10);
    case 4: return !!ch.background;
    case 5: return !!(ch.equipment || ch.notes);
    default: return false;
  }
}
function nextStep() { collectStep(current); if (current < STEPS.length - 1) { current++; render(); } }
function prevStep() { collectStep(current); if (current > 0) { current--; render(); } }
function jumpTo(i) { collectStep(current); current = i; render(); }

// ── Render ───────────────────────────────────────────────────────────────────
function render() {
  saveCharacter();
  const prog = document.getElementById("progress");
  prog.innerHTML = STEPS.map((s, i) => {
    const cls = i === current ? 'active' : stepFilled(i) ? 'done' : '';
    return `<div class="step-dot ${cls}" onclick="jumpTo(${i})" title="${s}"><div class="step-dot-bar"></div><div class="step-dot-label">${s}</div></div>`;
  }).join("");
  document.getElementById("stepLabel").textContent = `Step ${current + 1} of ${STEPS.length} — ${STEPS[current]}`;
  document.getElementById("btnBack").style.visibility = current === 0 ? "hidden" : "visible";
  document.getElementById("btnNext").textContent = current === STEPS.length - 1 ? "Export Text" : current === STEPS.length - 2 ? "Build Sheet" : "Next";
  document.getElementById("btnNext").onclick = current === STEPS.length - 1 ? exportText : nextStep;

  const content = document.getElementById("stepContent");
  const renders = [renderStep0, renderStep1, renderStep2, renderStep3, renderStep4, renderStep5, renderStep6];
  renders[current](content);
}

// ── Step 0: Name & Basics ────────────────────────────────────────────────────
function renderStep0(el) {
  el.innerHTML = `
    <div class="field"><label>Character Name</label><input id="f_name" value="${esc(ch.name)}" placeholder="Thalindra Swiftarrow"></div>
    <div class="field"><label>Pronouns <span style="color:#806a50">(optional)</span></label><input id="f_pronouns" value="${esc(ch.pronouns)}" placeholder="she/her, he/him, they/them…"></div>
    <div class="field"><label>Alignment <span style="color:#806a50">(optional)</span></label>
      <select id="f_alignment">
        ${["","Lawful Good","Neutral Good","Chaotic Good","Lawful Neutral","True Neutral","Chaotic Neutral","Lawful Evil","Neutral Evil","Chaotic Evil"].map(a => `<option value="${a}" ${ch.alignment===a?"selected":""}>${a||"— choose —"}</option>`).join("")}
      </select>
    </div>
    <div class="field"><label>Level</label><input id="f_level" type="number" min="1" max="20" value="${ch.level}"></div>
  `;
}

function collectStep0() {
  ch.name      = document.getElementById("f_name")?.value.trim() || ch.name;
  ch.pronouns  = document.getElementById("f_pronouns")?.value.trim() || "";
  ch.alignment = document.getElementById("f_alignment")?.value || ch.alignment;
  ch.level     = Math.min(20, Math.max(1, parseInt(document.getElementById("f_level")?.value) || ch.level));
}

// ── Step 1: Species ───────────────────────────────────────────────────────────
function renderStep1(el) {
  const isSrd = SRD_SPECIES.includes(ch.species);
  el.innerHTML = `
    <div class="field"><label>Species</label>
      <select id="f_species" onchange="onSpeciesChange()">
        <option value="">— choose —</option>
        ${SRD_SPECIES.map(s => `<option value="${s}" ${ch.species===s?"selected":""}>${s}</option>`).join("")}
        <option value="__custom__" ${!isSrd && ch.species ? "selected" : ""}>Other (non-SRD)…</option>
      </select>
    </div>
    <div id="species_custom" style="display:${!isSrd && ch.species ? 'block':'none'}">
      <div class="field"><label>Species name <span class="placeholder-badge">placeholder</span></label>
        <input id="f_species_custom" value="${!isSrd ? esc(ch.species) : ''}" placeholder="e.g. Aasimar, Genasi…">
        <div class="hint">Not in the SRD — will appear on your sheet as a placeholder. Racial traits won't be looked up automatically.</div>
      </div>
    </div>
    <div id="dragon_ancestry_field" class="field" style="display:${ch.species==='Dragonborn'?'block':'none'}">
      <label>Draconic Ancestry</label>
      <select id="f_dragon_ancestry">
        <option value="">— choose dragon type —</option>
        ${DRAGON_ANCESTRY.map(d=>`<option value="${d.name}" ${ch.dragon_ancestry===d.name?"selected":""}>${d.name} (${d.damage})</option>`).join("")}
      </select>
    </div>
    <div id="elf_lineage_field" class="field" style="display:${ch.species==='Elf'?'block':'none'}">
      <label>Elven Lineage</label>
      <select id="f_elf_lineage" onchange="updateElfLineageHint()">
        <option value="">— choose lineage —</option>
        ${ELF_LINEAGES.map(l=>`<option value="${l.name}" ${ch.elf_lineage===l.name?"selected":""}>${l.name}</option>`).join("")}
      </select>
      <div id="elf_lineage_hint" class="hint" style="margin-top:0.3rem">${(()=>{const l=ELF_LINEAGES.find(x=>x.name===ch.elf_lineage);return l?`Lv1: ${l.l1} · Lv3: ${l.l3} · Lv5: ${l.l5}`:''})()}</div>
    </div>
    <div id="goliath_ancestry_field" class="field" style="display:${ch.species==='Goliath'?'block':'none'}">
      <label>Giant Ancestry</label>
      <select id="f_goliath_ancestry" onchange="updateGoliathHint()">
        <option value="">— choose ancestry —</option>
        ${GOLIATH_ANCESTRIES.map(a=>`<option value="${a.name}" ${ch.goliath_ancestry===a.name?"selected":""}>${a.name}</option>`).join("")}
      </select>
      <div id="goliath_hint" class="hint" style="margin-top:0.3rem">${(GOLIATH_ANCESTRIES.find(a=>a.name===ch.goliath_ancestry)||{desc:''}).desc}</div>
    </div>
    <div id="gnome_lineage_field" class="field" style="display:${ch.species==='Gnome'?'block':'none'}">
      <label>Gnomish Lineage</label>
      <select id="f_gnome_lineage" onchange="updateGnomeHint()">
        <option value="">— choose lineage —</option>
        ${GNOME_LINEAGES.map(l=>`<option value="${l.name}" ${ch.gnome_lineage===l.name?"selected":""}>${l.name}</option>`).join("")}
      </select>
      <div id="gnome_hint" class="hint" style="margin-top:0.3rem">${(GNOME_LINEAGES.find(l=>l.name===ch.gnome_lineage)||{desc:''}).desc}</div>
    </div>
    <div id="tiefling_legacy_field" class="field" style="display:${ch.species==='Tiefling'?'block':'none'}">
      <label>Fiendish Legacy</label>
      <select id="f_tiefling_legacy" onchange="updateTieflingHint()">
        <option value="">— choose legacy —</option>
        ${TIEFLING_LEGACIES.map(l=>`<option value="${l.name}" ${ch.tiefling_legacy===l.name?"selected":""}>${l.name} (${l.resist} resistance)</option>`).join("")}
      </select>
      <div id="tiefling_hint" class="hint" style="margin-top:0.3rem">${(()=>{const l=TIEFLING_LEGACIES.find(x=>x.name===ch.tiefling_legacy);return l?`Lv1: ${l.l1} · Lv3: ${l.l3} · Lv5: ${l.l5}`:''})()}</div>
    </div>
    <div id="species_info" class="info-panel" style="display:none"></div>
  `;
  if (isSrd && ch.species) fetchAndShowInfo(`${ch.species} species traits`, "species_info", "any", ch.species);
}

function onSpeciesChange() {
  const val = document.getElementById("f_species").value;
  document.getElementById("species_custom").style.display = val === "__custom__" ? "block" : "none";
  document.getElementById("dragon_ancestry_field").style.display = val === "Dragonborn" ? "block" : "none";
  document.getElementById("elf_lineage_field").style.display    = val === "Elf"       ? "block" : "none";
  document.getElementById("goliath_ancestry_field").style.display = val === "Goliath" ? "block" : "none";
  document.getElementById("gnome_lineage_field").style.display  = val === "Gnome"     ? "block" : "none";
  document.getElementById("tiefling_legacy_field").style.display = val === "Tiefling" ? "block" : "none";
  if (val && val !== "__custom__") fetchAndShowInfo(`${val} species traits`, "species_info", "any", val);
  else document.getElementById("species_info").style.display = "none";
}
function updateElfLineageHint() {
  const v = document.getElementById("f_elf_lineage")?.value;
  const l = ELF_LINEAGES.find(x=>x.name===v);
  document.getElementById("elf_lineage_hint").textContent = l ? `Lv1: ${l.l1} · Lv3: ${l.l3} · Lv5: ${l.l5}` : "";
}
function updateGoliathHint() {
  const v = document.getElementById("f_goliath_ancestry")?.value;
  const a = GOLIATH_ANCESTRIES.find(x=>x.name===v);
  document.getElementById("goliath_hint").textContent = a?.desc || "";
}
function updateGnomeHint() {
  const v = document.getElementById("f_gnome_lineage")?.value;
  const l = GNOME_LINEAGES.find(x=>x.name===v);
  document.getElementById("gnome_hint").textContent = l?.desc || "";
}
function updateTieflingHint() {
  const v = document.getElementById("f_tiefling_legacy")?.value;
  const l = TIEFLING_LEGACIES.find(x=>x.name===v);
  document.getElementById("tiefling_hint").textContent = l ? `Lv1: ${l.l1} · Lv3: ${l.l3} · Lv5: ${l.l5}` : "";
}

function collectStep1() {
  const sel = document.getElementById("f_species")?.value;
  if (!sel) return;
  if (sel === "__custom__") {
    ch.species = document.getElementById("f_species_custom")?.value.trim() || ch.species;
    ch.species_srd = false;
  } else {
    ch.species = sel;
    ch.species_srd = true;
  }
  ch.dragon_ancestry   = document.getElementById("f_dragon_ancestry")?.value  || ch.dragon_ancestry;
  ch.elf_lineage       = document.getElementById("f_elf_lineage")?.value       || ch.elf_lineage;
  ch.goliath_ancestry  = document.getElementById("f_goliath_ancestry")?.value  || ch.goliath_ancestry;
  ch.gnome_lineage     = document.getElementById("f_gnome_lineage")?.value     || ch.gnome_lineage;
  ch.tiefling_legacy   = document.getElementById("f_tiefling_legacy")?.value   || ch.tiefling_legacy;
}

// ── Step 2: Class ─────────────────────────────────────────────────────────────
function renderStep2(el) {
  const isSrd = ch.cls in SRD_CLASSES;
  el.innerHTML = `
    <div class="field"><label>Class</label>
      <select id="f_cls" onchange="onClassChange()">
        <option value="">— choose —</option>
        ${Object.keys(SRD_CLASSES).map(c => `<option value="${c}" ${ch.cls===c?"selected":""}>${c}</option>`).join("")}
        <option value="__custom__" ${!isSrd && ch.cls ? "selected" : ""}>Other (non-SRD)…</option>
      </select>
    </div>
    <div id="cls_custom" style="display:${!isSrd && ch.cls ? 'block':'none'}">
      <div class="field"><label>Class name <span class="placeholder-badge">placeholder</span></label>
        <input id="f_cls_custom" value="${!isSrd ? esc(ch.cls) : ''}" placeholder="e.g. Blood Hunter, Artificer…">
        <div class="hint">Not in the SRD — stored as a placeholder. Hit die and saving throws won't be auto-filled.</div>
      </div>
    </div>
    <div class="field"><label>Subclass <span style="color:#806a50">(optional)</span></label>
      <input id="f_subclass" value="${esc(ch.subclass)}" placeholder="e.g. School of Evocation, Battle Master…">
      <div class="hint">Most subclasses are not in the SRD 5.2.1 and will be treated as placeholders.</div>
    </div>
    <div id="skill_picker" style="display:${ch.cls in CLASS_SKILLS ? 'block':'none'}">
      ${renderSkillPicker(ch.cls, ch.skill_profs)}
    </div>
    <div id="cls_info" class="info-panel" style="display:none"></div>
  `;
  if (isSrd && ch.cls) fetchAndShowInfo(`${ch.cls} class features hit die saving throws`, "cls_info", "any", ch.cls);
}

function renderSkillPicker(cls, chosen) {
  const cfg = CLASS_SKILLS[cls];
  if (!cfg) return "";
  const checked = new Set(chosen || []);
  return `<div class="field"><label>Skill Proficiencies <span style="color:#806a50">(choose ${cfg.count})</span></label>
    <div class="skill-picker">
      ${cfg.from.map(s => `<label class="skill-check"><input type="checkbox" value="${s}" ${checked.has(s)?"checked":""} onchange="onSkillCheck(this,${cfg.count})"> ${s}</label>`).join("")}
    </div>
    <div id="skill_pick_hint" class="hint" style="margin-top:0.3rem">${chosen?.length||0} of ${cfg.count} chosen</div>
  </div>`;
}

function onSkillCheck(el, max) {
  const boxes = document.querySelectorAll('.skill-picker input[type=checkbox]');
  const checked = [...boxes].filter(b => b.checked);
  if (checked.length > max) { el.checked = false; return; }
  document.getElementById("skill_pick_hint").textContent = `${checked.length} of ${max} chosen`;
}

function onClassChange() {
  const val = document.getElementById("f_cls").value;
  document.getElementById("cls_custom").style.display = val === "__custom__" ? "block" : "none";
  const picker = document.getElementById("skill_picker");
  if (val && CLASS_SKILLS[val]) {
    picker.style.display = "block";
    picker.innerHTML = renderSkillPicker(val, []);
  } else { picker.style.display = "none"; }
  if (val && val !== "__custom__") fetchAndShowInfo(`${val} class features hit die saving throws`, "cls_info", "any", val);
  else document.getElementById("cls_info").style.display = "none";
}

function collectStep2() {
  const sel = document.getElementById("f_cls")?.value;
  if (!sel) return;
  if (sel === "__custom__") {
    ch.cls = document.getElementById("f_cls_custom")?.value.trim() || ch.cls;
    ch.cls_srd = false;
  } else {
    ch.cls = sel;
    ch.cls_srd = true;
  }
  ch.subclass = document.getElementById("f_subclass")?.value.trim() || "";
  ch.subclass_srd = false;
  const boxes = document.querySelectorAll('.skill-picker input[type=checkbox]:checked');
  if (boxes.length) ch.skill_profs = [...boxes].map(b => b.value);
}

// ── Step 3: Ability Scores ────────────────────────────────────────────────────
const ABILITIES = ["STR","DEX","CON","INT","WIS","CHA"];
const ABILITY_NAMES = { STR:"Strength", DEX:"Dexterity", CON:"Constitution", INT:"Intelligence", WIS:"Wisdom", CHA:"Charisma" };

// Point buy cost table (SRD 5.2.1)
const PB_COST = {8:0,9:1,10:2,11:3,12:4,13:5,14:7,15:9};
const PB_BUDGET = 27;
const STD_ARRAY = [15,14,13,12,10,8];

let _abGenMode = "manual"; // "manual" | "standard" | "pointbuy" | "roll"
let _stdAssigned = {}; // ability -> value from std array
let _pbScores = {STR:8,DEX:8,CON:8,INT:8,WIS:8,CHA:8};
let _rollResults = []; // six rolled values, unassigned

function renderStep3(el) {
  el.innerHTML = `
    <div style="display:flex;gap:0.5rem;margin-bottom:1.2rem;flex-wrap:wrap">
      ${["manual","standard","pointbuy","roll"].map(m => `
        <button class="gen-tab${_abGenMode===m?' active':''}" onclick="setGenMode('${m}')">${
          {manual:"Manual Entry",standard:"Standard Array",pointbuy:"Point Buy",roll:"Roll (4d6 drop lowest)"}[m]
        }</button>`).join("")}
    </div>
    <div id="gen_ui"></div>
    <div class="field" style="margin-top:1rem"><label>Saving Throw Proficiencies</label>
      <div id="saves_display" class="info-panel" style="margin-top:0"></div>
    </div>
  `;
  renderGenUI();
  updateSavesDisplay();
}

function setGenMode(m) {
  _abGenMode = m;
  if (m === "standard") { _stdAssigned = {}; ABILITIES.forEach(a => { _stdAssigned[a] = ""; }); }
  if (m === "pointbuy") { ABILITIES.forEach(a => { _pbScores[a] = ch.abilities[a] >= 8 && ch.abilities[a] <= 15 ? ch.abilities[a] : 8; }); }
  if (m === "roll") { _rollResults = []; }
  document.querySelectorAll(".gen-tab").forEach(b => b.classList.toggle("active", b.textContent.includes({manual:"Manual",standard:"Standard",pointbuy:"Point",roll:"Roll"}[m])));
  renderGenUI();
}

function renderGenUI() {
  const ui = document.getElementById("gen_ui");
  if (!ui) return;
  if (_abGenMode === "manual") {
    ui.innerHTML = `<div class="hint" style="margin-bottom:0.8rem">Enter scores directly (1–30).</div>
      <div class="ability-grid">${ABILITIES.map(a => `
        <div class="ability-cell"><label>${a}</label>
          <input type="number" id="ab_${a}" min="1" max="30" value="${ch.abilities[a]}" oninput="updateMod('${a}')">
          <div class="mod" id="mod_${a}">${modStr(abilityMod(ch.abilities[a]))}</div>
        </div>`).join("")}</div>`;
  } else if (_abGenMode === "standard") {
    const used = new Set(Object.values(_stdAssigned).filter(Boolean));
    ui.innerHTML = `<div class="hint" style="margin-bottom:0.8rem">Assign each value from the standard array to an ability.</div>
      <div class="std-pool">${STD_ARRAY.map(v => `<span class="std-chip${used.has(String(v))?' used':''}">${v}</span>`).join("")}</div>
      <div class="ability-grid">${ABILITIES.map(a => {
        const taken = new Set(Object.entries(_stdAssigned).filter(([k])=>k!==a).map(([,v])=>v).filter(Boolean));
        return `<div class="ability-cell"><label>${a}</label>
          <select id="ab_std_${a}" onchange="onStdAssign('${a}')">
            <option value="">—</option>
            ${STD_ARRAY.map(v => `<option value="${v}" ${_stdAssigned[a]==v?"selected":""}${taken.has(String(v))&&_stdAssigned[a]!=v?" disabled":""}>${v}</option>`).join("")}
          </select>
          <div class="mod">${_stdAssigned[a] ? modStr(abilityMod(parseInt(_stdAssigned[a]))) : "—"}</div>
        </div>`;
      }).join("")}</div>`;
  } else if (_abGenMode === "pointbuy") {
    const spent = Object.values(_pbScores).reduce((s,v) => s + (PB_COST[v]||0), 0);
    const left = PB_BUDGET - spent;
    ui.innerHTML = `<div class="hint" style="margin-bottom:0.8rem">27 points to spend. Scores 8–15 only. <strong id="pb_left" style="color:${left<0?'#c0392b':left===0?'#c9a84c':'#a8c888'}">${left} points remaining</strong></div>
      <div class="ability-grid">${ABILITIES.map(a => {
        const v = _pbScores[a];
        return `<div class="ability-cell"><label>${a}</label>
          <div style="display:flex;align-items:center;gap:0.3rem">
            <button class="pb-btn" onclick="pbAdj('${a}',-1)" ${v<=8?'disabled':''}>−</button>
            <span style="font-size:1.1rem;font-weight:bold;color:#e8dcc8;min-width:1.5rem;text-align:center">${v}</span>
            <button class="pb-btn" onclick="pbAdj('${a}',1)" ${v>=15||left<(PB_COST[v+1]||99)-(PB_COST[v]||0)?'disabled':''}>+</button>
          </div>
          <div class="mod">${modStr(abilityMod(v))}</div>
        </div>`;
      }).join("")}</div>`;
  } else { // roll
    ui.innerHTML = `<div class="hint" style="margin-bottom:0.8rem">Roll 4d6 and drop the lowest, six times. Assign results to abilities.</div>
      <button class="btn-secondary" onclick="doRoll()" style="margin-bottom:1rem">🎲 Roll!</button>
      ${_rollResults.length ? `
      <div class="std-pool">${_rollResults.map((v,i) => {
        const assigned = Object.values(_rollAssigned||{}).includes(i);
        return `<span class="std-chip${assigned?' used':''}" title="Roll ${i+1}">${v}</span>`;
      }).join("")}</div>
      <div class="ability-grid">${ABILITIES.map(a => {
        const taken = new Set(Object.entries(_rollAssigned||{}).filter(([k])=>k!==a).map(([,v])=>v));
        return `<div class="ability-cell"><label>${a}</label>
          <select id="ab_roll_${a}" onchange="onRollAssign('${a}')">
            <option value="">—</option>
            ${_rollResults.map((v,i) => `<option value="${i}" ${(_rollAssigned||{})[a]==i?"selected":""}${taken.has(i)&&(_rollAssigned||{})[a]!=i?" disabled":""}>${v}</option>`).join("")}
          </select>
          <div class="mod">${(_rollAssigned||{})[a]!==undefined ? modStr(abilityMod(_rollResults[(_rollAssigned||{})[a]])) : "—"}</div>
        </div>`;
      }).join("")}</div>` : ''}`;
  }
}

let _rollAssigned = {};
function doRoll() {
  _rollResults = Array.from({length:6}, () => {
    const dice = Array.from({length:4}, () => Math.ceil(Math.random()*6));
    dice.sort((a,b)=>b-a);
    return dice[0]+dice[1]+dice[2];
  });
  _rollAssigned = {};
  renderGenUI();
}

function onStdAssign(a) {
  _stdAssigned[a] = document.getElementById("ab_std_"+a)?.value || "";
  // Apply to ch so saves update
  if (_stdAssigned[a]) ch.abilities[a] = parseInt(_stdAssigned[a]);
  renderGenUI();
  updateSavesDisplay();
}

function onRollAssign(a) {
  if (!_rollAssigned) _rollAssigned = {};
  const sel = document.getElementById("ab_roll_"+a)?.value;
  _rollAssigned[a] = sel !== "" ? parseInt(sel) : undefined;
  if (_rollAssigned[a] !== undefined) ch.abilities[a] = _rollResults[_rollAssigned[a]];
  renderGenUI();
  updateSavesDisplay();
}

function pbAdj(a, delta) {
  const nv = _pbScores[a] + delta;
  if (nv < 8 || nv > 15) return;
  const spent = Object.entries(_pbScores).reduce((s,[k,v]) => s + (k===a ? 0 : (PB_COST[v]||0)), 0);
  if ((PB_COST[nv]||0) + spent > PB_BUDGET) return;
  _pbScores[a] = nv;
  ch.abilities[a] = nv;
  renderGenUI();
  updateSavesDisplay();
}

function updateMod(a) {
  const val = parseInt(document.getElementById("ab_" + a)?.value) || 10;
  ch.abilities[a] = val;
  document.getElementById("mod_" + a).textContent = modStr(abilityMod(val));
  updateSavesDisplay();
}

function updateSavesDisplay() {
  const info = document.getElementById("saves_display");
  if (!info) return;
  const cls = SRD_CLASSES[ch.cls];
  if (!cls) { info.textContent = "Select an SRD class to see saving throw proficiencies."; info.style.display="block"; return; }
  const pb = PROF_BONUS[(ch.level || 1) - 1];
  const rows = cls.saves.map(a => {
    const score = ch.abilities[a] || 10;
    const total = abilityMod(score) + pb;
    return `${ABILITY_NAMES[a]}: ${modStr(total)} (${modStr(abilityMod(score))} + ${pb} prof)`;
  });
  info.innerHTML = `<div class="info-title">Proficient saves (class: ${ch.cls})</div>${rows.join("<br>")}`;
  info.style.display = "block";
}

function collectStep3() {
  if (_abGenMode === "manual") {
    ABILITIES.forEach(a => {
      const v = parseInt(document.getElementById("ab_" + a)?.value);
      if (!isNaN(v)) ch.abilities[a] = Math.min(30, Math.max(1, v));
    });
  } else if (_abGenMode === "standard") {
    ABILITIES.forEach(a => { if (_stdAssigned[a]) ch.abilities[a] = parseInt(_stdAssigned[a]); });
  } else if (_abGenMode === "pointbuy") {
    ABILITIES.forEach(a => { ch.abilities[a] = _pbScores[a]; });
  } else if (_abGenMode === "roll") {
    if (_rollAssigned) ABILITIES.forEach(a => {
      if (_rollAssigned[a] !== undefined) ch.abilities[a] = _rollResults[_rollAssigned[a]];
    });
  }
}

// ── Step 4: Background ────────────────────────────────────────────────────────
function renderStep4(el) {
  const isSrd = SRD_BACKGROUNDS.includes(ch.background);
  el.innerHTML = `
    <div class="field"><label>Background</label>
      <select id="f_bg" onchange="onBgChange()">
        <option value="">— choose —</option>
        ${SRD_BACKGROUNDS.map(b => `<option value="${b}" ${ch.background===b?"selected":""}>${b}</option>`).join("")}
        <option value="__custom__" ${!isSrd && ch.background ? "selected" : ""}>Other (non-SRD)…</option>
      </select>
    </div>
    <div id="bg_custom" style="display:${!isSrd && ch.background ? 'block':'none'}">
      <div class="field"><label>Background name <span class="placeholder-badge">placeholder</span></label>
        <input id="f_bg_custom" value="${!isSrd ? esc(ch.background) : ''}" placeholder="e.g. Haunted One, Far Traveler…">
      </div>
    </div>
    <div id="bg_info" class="info-panel" style="display:none"></div>
  `;
  if (isSrd && ch.background) fetchAndShowInfo(`${ch.background} background skills equipment`, "bg_info", "any", ch.background);
}

function onBgChange() {
  const val = document.getElementById("f_bg").value;
  document.getElementById("bg_custom").style.display = val === "__custom__" ? "block" : "none";
  if (val && val !== "__custom__") fetchAndShowInfo(`${val} background skills equipment`, "bg_info", "any", val);
  else document.getElementById("bg_info").style.display = "none";
}

function collectStep4() {
  const sel = document.getElementById("f_bg")?.value;
  if (!sel) return;
  if (sel === "__custom__") {
    ch.background = document.getElementById("f_bg_custom")?.value.trim() || ch.background;
    ch.background_srd = false;
  } else {
    ch.background = sel;
    ch.background_srd = true;
  }
}

// ── Step 5: Equipment & Notes ─────────────────────────────────────────────────
function renderStep5(el) {
  el.innerHTML = `
    <div class="field"><label>Equipment</label>
      <textarea id="f_equipment" placeholder="List your starting equipment, weapons, armor…">${esc(ch.equipment)}</textarea>
      <div class="hint">Free-form. The SRD equipment list is in Chapter 6 — ask the Rules Engine for details.</div>
    </div>
    <div class="field"><label>Additional Notes</label>
      <textarea id="f_notes" placeholder="Backstory, personality traits, campaign notes…">${esc(ch.notes)}</textarea>
    </div>
  `;
}

function collectStep5() {
  ch.equipment = document.getElementById("f_equipment")?.value || ch.equipment;
  ch.notes     = document.getElementById("f_notes")?.value || ch.notes;
}

// ── Step 6: Character Sheet ───────────────────────────────────────────────────
function renderStep6(el) {
  const level = ch.level || 1;
  const pb = PROF_BONUS[level - 1];
  const cls = SRD_CLASSES[ch.cls];
  const ab = ch.abilities;

  // HP
  let hp = "?";
  if (cls) {
    const conMod = abilityMod(ab.CON || 10);
    const avg = Math.floor(cls.hit_die / 2) + 1;
    hp = cls.hit_die + conMod + (level - 1) * (avg + conMod);
  }

  // All skill proficiencies (class picks + background auto-skills)
  const bgSkills = BG_SKILLS[ch.background] || [];
  const allSkillProfs = new Set([...(ch.skill_profs || []), ...bgSkills]);

  // Passive Perception
  const wisMod = abilityMod(ab.WIS || 10);
  const percProf = allSkillProfs.has("Perception") ? pb : 0;
  const passPerc = 10 + wisMod + percProf;

  // Spell slots
  let spellInfo = "";
  if (cls && FULL_CASTERS.has(ch.cls)) {
    const slots = FULL_CASTER_SLOTS[level - 1];
    spellInfo = slots.map((n, i) => `${n} L${i+1}`).join(", ");
  } else if (cls && HALF_CASTERS.has(ch.cls)) {
    const slots = HALF_CASTER_SLOTS[level - 1];
    if (slots.length) spellInfo = slots.map((n, i) => `${n} L${i+1}`).join(", ");
  } else if (ch.cls === "Warlock") {
    const [slotsPerLevel, slotLevel] = WARLOCK_SLOTS[level - 1];
    spellInfo = `${slotsPerLevel} L${slotLevel} Pact slots`;
  }

  // Placeholders list
  const placeholders = [];
  if (!ch.species_srd && ch.species) placeholders.push(`Species: ${ch.species}`);
  if (!ch.cls_srd && ch.cls) placeholders.push(`Class: ${ch.cls}`);
  if (ch.subclass) placeholders.push(`Subclass: ${ch.subclass}${ch.subclass_srd ? '' : ' (non-SRD)'}`);
  if (!ch.background_srd && ch.background) placeholders.push(`Background: ${ch.background}`);

  // Skill list (all, proficiency dependent on class — simplified)
  const skills = [
    ["Acrobatics","DEX"],["Animal Handling","WIS"],["Arcana","INT"],["Athletics","STR"],
    ["Deception","CHA"],["History","INT"],["Insight","WIS"],["Intimidation","CHA"],
    ["Investigation","INT"],["Medicine","WIS"],["Nature","INT"],["Perception","WIS"],
    ["Performance","CHA"],["Persuasion","CHA"],["Religion","INT"],["Sleight of Hand","DEX"],
    ["Stealth","DEX"],["Survival","WIS"],
  ];

  el.innerHTML = `
    <div class="sheet">
      <div class="sheet-name">${esc(ch.name) || "Unnamed Adventurer"}</div>
      <div class="sheet-sub">
        ${[ch.species+(ch.dragon_ancestry?` (${ch.dragon_ancestry})`:''), ch.cls ? `${ch.cls}${ch.subclass ? ' ('+ch.subclass+')':''} ${level}` : '', ch.background, ch.alignment].filter(Boolean).join(" · ")}
        ${ch.pronouns ? `<span style="color:#806a50"> · ${esc(ch.pronouns)}</span>` : ""}
      </div>

      <div class="section-title">Core Stats</div>
      <div class="stat-row">
        ${cls ? `<div class="stat-box"><div class="stat-val">${hp}</div><div class="stat-name">Hit Points</div></div>` : ''}
        <div class="stat-box"><div class="stat-val">${pb >= 0 ? '+' : ''}${pb}</div><div class="stat-name">Prof. Bonus</div></div>
        <div class="stat-box"><div class="stat-val">${passPerc}</div><div class="stat-name">Passive Perc.</div></div>
        ${cls ? `<div class="stat-box"><div class="stat-val">d${cls.hit_die}</div><div class="stat-name">Hit Die</div></div>` : ''}
        ${spellInfo ? `<div class="stat-box" style="min-width:160px"><div class="stat-val" style="font-size:0.85rem">${spellInfo}</div><div class="stat-name">Spell Slots</div></div>` : ''}
      </div>

      <div class="section-title">Ability Scores</div>
      <div class="stat-row">
        ${ABILITIES.map(a => `<div class="stat-box">
          <div class="stat-val">${ab[a]}</div>
          <div class="stat-name">${a} ${modStr(abilityMod(ab[a]))}</div>
        </div>`).join("")}
      </div>

      ${cls ? `
      <div class="section-title">Saving Throws</div>
      <div class="stat-row">
        ${ABILITIES.map(a => {
          const prof = cls.saves.includes(a);
          const total = abilityMod(ab[a] || 10) + (prof ? pb : 0);
          return `<div class="stat-box"><div class="stat-val">${modStr(total)}</div><div class="stat-name">${a}${prof ? ' ✦' : ''}</div></div>`;
        }).join("")}
      </div>` : ''}

      <div class="section-title">Skills <span style="font-size:0.7rem;color:#806a50;text-transform:none;letter-spacing:0">✦ = proficient</span></div>
      <div style="columns:2;gap:1rem;font-size:0.82rem;line-height:1.9;color:#c8b898">
        ${skills.map(([name, attr]) => {
          const prof = allSkillProfs.has(name);
          const total = abilityMod(ab[attr] || 10) + (prof ? pb : 0);
          return `<span style="${prof?'color:#e8dcc8;font-weight:600':''}">${name}: ${modStr(total)}${prof?' ✦':''}</span>`;
        }).join("<br>")}
      </div>
      ${bgSkills.length ? `<div class="hint" style="margin-top:0.5rem">Background (${ch.background}): ${bgSkills.join(", ")}</div>` : ''}

      ${(() => {
        const cp = CLASS_PROFS[ch.cls];
        const bg = BG_DATA[ch.background];
        const armorList = cp?.armor.length ? cp.armor.join(", ") : "None";
        const weaponList = cp?.weapons.join(", ") || "None";
        const tools = [...(cp?.tools||[]), ...(bg?.tools||[])];
        return `
      <div class="section-title">Proficiencies</div>
      <div class="prof-grid">
        <div><div class="prof-label">Armor</div><div class="prof-val">${armorList}</div></div>
        <div><div class="prof-label">Weapons</div><div class="prof-val">${weaponList}</div></div>
        ${tools.length ? `<div><div class="prof-label">Tools</div><div class="prof-val">${tools.join(", ")}</div></div>` : ''}
        ${ch.skill_profs?.length ? `<div><div class="prof-label">Skills (class)</div><div class="prof-val">${ch.skill_profs.join(", ")}</div></div>` : ''}
        ${bgSkills.length ? `<div><div class="prof-label">Skills (background)</div><div class="prof-val">${bgSkills.join(", ")}</div></div>` : ''}
      </div>`;
      })()}

      ${(() => {
        const bg = BG_DATA[ch.background];
        if (!bg) return '';
        return `
      <div class="section-title">Background — ${esc(ch.background)}</div>
      <div class="prof-grid">
        <div><div class="prof-label">Ability Score Bonus</div><div class="prof-val">+2/+1 or +1/+1/+1 to ${bg.ab.join(", ")}</div></div>
        <div><div class="prof-label">Feat</div><div class="prof-val">${bg.feat}</div></div>
      </div>`;
      })()}

      ${(() => {
        const sp = SPECIES_TRAITS[ch.species];
        if (!sp) return ch.species && !ch.species_srd ? `
      <div class="section-title">Species — ${esc(ch.species)} <span class="placeholder-badge">non-SRD</span></div>
      <div class="hint">Traits not available — non-SRD species.</div>` : '';
        return `
      <div class="section-title">Species — ${esc(ch.species)}</div>
      ${(()=>{
        const parts = [`Size: ${sp.size}`, `Speed: ${sp.speed}`];
        if (ch.dragon_ancestry) { const d=DRAGON_ANCESTRY.find(x=>x.name===ch.dragon_ancestry); parts.push(`Draconic Ancestry: ${ch.dragon_ancestry}${d?' ('+d.damage+')':''}`); }
        if (ch.elf_lineage)     { const l=ELF_LINEAGES.find(x=>x.name===ch.elf_lineage);    parts.push(`Lineage: ${ch.elf_lineage}`); }
        if (ch.goliath_ancestry){ parts.push(`Giant Ancestry: ${ch.goliath_ancestry}`); }
        if (ch.gnome_lineage)   { parts.push(`Lineage: ${ch.gnome_lineage}`); }
        if (ch.tiefling_legacy) { const l=TIEFLING_LEGACIES.find(x=>x.name===ch.tiefling_legacy); parts.push(`Legacy: ${ch.tiefling_legacy}${l?' ('+l.resist+' resistance)':''}`); }
        return `<div class="hint" style="margin-bottom:0.6rem">${parts.join(' · ')}</div>`;
      })()}
      <ul class="trait-list">
        ${sp.traits.map(t => {
          let extra = '';
          if (t.name === 'Elven Lineage' && ch.elf_lineage) {
            const l = ELF_LINEAGES.find(x=>x.name===ch.elf_lineage);
            extra = l ? ` <em style="color:#a09070">(${ch.elf_lineage}: Lv1 ${l.l1} · Lv3 ${l.l3} · Lv5 ${l.l5})</em>` : '';
          } else if (t.name === 'Giant Ancestry' && ch.goliath_ancestry) {
            const a = GOLIATH_ANCESTRIES.find(x=>x.name===ch.goliath_ancestry);
            extra = a ? ` <em style="color:#a09070">(${ch.goliath_ancestry}: ${a.desc})</em>` : '';
          } else if (t.name === 'Gnomish Lineage' && ch.gnome_lineage) {
            const l = GNOME_LINEAGES.find(x=>x.name===ch.gnome_lineage);
            extra = l ? ` <em style="color:#a09070">(${ch.gnome_lineage}: ${l.desc})</em>` : '';
          } else if (t.name === 'Fiendish Legacy' && ch.tiefling_legacy) {
            const l = TIEFLING_LEGACIES.find(x=>x.name===ch.tiefling_legacy);
            extra = l ? ` <em style="color:#a09070">(${ch.tiefling_legacy}: Lv1 ${l.l1} · Lv3 ${l.l3} · Lv5 ${l.l5})</em>` : '';
          }
          return `<li><strong>${esc(t.name)}.</strong> ${esc(t.desc)}${extra}</li>`;
        }).join("")}
      </ul>`;
      })()}

      ${ch.equipment ? `
      <div class="section-title">Equipment</div>
      <div style="font-size:0.85rem;color:#c8b898;white-space:pre-wrap">${esc(ch.equipment)}</div>` : ''}

      ${ch.notes ? `
      <div class="section-title">Notes</div>
      <div style="font-size:0.85rem;color:#c8b898;white-space:pre-wrap">${esc(ch.notes)}</div>` : ''}

      ${placeholders.length ? `
      <div class="section-title">Placeholders <span class="placeholder-badge">non-SRD</span></div>
      <ul class="trait-list">
        ${placeholders.map(p => `<li>${esc(p)} — traits and features not retrieved from SRD</li>`).join("")}
      </ul>` : ''}
    </div>
  `;
}

// ── Collect current step ──────────────────────────────────────────────────────
function collectStep(n) {
  const fns = [collectStep0, collectStep1, collectStep2, collectStep3, collectStep4, collectStep5, () => {}];
  fns[n]();
  saveCharacter();
}

// ── RAG lookup helper ─────────────────────────────────────────────────────────
async function fetchAndShowInfo(query, panelId, category, filterTerm) {
  const panel = document.getElementById(panelId);
  if (!panel) return;
  panel.className = "info-panel loading";
  panel.textContent = "Looking up SRD…";
  panel.style.display = "block";
  try {
    const res = await fetch("/builder/lookup", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ query, category, filter_term: filterTerm || "" }),
    });
    const data = await res.json();
    if (!data.passages?.length) { panel.textContent = "No SRD entry found."; return; }
    panel.className = "info-panel";
    panel.innerHTML = data.passages.map(p => `
      <div class="info-title">${esc(stripMd(p.section))}</div>
      <div>${typeof marked !== 'undefined' ? marked.parse(p.text.trim()) : esc(p.text.trim())}</div>
    `).join('<hr style="border:none;border-top:1px solid #3a3020;margin:0.6rem 0">');
  } catch {
    panel.textContent = "Could not fetch SRD data.";
  }
}

// ── Text export ───────────────────────────────────────────────────────────────
function exportText() {
  collectStep(current);
  const level = ch.level || 1;
  const pb = PROF_BONUS[level - 1];
  const cls = SRD_CLASSES[ch.cls];
  const ab = ch.abilities;

  const lines = [];
  lines.push("═".repeat(50));
  lines.push(`  ${ch.name || "Unnamed Adventurer"}`);
  if (ch.pronouns) lines.push(`  ${ch.pronouns}`);
  lines.push("═".repeat(50));
  lines.push("");
  if (ch.species) lines.push(`Species:     ${ch.species}${ch.species_srd ? '' : '  [placeholder]'}`);
  if (ch.cls)     lines.push(`Class:       ${ch.cls} (Level ${level})${ch.cls_srd ? '' : '  [placeholder]'}`);
  if (ch.subclass)lines.push(`Subclass:    ${ch.subclass}  [placeholder]`);
  if (ch.background) lines.push(`Background:  ${ch.background}${ch.background_srd ? '' : '  [placeholder]'}`);
  if (ch.alignment)  lines.push(`Alignment:   ${ch.alignment}`);
  lines.push("");
  lines.push("── Ability Scores ──────────────────────────────");
  ABILITIES.forEach(a => {
    lines.push(`  ${a.padEnd(4)} ${String(ab[a]).padStart(2)}  (${modStr(abilityMod(ab[a]))})`);
  });
  lines.push("");
  lines.push(`Proficiency Bonus: +${pb}`);
  if (cls) {
    const conMod = abilityMod(ab.CON || 10);
    const avg = Math.floor(cls.hit_die / 2) + 1;
    const hp = cls.hit_die + conMod + (level - 1) * (avg + conMod);
    lines.push(`Hit Points (avg): ${hp}`);
    lines.push(`Hit Die: d${cls.hit_die}`);
    lines.push(`Saving Throws (proficient): ${cls.saves.join(", ")}`);
  }
  lines.push(`Passive Perception: ${10 + abilityMod(ab.WIS || 10)}`);
  lines.push("");

  if (ch.cls === "Warlock") {
    const [n, sl] = WARLOCK_SLOTS[level - 1];
    lines.push(`Spell Slots: ${n} × Level ${sl} Pact slots`);
  } else if (cls && FULL_CASTERS.has(ch.cls)) {
    const slots = FULL_CASTER_SLOTS[level - 1];
    lines.push(`Spell Slots: ${slots.map((n,i)=>`${n}×L${i+1}`).join("  ")}`);
  } else if (cls && HALF_CASTERS.has(ch.cls)) {
    const slots = HALF_CASTER_SLOTS[level - 1];
    if (slots.length) lines.push(`Spell Slots: ${slots.map((n,i)=>`${n}×L${i+1}`).join("  ")}`);
  }
  lines.push("");
  lines.push("── Skills ──────────────────────────────────────");
  const skills = [
    ["Acrobatics","DEX"],["Animal Handling","WIS"],["Arcana","INT"],["Athletics","STR"],
    ["Deception","CHA"],["History","INT"],["Insight","WIS"],["Intimidation","CHA"],
    ["Investigation","INT"],["Medicine","WIS"],["Nature","INT"],["Perception","WIS"],
    ["Performance","CHA"],["Persuasion","CHA"],["Religion","INT"],["Sleight of Hand","DEX"],
    ["Stealth","DEX"],["Survival","WIS"],
  ];
  const bgSkillsExport = BG_SKILLS[ch.background] || [];
  const allSkillProfsExport = new Set([...(ch.skill_profs || []), ...bgSkillsExport]);
  skills.forEach(([name, attr]) => {
    const prof = allSkillProfsExport.has(name);
    const total = abilityMod(ab[attr] || 10) + (prof ? pb : 0);
    lines.push(`  ${name.padEnd(20)} ${modStr(total).padStart(3)}${prof ? ' ✦' : ''}`);
  });
  // Proficiencies
  const cp = CLASS_PROFS[ch.cls];
  const bgd = BG_DATA[ch.background];
  if (cp) {
    lines.push("");
    lines.push("── Proficiencies ───────────────────────────────");
    lines.push(`  Armor:   ${cp.armor.length ? cp.armor.join(", ") : "None"}`);
    lines.push(`  Weapons: ${cp.weapons.join(", ")}`);
    const tools = [...(cp.tools||[]), ...(bgd?.tools||[])];
    if (tools.length) lines.push(`  Tools:   ${tools.join(", ")}`);
  }
  // Background
  if (bgd) {
    lines.push("");
    lines.push(`── Background: ${ch.background} ─────────────────────────`);
    lines.push(`  Ability bonus: +2/+1 or +1/+1/+1 to ${bgd.ab.join(", ")}`);
    lines.push(`  Feat: ${bgd.feat}`);
  }
  // Species traits
  const sp = SPECIES_TRAITS[ch.species];
  if (sp) {
    lines.push("");
    lines.push(`── Species Traits: ${ch.species} (${sp.size}, ${sp.speed}) ───────`);
    sp.traits.forEach(t => lines.push(`  ${t.name}: ${t.desc}`));
  }
  if (ch.equipment) { lines.push(""); lines.push("── Equipment ───────────────────────────────────"); lines.push(ch.equipment); }
  if (ch.notes)     { lines.push(""); lines.push("── Notes ───────────────────────────────────────"); lines.push(ch.notes); }
  lines.push("");
  lines.push("── Placeholders (non-SRD content) ──────────────");
  if (!ch.species_srd && ch.species) lines.push(`  Species '${ch.species}': traits not from SRD`);
  if (!ch.cls_srd && ch.cls)         lines.push(`  Class '${ch.cls}': features not from SRD`);
  if (ch.subclass)                   lines.push(`  Subclass '${ch.subclass}': features not from SRD`);
  if (!ch.background_srd && ch.background) lines.push(`  Background '${ch.background}': details not from SRD`);
  lines.push("");
  lines.push("Generated by D&D 5e Rules Engine · SRD 5.2.1 content");
  lines.push("SRD licensed under CC-BY-4.0 by Wizards of the Coast");

  const blob = new Blob([lines.join("\\n")], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${(ch.name || "character").replace(/\\s+/g, "_")}.txt`;
  a.click();
}

// ── Utilities ─────────────────────────────────────────────────────────────────
function esc(s) { return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }
function stripMd(s) { return String(s || "").replace(/[*_`<>]+|<mark>|<\\/mark>/g, "").trim(); }

render();
</script>
</body>
</html>
"""
