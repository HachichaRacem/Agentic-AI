import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  Activity, ArrowDown, ArrowUp, BookOpen, Check, ChevronDown, ChevronRight,
  CircleHelp, Cpu, ExternalLink, FileText, Layers3, Link2, LoaderCircle,
  Menu, MessageSquare, Plus, Radio, Settings2, ShieldCheck, Sparkles, Wifi,
  X, Zap,
} from 'lucide-react'

const HISTORY_KEY = 'iot-agent-conversations'
const ACTIVE_HISTORY_KEY = 'iot-agent-active-conversation'

function loadHistory() {
  try {
    const stored = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]')
    return Array.isArray(stored) ? stored.filter((item) => item && item.id && Array.isArray(item.messages)) : []
  } catch {
    return []
  }
}

function conversationTitle(question) {
  const title = question.replace(/\s+/g, ' ').trim()
  return title.length > 42 ? `${title.slice(0, 39)}…` : title
}

function formatConversationDate(timestamp) {
  const date = new Date(timestamp)
  if (Number.isNaN(date.getTime())) return ''
  const today = new Date()
  if (date.toDateString() === today.toDateString()) {
    return date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
  }
  return date.toLocaleDateString([], { month: 'short', day: 'numeric' })
}

const starterPrompts = [
  { icon: Cpu, title: 'ESP32 deep dive', text: 'How does the ESP32 handle Wi-Fi and Bluetooth coexistence?' },
  { icon: Radio, title: 'Compare protocols', text: 'When should I use MQTT QoS 1 versus QoS 2?' },
  { icon: Zap, title: 'RTOS fundamentals', text: 'Explain how task priorities and scheduling work in FreeRTOS.' },
  { icon: Layers3, title: 'Explore the library', text: 'What does the knowledge base say about I²C bus pull-up resistors?' },
]

function App() {
  const [conversations, setConversations] = useState(loadHistory)
  const [activeConversationId, setActiveConversationId] = useState(() => {
    const savedId = localStorage.getItem(ACTIVE_HISTORY_KEY)
    const history = loadHistory()
    return history.some((item) => item.id === savedId) ? savedId : history[0]?.id || null
  })
  const [url, setUrl] = useState(() => localStorage.getItem('ollama-url') || '')
  const [topK, setTopK] = useState(3)
  const [verify, setVerify] = useState(false)
  const [apiKey, setApiKey] = useState('')
  const [connected, setConnected] = useState(false)
  const [connection, setConnection] = useState(null)
  const [connectionBusy, setConnectionBusy] = useState(false)
  const [connectionError, setConnectionError] = useState('')
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [busyConversationId, setBusyConversationId] = useState(null)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [helpTopic, setHelpTopic] = useState(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [copied, setCopied] = useState(-1)
  const scrollRef = useRef(null)
  const inputRef = useRef(null)
  const messages = conversations.find((item) => item.id === activeConversationId)?.messages || []

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(conversations))
      if (activeConversationId) localStorage.setItem(ACTIVE_HISTORY_KEY, activeConversationId)
      else localStorage.removeItem(ACTIVE_HISTORY_KEY)
    } catch (error) {
      console.warn('Could not save conversation history in this browser.', error)
    }
  }, [conversations, activeConversationId])

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, busy])

  async function connect() {
    if (!url.trim()) {
      setConnectionError('Add your Kaggle ngrok URL to connect.')
      return
    }
    setConnectionBusy(true)
    setConnectionError('')
    setConnected(false)
    try {
      const response = await fetch('/api/connect', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ollama_url: url.trim() }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Connection failed. Check your URL and try again.')
      localStorage.setItem('ollama-url', url.trim())
      setUrl(url.trim())
      setConnection(data)
      setConnected(true)
    } catch (error) {
      setConnectionError(error.message || 'Unable to reach the RAG API. Is the backend running?')
    } finally {
      setConnectionBusy(false)
    }
  }

  async function sendMessage(text = input) {
    const question = text.trim()
    if (!question || busy) return
    if (!url.trim()) {
      setConnectionError('Connect your Kaggle model first, then ask away.')
      setSettingsOpen(true)
      return
    }
    setInput('')
    const turnId = Date.now()
    const conversationId = activeConversationId || `${turnId}-${Math.random().toString(36).slice(2, 8)}`
    const userMessage = { id: turnId, role: 'user', content: question }
    setActiveConversationId(conversationId)
    setConversations((current) => {
      const existing = current.find((item) => item.id === conversationId)
      const updated = existing
        ? current.map((item) => item.id === conversationId
          ? { ...item, title: item.messages.length ? item.title : conversationTitle(question), updatedAt: new Date().toISOString(), messages: [...item.messages, userMessage] }
          : item)
        : [...current, { id: conversationId, title: conversationTitle(question), createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), messages: [userMessage] }]
      return updated.sort((a, b) => new Date(b.updatedAt).getTime() - new Date(a.updatedAt).getTime())
    })
    setBusy(true)
    setBusyConversationId(conversationId)
    try {
      const response = await fetch('/api/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ollama_url: url.trim(), question, top_k: topK,
          verify, openrouter_api_key: verify ? apiKey : null,
        }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Something went wrong while answering.')
      appendMessage(conversationId, { id: turnId + 1, role: 'assistant', ...data })
    } catch (error) {
      appendMessage(conversationId, {
        id: turnId + 1, role: 'error', content: error.message || 'Could not reach the RAG service.',
      })
    } finally {
      setBusy(false)
      setBusyConversationId(null)
      inputRef.current?.focus()
    }
  }

  function appendMessage(conversationId, message) {
    setConversations((current) => current
      .map((item) => item.id === conversationId
        ? { ...item, updatedAt: new Date().toISOString(), messages: [...item.messages, message] }
        : item)
      .sort((a, b) => new Date(b.updatedAt).getTime() - new Date(a.updatedAt).getTime()))
  }

  function resetChat() {
    setActiveConversationId(null)
    setInput('')
    setSidebarOpen(false)
  }

  function openConversation(id) {
    setActiveConversationId(id)
    setInput('')
    setSidebarOpen(false)
  }

  async function copyAnswer(content, id) {
    await navigator.clipboard.writeText(content)
    setCopied(id)
    window.setTimeout(() => setCopied(-1), 1600)
  }

  const hasMessages = messages.length > 0

  return (
    <div className="app-shell">
      {sidebarOpen && <button className="mobile-scrim" aria-label="Close menu" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="brand-row">
          <div className="brand-mark"><span /><span /><span /></div>
          <div className="brand-copy"><strong>IoT Agent</strong><span>ENGINEERING INTELLIGENCE</span></div>
          <button className="icon-btn mobile-close" aria-label="Close menu" onClick={() => setSidebarOpen(false)}><X size={18} /></button>
        </div>

        <button className="new-chat-btn" onClick={resetChat}><Plus size={17} strokeWidth={2.2} /> New conversation <span className="shortcut">⌘ K</span></button>

        <div className="side-label">YOUR WORKSPACE</div>
        <button className="nav-item active"><MessageSquare size={16} /><span>AI assistant</span><span className="nav-live" /></button>
        <div className="side-divider" />

        <div className="history-section">
          <div className="history-heading"><span className="side-label">RECENT CONVERSATIONS</span><span>{conversations.length}</span></div>
          {conversations.length === 0 ? (
            <p className="history-empty">Your chats will appear here.</p>
          ) : (
            <div className="history-list">
              {conversations.slice(0, 12).map((conversation) => (
                <button
                  className={`history-item ${conversation.id === activeConversationId ? 'history-item-active' : ''}`}
                  key={conversation.id}
                  onClick={() => openConversation(conversation.id)}
                  title={conversation.title}
                >
                  <MessageSquare size={13} />
                  <span>{conversation.title || 'New conversation'}</span>
                  <time>{formatConversationDate(conversation.updatedAt)}</time>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="sidebar-bottom">
          <div className="model-card">
            <div className="model-icon"><Cpu size={16} /></div>
            <div className="model-text"><strong>Llama 3.2 · 3B</strong><span>Hosted on Kaggle</span></div>
            <span className={`status-dot ${connected ? 'is-online' : ''}`} />
          </div>
          <div className="profile-row"><div className="avatar">IO</div><div className="profile-name"><strong>IoT Agent</strong><span>Local workspace</span></div><button className="icon-btn" onClick={() => setSettingsOpen(true)} aria-label="Settings"><Settings2 size={17} /></button></div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <button className="icon-btn mobile-menu" onClick={() => setSidebarOpen(true)} aria-label="Open menu"><Menu size={19} /></button>
          <div className="breadcrumb"><span>IoT Agent</span><ChevronRight size={14} /><strong>AI assistant</strong></div>
          <div className="topbar-right">
            <button className={`connection-pill ${connected ? 'connected' : ''}`} onClick={() => setSettingsOpen(true)}>
              <span className="connection-indicator" />{connected ? 'Model connected' : 'Connect model'}<ChevronDown size={13} />
            </button>
            <div className="topbar-divider" />
            <button className="help-btn" title="About IoT Agent" aria-label="About IoT Agent" onClick={() => setHelpTopic('assistant')}><CircleHelp size={17} /></button>
          </div>
        </header>

        {!hasMessages ? (
          <div className="welcome-screen">
            <div className="prompt-grid">
              {starterPrompts.map(({ icon: Icon, title, text }) => (
                <button className="prompt-card" key={title} onClick={() => sendMessage(text)}>
                  <span className="prompt-icon"><Icon size={17} /></span>
                  <span className="prompt-title">{title}</span>
                  <span className="prompt-text">{text}</span>
                  <ArrowUp className="prompt-arrow" size={15} />
                </button>
              ))}
            </div>
            <div className="welcome-footnote"><ShieldCheck size={15} /> Answers grounded in your indexed documents <span>·</span> Sources included</div>
            <Composer input={input} setInput={setInput} onSend={() => sendMessage()} busy={busy} inputRef={inputRef} />
          </div>
        ) : (
          <>
            <div className="conversation" ref={scrollRef}>
              <div className="conversation-inner">
                <div className="conversation-heading"><span className="conversation-tag"><Sparkles size={13} /> IOT AGENT</span><span className="conversation-date">{formatConversationDate(conversations.find((item) => item.id === activeConversationId)?.updatedAt) || 'TODAY'}</span></div>
                {messages.map((message) => message.role === 'user' ? (
                  <div className="user-row" key={message.id}><div className="user-bubble">{message.content}</div></div>
                ) : message.role === 'error' ? (
                  <div className="error-message" key={message.id}><Activity size={16} /><span>{message.content}</span><button onClick={() => setSettingsOpen(true)}>Check connection</button></div>
                ) : (
                  <article className="assistant-message" key={message.id}>
                    <div className="assistant-avatar"><div className="brand-mark small"><span /><span /><span /></div></div>
                    <div className="answer-column">
                      <div className="answer-meta"><strong>IoT Agent</strong><span>·</span><span>Llama 3.2 3B</span>{message.verified && <span className="verified-badge"><ShieldCheck size={12} /> Verified</span>}</div>
                      <div className="markdown-body"><ReactMarkdown remarkPlugins={[remarkGfm]}>{message.answer}</ReactMarkdown></div>
                      {message.draft && <details className="draft-details"><summary>View original model draft</summary><div className="markdown-body"><ReactMarkdown remarkPlugins={[remarkGfm]}>{message.draft}</ReactMarkdown></div></details>}
                      {message.sources?.length > 0 && <Sources sources={message.sources} />}
                      <div className="answer-actions"><button onClick={() => copyAnswer(message.answer, message.id)}>{copied === message.id ? <Check size={14} /> : <FileText size={14} />}{copied === message.id ? 'Copied' : 'Copy answer'}</button><span className="answer-action-dot" /><span>{message.sources?.length || 0} sources</span></div>
                    </div>
                  </article>
                ))}
                {busy && activeConversationId === busyConversationId && <div className="assistant-message loading-row"><div className="assistant-avatar"><div className="brand-mark small"><span /><span /><span /></div></div><div className="loading-copy"><div className="answer-meta"><strong>IoT Agent</strong><span>·</span><span>Searching your library</span></div><div className="thinking-indicator"><LoaderCircle size={15} className="spin" /><span>Retrieving context and drafting an answer</span><span className="thinking-dots"><i /><i /><i /></span></div></div></div>}
              </div>
            </div>
            <div className="composer-dock"><div className="composer-context"><span><BookOpen size={13} /> Embedded & IoT library</span><button onClick={() => setSettingsOpen(true)}><Settings2 size={13} /> {topK} sources <ChevronDown size={12} /></button></div><Composer input={input} setInput={setInput} onSend={() => sendMessage()} busy={busy} inputRef={inputRef} /></div>
          </>
        )}
      </main>

      {settingsOpen && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setSettingsOpen(false) }}>
        <section className="settings-modal" role="dialog" aria-modal="true" aria-labelledby="settings-title">
          <div className="modal-header"><div><div className="modal-kicker">CONNECTION SETTINGS</div><h2 id="settings-title">Your AI workspace</h2><p>Connect the model running in your Kaggle notebook.</p></div><button className="icon-btn modal-close" onClick={() => setSettingsOpen(false)} aria-label="Close settings"><X size={18} /></button></div>
          <div className="modal-section"><label htmlFor="ollama-url">Kaggle Ollama endpoint <span>Required</span></label><div className="url-input-wrap"><Link2 size={16} /><input id="ollama-url" value={url} onChange={(event) => { setUrl(event.target.value); setConnected(false); setConnectionError('') }} onKeyDown={(event) => event.key === 'Enter' && connect()} placeholder="https://your-tunnel.ngrok-free.app" /><ExternalLink size={14} /></div><div className="field-hint">Paste the public ngrok URL from your Kaggle session. It is saved only in this browser.</div></div>
          <div className="connection-explainer"><div className="explain-icon"><Wifi size={17} /></div><div><strong>Model stays on Kaggle</strong><p>The browser talks to this app. The app sends prompts to your Ollama endpoint and searches Qdrant on this machine.</p></div></div>
          {connectionError && <div className="connection-error"><Activity size={15} /><span>{connectionError}</span></div>}
          {connection && connected && <div className="connection-success"><Check size={15} /><span>Connected · {connection.points.toLocaleString()} indexed chunks available</span></div>}
          <div className="modal-section tuning-section"><div className="setting-label-row"><label htmlFor="top-k">Retrieved source chunks</label><span className="setting-value">{topK}</span></div><input id="top-k" className="range-input" type="range" min="1" max="6" value={topK} style={{ '--range-value': topK }} onChange={(event) => setTopK(Number(event.target.value))} /><div className="range-ends"><span>Focused · 1</span><span>More context · 6</span></div></div>
          <div className="verify-setting"><div><div className="verify-title"><ShieldCheck size={16} /> Verify answers</div><p>Use DeepSeek via OpenRouter to check the draft against retrieved sources.</p></div><button className={`toggle ${verify ? 'toggle-on' : ''}`} role="switch" aria-checked={verify} onClick={() => setVerify(!verify)}><span /></button></div>
          {verify && <div className="modal-section key-section"><label htmlFor="openrouter-key">OpenRouter API key <span>Needed for verification</span></label><input id="openrouter-key" className="text-input" type="password" value={apiKey} onChange={(event) => setApiKey(event.target.value)} placeholder="sk-or-…" autoComplete="off" /><div className="field-hint">Sent only with your request to the local API; never saved.</div></div>}
          <div className="modal-footer"><button className="text-button" onClick={() => setSettingsOpen(false)}>Close</button><button className="connect-button" onClick={connect} disabled={connectionBusy}>{connectionBusy ? <><LoaderCircle size={15} className="spin" /> Testing…</> : connected ? <><Check size={15} /> Connected</> : <><Wifi size={15} /> Test connection</>}</button></div>
          <div className="api-footnote">API status <span className="api-status-dot" /> Local backend <code>/api</code></div>
        </section>
      </div>}

      {helpTopic && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setHelpTopic(null) }}>
        <section className="help-modal" role="dialog" aria-modal="true" aria-labelledby="help-title">
          <div className="modal-header"><div><div className="modal-kicker">IOT AGENT · HELP</div><h2 id="help-title">How IoT Agent works</h2><p>A retrieval-augmented assistant for your engineering questions.</p></div><button className="icon-btn modal-close" onClick={() => setHelpTopic(null)} aria-label="Close help"><X size={18} /></button></div>
          <div className="help-content"><div className="help-flow"><span>Your question</span><ChevronRight size={14} /><span>Local Qdrant search</span><ChevronRight size={14} /><span>Kaggle-hosted Llama</span></div><div className="help-feature"><Wifi size={17} /><div><strong>Model hosted remotely</strong><p>The local API sends your question to Llama 3.2 3B through your Kaggle/ngrok endpoint. The model is not hosted by this web app.</p></div></div><div className="help-feature"><ShieldCheck size={17} /><div><strong>Grounded answers, optional verification</strong><p>Retrieved passages are provided as context and cited in the response. You can optionally ask DeepSeek via OpenRouter to review the draft answer.</p></div></div><div className="help-note">Conversation history is saved in this browser only. Selecting a past chat restores its visible messages; new questions still go to the model as individual requests.</div></div>
          <div className="modal-footer"><button className="connect-button" onClick={() => setHelpTopic(null)}>Got it</button></div>
        </section>
      </div>}
    </div>
  )
}

function Composer({ input, setInput, onSend, busy, inputRef }) {
  function handleKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); onSend() }
  }
  return <div className="composer"><textarea ref={inputRef} value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={handleKeyDown} placeholder="Ask anything" rows={1} aria-label="Your question" /><div className="composer-bottom"><span className="composer-hint"><span className="kbd">↵</span> to send <span className="composer-hint-sep">·</span> <span className="kbd">⇧ ↵</span> for new line</span><button className={`send-btn ${input.trim() && !busy ? 'send-ready' : ''}`} onClick={onSend} disabled={!input.trim() || busy} aria-label="Send message">{busy ? <LoaderCircle size={16} className="spin" /> : <ArrowDown size={16} />}</button></div></div>
}

function Sources({ sources }) {
  const [open, setOpen] = useState(false)
  return <div className={`sources-panel ${open ? 'sources-open' : ''}`}><button className="sources-toggle" onClick={() => setOpen(!open)}><BookOpen size={14} /><strong>Sources</strong><span className="source-count">{sources.length}</span><span className="sources-toggle-spacer" /><span className="source-preview">{sources.slice(0, 2).map((source) => source.name).join(' · ')}</span>{open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}</button>{open && <div className="source-list">{sources.map((source, index) => <details className="source-item" key={`${source.name}-${index}`}><summary><span className="source-index">{String(index + 1).padStart(2, '0')}</span><FileText size={14} /><strong>{source.name}</strong><ChevronDown size={13} className="source-chevron" /></summary><p>{source.text}</p></details>)}</div>}</div>
}

export default App
