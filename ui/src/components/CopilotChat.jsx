/**
 * CopilotChat — Interactive chat panel.
 * Sends queries with job_id context. Backend injects match state.
 */
import React, { useState, useRef, useEffect } from 'react';
import { sendCopilotQuery } from '../api';

export default function CopilotChat({ jobId, isReady }) {
  const [messages, setMessages] = useState([
    { role: 'assistant', text: '🤖 Hello! I\'m your AI Tactical Analyst. Ask me anything about the match.', suggestions: ['Who will win?', 'Show me the stats', 'What tactics are being used?'] },
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const send = async (query) => {
    if (!query.trim() || !jobId || !isReady) return;
    const q = query.trim();
    setInput('');
    setMessages(prev => [...prev, { role: 'user', text: q }]);
    setLoading(true);

    try {
      const res = await sendCopilotQuery(jobId, q);
      setMessages(prev => [...prev, {
        role: 'assistant',
        text: res.response_text,
        intent: res.intent,
        confidence: res.confidence,
        suggestions: res.suggestions,
      }]);
    } catch (err) {
      setMessages(prev => [...prev, {
        role: 'assistant',
        text: `⚠️ Error: ${err.message}`,
      }]);
    }
    setLoading(false);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      send(input);
    }
  };

  return (
    <div className="panel copilot-panel">
      <div className="panel-header">
        <span className="panel-icon">🤖</span>
        <h2>Copilot Chat</h2>
        {!isReady && <span className="badge badge-warn">Processing...</span>}
      </div>

      <div className="chat-messages">
        {messages.map((msg, i) => (
          <div key={i} className={`chat-msg chat-${msg.role}`}>
            <div className="chat-bubble">
              <pre className="chat-text">{msg.text}</pre>
              {msg.intent && (
                <span className="chat-meta">
                  Intent: {msg.intent} ({(msg.confidence * 100).toFixed(0)}%)
                </span>
              )}
            </div>
            {msg.suggestions?.length > 0 && (
              <div className="chat-suggestions">
                {msg.suggestions.map((s, j) => (
                  <button key={j} className="suggestion-btn" onClick={() => send(s)}>
                    {s}
                  </button>
                ))}
              </div>
            )}
          </div>
        ))}
        {loading && (
          <div className="chat-msg chat-assistant">
            <div className="chat-bubble"><span className="typing">Thinking...</span></div>
          </div>
        )}
        <div ref={endRef} />
      </div>

      <div className="chat-input-row">
        <input
          type="text"
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={isReady ? 'Ask about the match...' : 'Wait for analysis to complete...'}
          disabled={!isReady || loading}
          className="chat-input"
        />
        <button
          onClick={() => send(input)}
          disabled={!isReady || loading || !input.trim()}
          className="chat-send"
        >
          Send
        </button>
      </div>
    </div>
  );
}
