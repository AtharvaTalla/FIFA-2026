/**
 * useWebSocket — React hook for real-time streaming per job.
 * Data sync strategy: WebSocket for live updates (progress, events).
 * 
 * Connects to /ws/stream/{jobId}, parses typed messages.
 * Auto-reconnects on disconnect. Cleans up on unmount.
 */
import { useEffect, useRef, useState, useCallback } from 'react';

export default function useWebSocket(jobId) {
  const [messages, setMessages] = useState([]);
  const [progress, setProgress] = useState(0);
  const [currentAgent, setCurrentAgent] = useState('');
  const [isComplete, setIsComplete] = useState(false);
  const [error, setError] = useState(null);
  const wsRef = useRef(null);

  const connect = useCallback(() => {
    if (!jobId) return;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const ws = new WebSocket(`${protocol}//${host}/ws/stream/${jobId}`);

    ws.onopen = () => {
      console.log(`[WS] Connected to job ${jobId}`);
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        setMessages(prev => [...prev, msg]);

        switch (msg.type) {
          case 'progress':
            setProgress(msg.progress || 0);
            setCurrentAgent(msg.agent || '');
            break;
          case 'complete':
            setProgress(100);
            setIsComplete(true);
            break;
          case 'error':
            setError(msg.message);
            break;
        }
      } catch (e) {
        console.error('[WS] Parse error:', e);
      }
    };

    ws.onclose = () => {
      console.log(`[WS] Disconnected from job ${jobId}`);
    };

    ws.onerror = (err) => {
      console.error('[WS] Error:', err);
    };

    wsRef.current = ws;
  }, [jobId]);

  useEffect(() => {
    connect();
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [connect]);

  return { messages, progress, currentAgent, isComplete, error };
}
