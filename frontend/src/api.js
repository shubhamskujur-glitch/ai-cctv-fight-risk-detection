import { useEffect, useRef, useState, useCallback } from 'react';

export const API = '';

export async function api(path, opts = {}) {
  const r = await fetch(API + path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = j.detail || JSON.stringify(j); } catch {}
    throw new Error(msg);
  }
  const ct = r.headers.get('content-type') || '';
  return ct.includes('json') ? r.json() : r.text();
}

export const post = (path, body) => api(path, {
  method: 'POST', headers: body ? { 'Content-Type': 'application/json' } : {}, body: body ? JSON.stringify(body) : undefined,
});

export function usePoll(path, ms = 3000, deps = []) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const load = useCallback(() => api(path).then(d => { setData(d); setError(null); }).catch(e => setError(e.message)), [path]);
  useEffect(() => { load(); if (!ms) return; const t = setInterval(load, ms); return () => clearInterval(t); }, [load, ms, ...deps]);
  return [data, load, error];
}

// Single shared WebSocket with auto-reconnect; components subscribe to message types.
const listeners = new Set();
let socket = null;
let wsState = 'connecting';
const stateListeners = new Set();
function setState(s) { wsState = s; stateListeners.forEach(f => f(s)); }
function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  socket = new WebSocket(`${proto}://${location.host}/ws`);
  socket.onopen = () => setState('online');
  socket.onclose = () => { setState('offline'); setTimeout(connect, 2000); };
  socket.onmessage = ev => { try { const m = JSON.parse(ev.data); listeners.forEach(f => f(m)); } catch {} };
}
connect();
setInterval(() => { try { socket && socket.readyState === 1 && socket.send('ping'); } catch {} }, 20000);

export function useSocket(handler) {
  const ref = useRef(handler);
  ref.current = handler;
  useEffect(() => { const f = m => ref.current(m); listeners.add(f); return () => listeners.delete(f); }, []);
}
export function useSocketState() {
  const [s, set] = useState(wsState);
  useEffect(() => { stateListeners.add(set); return () => stateListeners.delete(set); }, []);
  return s;
}

export const fmtTs = s => {
  s = Math.max(0, s || 0);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = Math.floor(s % 60);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(x).padStart(2, '0')}`;
};
export const fmtTime = t => new Date(t * 1000).toLocaleTimeString();
export const pct = v => `${Math.round((v || 0) * 100)}%`;
