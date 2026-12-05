import { useEffect, useRef, useState } from 'react';
import './App.css';

type Message = { role: 'user' | 'assistant'; content: string };
type Session = { kb?: string; id: string; title: string; messages: Message[] };
type Knowledge = { files: { path: string; size: number }[]; chunks: number; dirty: boolean };
async function requestApi<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败，请检查输入或后端服务');
  return data;
}
const makeSession = (): Session => ({ id: crypto.randomUUID(), title: '新对话', messages: [] });
export default function App() {
  const [sessions, setSessions] = useState<Session[]>(() => {
    try { const value = JSON.parse(localStorage.getItem('knowledge-chats') || '[]'); return Array.isArray(value) && value.length && value.every(s => typeof s.id === 'string' && Array.isArray(s.messages)) ? value : [makeSession()]; } catch { return [makeSession()]; }
  });
  const [kb, setKb] = useState('default');
  const [bases, setBases] = useState<{ id: string; name: string }[]>([{ id: 'default', name: '企业知识库' }]);
  const [creating, setCreating] = useState(false);
  const [baseName, setBaseName] = useState('');
  function api<T>(path: string, options?: RequestInit): Promise<T> {
    return requestApi<T>(`${path}${path.includes('?') ? '&' : '?'}kb=${encodeURIComponent(kb)}`, options);
  }
  const [active, setActive] = useState(sessions[0].id);
  const [tab, setTab] = useState<'chat' | 'files'>('chat');
  const [knowledge, setKnowledge] = useState<Knowledge>({ files: [], chunks: 0, dirty: false });
  const [connected, setConnected] = useState(false);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState('');
  const [notice, setNotice] = useState('');
  const [filter, setFilter] = useState('');
  const [preview, setPreview] = useState<{ path: string; content: string } | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const visibleSessions = sessions.filter(s => (s.kb || 'default') === kb);
  const session = sessions.find(s => s.id === active) || sessions[0];
  useEffect(() => { try { localStorage.setItem('knowledge-chats', JSON.stringify(sessions)); } catch { console.warn('浏览器存储已满，对话无法保存'); } }, [sessions]);
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth' }); }, [session.messages, busy]);
  async function refresh() { try { setKnowledge(await api<Knowledge>('/knowledge')); setConnected(true); } catch (e) { setConnected(false); setNotice(String(e)); } }
  useEffect(() => {
    let cancelled = false;
    requestApi<Knowledge>(`/knowledge?kb=${encodeURIComponent(kb)}`).then(data => { if (!cancelled) { setKnowledge(data); setConnected(true); } }).catch(e => { if (!cancelled) setNotice(String(e)); });
    return () => { cancelled = true; };
  }, [kb]);
  useEffect(() => { requestApi<{ id: string; name: string }[]>('/knowledge-bases').then(setBases).catch(e => setNotice(String(e))); }, []);
  function switchBase(id: string) {
    if (busy) return;
    const existing = sessions.find(s => (s.kb || 'default') === id);
    if (existing) setActive(existing.id);
    else { const s = { ...makeSession(), kb: id }; setSessions(old => [s, ...old]); setActive(s.id); }
    setKb(id); setPreview(null); setNotice(''); setInput(''); setKnowledge({ files: [], chunks: 0, dirty: false });
  }
  async function createBase() {
    if (!baseName.trim() || busy) return;
    setBusy('正在创建知识库');
    try {
      const entry = await requestApi<{ id: string; name: string }>('/knowledge-bases', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: baseName.trim() }) });
      setBases(old => [...old, entry]);
      const s = { ...makeSession(), kb: entry.id }; setSessions(old => [s, ...old]); setActive(s.id); setKb(entry.id); setKnowledge({ files: [], chunks: 0, dirty: false }); setPreview(null); setInput(''); setNotice(''); setFilter(''); setTab('files'); setCreating(false); setBaseName('');
    } catch (e) { setNotice(String(e)); } finally { setBusy(''); }
  }
  function append(id: string, message: Message) { setSessions(old => old.map(s => s.id === id ? { ...s, title: s.messages.length ? s.title : message.content.slice(0, 20), messages: [...s.messages, message] } : s)); }
  async function send(question = input.trim()) {
    if (!question || busy) return;
    const id = session.id;
    append(id, { role: 'user', content: question }); setInput(''); setBusy('正在检索证据并生成回答'); setNotice('');
    try { const result = await api<{ answer: string }>('/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question }) }); append(id, { role: 'assistant', content: result.answer }); }
    catch (e) { setNotice(String(e)); setInput(question); }
    finally { setBusy(''); }
  }
  async function upload(files: FileList | null) {
    if (!files?.length || busy) return;
    setBusy('正在上传文件'); setNotice('');
    try { for (const file of Array.from(files)) { const body = new FormData(); body.append('file', file); setKnowledge(await api<Knowledge>('/files', { method: 'POST', body })); } setNotice('文件已上传，请重建索引后开始查询。'); }
    catch (e) { setNotice(String(e)); await refresh(); }
    finally { setBusy(''); }
  }
  async function rebuild() { setBusy('正在构建知识库，请稍候'); setNotice(''); try { setKnowledge(await api<Knowledge>('/knowledge/rebuild', { method: 'POST' })); setNotice('索引构建完成，聊天已使用最新知识库。'); } catch (e) { setNotice(String(e)); } finally { setBusy(''); } }
  async function remove(path: string) { if (!window.confirm(`将「${path}」移入本地回收目录？重建后不再参与检索。`)) return; setBusy('正在移除文件'); try { setKnowledge(await api<Knowledge>(`/files?path=${encodeURIComponent(path)}`, { method: 'DELETE' })); } catch (e) { setNotice(String(e)); } finally { setBusy(''); } }
  async function view(path: string) { try { const result = await api<{ content: string }>(`/files/content?path=${encodeURIComponent(path)}`); setPreview({ path, content: result.content }); } catch (e) { setNotice(String(e)); } }
  return <div className="workspace">
    <aside className="sidebar">
      <div className="brand"><span className="brand-icon">K</span><div>知屿 <small>LOCAL KNOWLEDGE</small></div></div>
      <button className="new-chat" disabled={!!busy} onClick={() => { const s = { ...makeSession(), kb }; setSessions(old => [s, ...old]); setActive(s.id); setTab('chat'); }}>＋ 开始新对话</button>
      <div className="base-selector"><label htmlFor="knowledge-base">当前知识库</label><select id="knowledge-base" value={kb} disabled={!!busy} onChange={e => switchBase(e.target.value)}>{bases.map(b => <option key={b.id} value={b.id}>{b.name}</option>)}</select><button disabled={!!busy} onClick={() => setCreating(true)}>＋ 新建知识库</button></div><div className="nav-label">工作空间</div>
      <button className={`nav ${tab === 'chat' ? 'selected' : ''}`} onClick={() => setTab('chat')}>◉ 知识问答</button>
      <button className={`nav ${tab === 'files' ? 'selected' : ''}`} onClick={() => setTab('files')}>▤ 知识库文件 <span>{knowledge.files.length}</span></button>
      <div className="nav-label history-label">最近对话 <button disabled={!!busy} onClick={() => { if (window.confirm('清空当前知识库的聊天记录？')) { const s = makeSession(); setSessions(old => [...old.filter(item => (item.kb || 'default') !== kb), { ...s, kb }]); setActive(s.id); } }}>清空</button></div>
      <div className="history">{visibleSessions.map(s => <button key={s.id} className={active === s.id && tab === 'chat' ? 'active' : ''} onClick={() => { setActive(s.id); setTab('chat'); }}>{s.title}</button>)}</div>
      <div className="local-card"><b>你的本地工作空间</b><p>文件保存在本机 · 对话保存在浏览器</p><small>回答生成会调用已配置的模型 API</small></div>
    </aside>
    <main className="main-panel">
      <header className="topbar"><div><strong>{tab === 'chat' ? '知识问答' : '知识库'}</strong><span> / {bases.find(b => b.id === kb)?.name}</span></div><button className="connection" onClick={() => void refresh()}>{connected ? '● 服务已连接' : '○ 连接服务'}</button></header>
      {(notice || busy || knowledge.dirty) && <div className="banner" role="status">{busy || notice || '文件有更新，请重建索引以同步知识库。'}{!busy && <button onClick={() => setNotice('')}>×</button>}</div>}
      {tab === 'chat' ? <>
        <div className="chat-scroll">
          {!session.messages.length ? <div className="welcome"><div className="hero-icon">✦</div><div className="eyebrow">让知识触手可及</div><h1>与自己的知识对话</h1><p>从文档中寻找答案，让每一个问题都有据可循。</p><div className="suggestions">{['出差住宿报销标准是什么？', '请假需要经过哪些审批？', '公司的信息安全要求有哪些？'].map(q => <button key={q} disabled={!!busy} onClick={() => void send(q)}><span>✧</span>{q}</button>)}</div><button className="text-button" onClick={() => setTab('files')}>先上传我的知识文档</button></div> : <div className="messages">{session.messages.map((m, i) => <article className={`message ${m.role}`} key={i}><span className="avatar">{m.role === 'user' ? '我' : '✦'}</span><div><b>{m.role === 'user' ? '你' : '知屿助手'}</b><p>{m.content}</p>{m.role === 'assistant' && <button className="text-button" onClick={() => void navigator.clipboard.writeText(m.content).then(() => setNotice('回答已复制')).catch(() => setNotice('无法访问剪贴板'))}>复制回答</button>}</div></article>)}{busy && <div className="thinking">✦ {busy}…</div>}<div ref={bottom} /></div>}
        </div>
        <div className="composer-wrap"><form className="composer" onSubmit={e => { e.preventDefault(); void send(); }}><textarea aria-label="输入问题" placeholder="向知识库提问…" value={input} maxLength={10000} disabled={!!busy} onChange={e => setInput(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void send(); } }} /><div className="composer-footer"><button type="button" onClick={() => setTab('files')}>▤ {knowledge.files.length} 个知识文件</button><button className="send" disabled={!!busy || !input.trim()} type="submit">发送</button></div></form><p className="footnote">Enter 发送 · Shift + Enter 换行 · 每次提问独立检索，历史仅用于展示</p></div>
      </> : <section className="library"><div className="page-heading"><div><div className="eyebrow">KNOWLEDGE LIBRARY</div><h1>管理你的知识来源</h1><p>导入文档，构建索引，让知识成为答案。</p></div><button className="primary" disabled={!!busy || !knowledge.files.length} onClick={() => void rebuild()}>重建索引</button></div><div className="stats"><div><b>{knowledge.files.length}</b><span>知识文件</span></div><div><b>{knowledge.chunks}</b><span>已索引分块</span></div><div><b>{knowledge.dirty ? '待同步' : '已就绪'}</b><span>当前索引状态</span></div></div><label className={`upload ${busy ? 'disabled' : ''}`} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); void upload(e.dataTransfer.files); }}><span>＋</span><b>拖入文档，或点击选择文件</b><p>支持 UTF-8 编码的 .md / .txt · 单文件最大 10 MB · 可批量上传</p><input aria-label="上传知识文件" type="file" multiple accept=".md,.txt" disabled={!!busy} onChange={e => { void upload(e.target.files); e.target.value = ''; }} /></label><div className="file-heading"><h2>全部文档</h2><input aria-label="搜索文件" placeholder="搜索文件名…" value={filter} onChange={e => setFilter(e.target.value)} /></div><div className="file-list">{knowledge.files.filter(f => f.path.toLowerCase().includes(filter.toLowerCase())).map(f => <div className="file-row" key={f.path}><span className="file-icon">文</span><div className="file-info"><b>{f.path.split('/').pop()}</b><small>{f.path} · {(f.size / 1024).toFixed(1)} KB</small></div><button disabled={!!busy} onClick={() => void view(f.path)}>预览</button><button className="danger" disabled={!!busy} onClick={() => void remove(f.path)}>移除</button></div>)}{!knowledge.files.length && <p className="empty-files">还没有文档，上传第一个文件开始构建。</p>}</div></section>}
    </main>
    {creating && <div className="modal-backdrop"><form className="create-modal" onSubmit={e => { e.preventDefault(); void createBase(); }}><h2>新建知识库</h2><p>文件、索引和聊天记录独立保存。</p><input autoFocus aria-label="知识库名称" maxLength={60} placeholder="例如：学习笔记、项目文档" value={baseName} onChange={e => setBaseName(e.target.value)} /><div><button type="button" disabled={!!busy} onClick={() => setCreating(false)}>取消</button><button className="primary" disabled={!!busy || !baseName.trim()}>创建知识库</button></div></form></div>}
    {preview && <div className="modal-backdrop" onClick={() => setPreview(null)}><section className="modal" role="dialog" aria-modal="true" aria-label="文档预览" onClick={e => e.stopPropagation()}><header><b>{preview.path}</b><button autoFocus onClick={() => setPreview(null)}>关闭</button></header><pre>{preview.content}</pre></section></div>}
  </div>;
}
