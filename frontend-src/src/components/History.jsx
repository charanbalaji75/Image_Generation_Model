import React, { useState, useEffect } from 'react';
import { 
  Trash2, Download, RefreshCw, Calendar, User, Eye, ChevronDown, ChevronUp, AlertCircle
} from 'lucide-react';

export default function History({ onRegenerate }) {
  const [sessions, setSessions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [expandedSession, setExpandedSession] = useState(null);

  const fetchHistory = async () => {
    setLoading(true);
    try {
      const response = await fetch('/api/history');
      if (response.ok) {
        const data = await response.json();
        setSessions(data);
      }
    } catch (err) {
      console.error("Failed to load history:", err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  const deleteSession = async (sessionId, e) => {
    e.stopPropagation();
    if (!confirm("Are you sure you want to delete this session? This will remove all files on disk.")) return;
    
    try {
      const response = await fetch(`/api/history/${sessionId}`, { method: 'DELETE' });
      if (response.ok) {
        setSessions(sessions.filter(s => s.session_id !== sessionId));
        if (expandedSession === sessionId) setExpandedSession(null);
      }
    } catch (err) {
      alert("Failed to delete session: " + err.message);
    }
  };

  const downloadZip = (sessionId, personId, e) => {
    e.stopPropagation();
    window.location.href = `/api/download/${sessionId}/zip`;
  };

  const downloadMetadata = (sessionId, e) => {
    e.stopPropagation();
    window.location.href = `/api/download/${sessionId}/metadata`;
  };

  const formatDate = (timestamp) => {
    return new Date(timestamp * 1000).toLocaleString();
  };

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="flex justify-between items-center mb-6">
        <h2 className="text-2xl font-bold text-cyan-400">Inference History Logs</h2>
        <button 
          onClick={fetchHistory}
          className="bg-slate-800 hover:bg-slate-700 text-slate-200 py-1.5 px-3 rounded-lg border border-slate-700/50 flex items-center gap-2 text-xs font-semibold"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh
        </button>
      </div>

      {loading ? (
        <div className="grid grid-cols-1 gap-4">
          {[1, 2].map(n => (
            <div key={n} className="glass-panel rounded-2xl p-6 border border-slate-700/30 animate-pulse h-28" />
          ))}
        </div>
      ) : sessions.length === 0 ? (
        <div className="glass-panel rounded-2xl p-8 border border-slate-700/30 text-center text-slate-500">
          <Calendar className="w-12 h-12 mx-auto mb-3 text-slate-600" />
          <p>No history entries found. Synthesize a subject first.</p>
        </div>
      ) : (
        <div className="space-y-4">
          {sessions.map(session => {
            const isExpanded = expandedSession === session.session_id;
            const exprCount = Object.keys(session.expressions).length;
            
            return (
              <div 
                key={session.session_id}
                className="glass-panel rounded-2xl border border-slate-700/40 hover:border-slate-700 transition duration-200 overflow-hidden cursor-pointer"
                onClick={() => setExpandedSession(isExpanded ? null : session.session_id)}
              >
                
                {/* Header overview row */}
                <div className="p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 select-none">
                  <div className="flex items-center gap-4">
                    <img 
                      src={session.original_image} 
                      alt="Original" 
                      className="w-12 h-12 rounded-lg object-cover border border-slate-800 bg-slate-950" 
                    />
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-bold text-slate-200">{session.person_id}</span>
                        <span className="text-[10px] font-mono text-slate-500">{session.session_id.substring(0, 8)}...</span>
                      </div>
                      <div className="flex items-center gap-4 text-xs text-slate-400 mt-1">
                        <span className="flex items-center gap-1"><Calendar className="w-3.5 h-3.5" /> {formatDate(session.timestamp)}</span>
                        <span>{exprCount} expression(s) generated</span>
                      </div>
                    </div>
                  </div>

                  {/* Action buttons */}
                  <div className="flex items-center gap-3">
                    <button 
                      onClick={(e) => downloadMetadata(session.session_id, e)}
                      title="Download Metadata JSON"
                      className="bg-slate-900/60 hover:bg-slate-900 text-slate-400 hover:text-slate-200 p-2 rounded-lg border border-slate-800 transition"
                    >
                      <User className="w-4 h-4" />
                    </button>
                    <button 
                      onClick={(e) => downloadZip(session.session_id, session.person_id, e)}
                      title="Download ZIP Dataset"
                      className="bg-slate-900/60 hover:bg-slate-900 text-slate-400 hover:text-slate-200 p-2 rounded-lg border border-slate-800 transition flex items-center gap-1.5 text-xs font-semibold px-3"
                    >
                      <Download className="w-4 h-4 text-cyan-400" />
                      Dataset ZIP
                    </button>
                    <button 
                      onClick={(e) => deleteSession(session.session_id, e)}
                      title="Delete Session"
                      className="bg-rose-500/5 hover:bg-rose-500/10 text-rose-400/80 hover:text-rose-400 p-2 rounded-lg border border-rose-500/10 transition"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                    <div className="text-slate-500 pl-2">
                      {isExpanded ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
                    </div>
                  </div>
                </div>

                {/* Expanded Details Grid */}
                {isExpanded && (
                  <div className="px-5 pb-5 pt-2 border-t border-slate-800/80 bg-slate-950/20 cursor-default" onClick={(e) => e.stopPropagation()}>
                    <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-4 mt-2">
                      {Object.entries(session.expressions).map(([expr, detail]) => (
                        <div key={expr} className="bg-slate-950/60 rounded-xl border border-slate-800 overflow-hidden flex flex-col justify-between group relative">
                          <img 
                            src={detail.image_path} 
                            alt={expr} 
                            className="aspect-square w-full object-cover" 
                          />
                          <div className="p-2.5 text-center bg-slate-950/80">
                            <p className="text-[11px] font-semibold capitalize text-slate-300">{expr}</p>
                            <p className="text-[10px] text-emerald-400 font-medium mt-0.5">{(detail.confidence * 100).toFixed(1)}%</p>
                          </div>
                          
                          {/* Single Image Download Overlay */}
                          <a
                            href={`/api/download/${session.session_id}/${expr}`}
                            download
                            className="absolute top-2 right-2 bg-slate-900/90 text-cyan-400 p-1.5 rounded border border-slate-700 opacity-0 group-hover:opacity-100 transition duration-150"
                            title={`Download ${expr} image`}
                          >
                            <Download className="w-3.5 h-3.5" />
                          </a>
                        </div>
                      ))}
                    </div>

                    {/* Quality Log Footer */}
                    <div className="mt-4 p-3 rounded-lg bg-slate-900/40 border border-slate-800/60 flex flex-wrap gap-x-8 gap-y-1 text-xs text-slate-500">
                      <span>Blur score: {session.quality.blur_score?.toFixed(1) || 'N/A'}</span>
                      <span>Brightness: {session.quality.brightness?.toFixed(1) || 'N/A'}</span>
                      <span>Yaw angle: {session.quality.yaw_deg?.toFixed(1) || 0}°</span>
                      <span>Pitch angle: {session.quality.pitch_deg?.toFixed(1) || 0}°</span>
                    </div>
                  </div>
                )}

              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
