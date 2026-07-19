import React, { useState, useEffect } from 'react';
import { 
  FolderOpen, Image as ImageIcon, Download, RefreshCw, FileJson, ZoomIn
} from 'lucide-react';

export default function Gallery() {
  const [dataset, setDataset] = useState([]);
  const [loading, setLoading] = useState(true);
  const [selectedSubject, setSelectedSubject] = useState(null);

  const fetchDataset = async () => {
    setLoading(true);
    try {
      const response = await fetch('/api/dataset');
      if (response.ok) {
        const data = await response.json();
        setDataset(data);
        if (data.length > 0 && !selectedSubject) {
          setSelectedSubject(data[0]);
        }
      }
    } catch (err) {
      console.error("Failed to load dataset gallery:", err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDataset();
  }, []);

  const selectSubject = (subj) => {
    setSelectedSubject(subj);
  };

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="flex justify-between items-center mb-6">
        <h2 className="text-2xl font-bold text-cyan-400">Structured Dataset Explorer</h2>
        <button 
          onClick={fetchDataset}
          className="bg-slate-800 hover:bg-slate-700 text-slate-200 py-1.5 px-3 rounded-lg border border-slate-700/50 flex items-center gap-2 text-xs font-semibold"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh
        </button>
      </div>

      {loading ? (
        <div className="grid grid-cols-1 md:grid-cols-12 gap-8">
          <div className="md:col-span-4 glass-panel h-64 rounded-2xl border border-slate-700/30 animate-pulse" />
          <div className="md:col-span-8 glass-panel h-84 rounded-2xl border border-slate-700/30 animate-pulse" />
        </div>
      ) : dataset.length === 0 ? (
        <div className="glass-panel rounded-2xl p-8 border border-slate-700/30 text-center text-slate-500">
          <FolderOpen className="w-12 h-12 mx-auto mb-3 text-slate-600" />
          <p>The dataset directory is empty. Generate expressions first.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          
          {/* Left panel: Subjects List */}
          <div className="lg:col-span-4 space-y-4">
            <div className="glass-panel rounded-2xl p-4 border border-slate-700/30">
              <h3 className="text-sm font-bold text-slate-400 uppercase tracking-wider mb-3 px-2">Subjects</h3>
              <div className="space-y-2 max-h-[500px] overflow-y-auto pr-1">
                {dataset.map(subj => {
                  const isSelected = selectedSubject?.person_id === subj.person_id;
                  return (
                    <button
                      key={subj.person_id}
                      onClick={() => selectSubject(subj)}
                      className={`w-full text-left p-3 rounded-xl border transition flex items-center justify-between ${
                        isSelected 
                          ? 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30 font-semibold' 
                          : 'bg-slate-950/20 text-slate-400 border-slate-800/80 hover:bg-slate-900/40 hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-center gap-3">
                        <FolderOpen className="w-4 h-4 text-cyan-500" />
                        <span>{subj.person_id}</span>
                      </div>
                      <span className="text-[10px] bg-slate-950 px-2 py-0.5 rounded-full text-slate-500 font-mono">
                        {subj.images.length} files
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Right panel: Subject Files Details */}
          {selectedSubject && (
            <div className="lg:col-span-8 space-y-6">
              <div className="glass-panel rounded-2xl p-6 border border-slate-700/30">
                <div className="flex justify-between items-center mb-6 border-b border-slate-800 pb-4">
                  <div>
                    <h3 className="text-lg font-bold text-slate-200">{selectedSubject.person_id} Dataset</h3>
                    <p className="text-xs text-slate-500 mt-1">Structured augmentations for FER model training.</p>
                  </div>
                  
                  {/* Subject specific JSON download metadata */}
                  <a
                    href={`/api/download/${selectedSubject.person_id}/metadata`}
                    target="_blank"
                    rel="noreferrer"
                    className="bg-slate-800 hover:bg-slate-700 text-slate-300 py-1.5 px-3 rounded-lg border border-slate-700/50 flex items-center gap-2 text-xs font-semibold"
                  >
                    <FileJson className="w-4 h-4 text-cyan-400" />
                    Download metadata.json
                  </a>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 gap-6">
                  {selectedSubject.images.map(filename => {
                    const expression = filename.replace('.jpg', '');
                    const meta = selectedSubject.metadata[expression] || {};
                    const confidence = meta.confidence || 0.0;
                    
                    return (
                      <div 
                        key={filename}
                        className="bg-slate-950/40 border border-slate-800/80 rounded-xl overflow-hidden flex flex-col justify-between group relative"
                      >
                        <img 
                          src={`/static/dataset/${selectedSubject.person_id}/${filename}`}
                          alt={expression}
                          className="aspect-square w-full object-cover" 
                        />
                        
                        <div className="p-3 text-center bg-slate-950/80 border-t border-slate-800">
                          <p className="text-xs font-bold capitalize text-slate-300">{expression}</p>
                          {confidence > 0 && (
                            <p className="text-[10px] text-emerald-400 font-medium mt-0.5">FER: {(confidence * 100).toFixed(1)}%</p>
                          )}
                        </div>

                        {/* Hover Overlay for Metrics */}
                        {meta.metrics && (
                          <div className="absolute inset-0 bg-slate-950/95 flex flex-col justify-center p-4 text-[10px] text-slate-400 space-y-1.5 opacity-0 group-hover:opacity-100 transition-opacity duration-200">
                            <p className="text-xs font-bold text-cyan-400 uppercase tracking-wider border-b border-slate-800 pb-1 mb-2">{expression} metrics</p>
                            <p>SSIM: <span className="text-slate-200 font-semibold">{meta.metrics.ssim.toFixed(3)}</span></p>
                            <p>PSNR: <span className="text-slate-200 font-semibold">{meta.metrics.psnr.toFixed(1)} dB</span></p>
                            <p>LPIPS: <span className="text-slate-200 font-semibold">{meta.metrics.lpips.toFixed(3)}</span></p>
                            <p>Identity similarity: <span className="text-cyan-400 font-semibold">{meta.metrics.identity_similarity.toFixed(3)}</span></p>
                          </div>
                        )}

                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

        </div>
      )}
    </div>
  );
}
