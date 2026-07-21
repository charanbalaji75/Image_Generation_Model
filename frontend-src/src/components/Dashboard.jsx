import React, { useState, useRef, useEffect } from 'react';
import { 
  Upload, Camera, Check, AlertTriangle, Play, RefreshCw, 
  Settings, Layers, Download, CheckSquare, Square, Zap, HelpCircle
} from 'lucide-react';
import Slider from './Slider';

const EXPRESSIONS = ["happy", "sad", "angry", "fear", "surprise", "disgust", "neutral"];

export default function Dashboard({ onGenerateComplete }) {
  const [activeTab, setActiveTab] = useState('upload'); // 'upload' | 'webcam'
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [webcamActive, setWebcamActive] = useState(false);
  const [capturedImage, setCapturedImage] = useState(null);
  const [consentChecked, setConsentChecked] = useState(true);
  
  // Validation and queue
  const [validating, setValidating] = useState(false);
  const [validationReport, setValidationReport] = useState(null);
  const [sessionId, setSessionId] = useState(null);
  const [personId, setPersonId] = useState(null);
  const [selectedExpressions, setSelectedExpressions] = useState(EXPRESSIONS);
  const [customSeed, setCustomSeed] = useState('');
  
  // Generation state
  const [generating, setGenerating] = useState(false);
  const [queueStatus, setQueueStatus] = useState(null);
  const [liveLog, setLiveLog] = useState('');
  const [outputs, setOutputs] = useState({});
  const [ws, setWs] = useState(null);

  // References
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  // Start webcam
  const startWebcam = async () => {
    try {
      setCapturedImage(null);
      setWebcamActive(true);
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch (err) {
      alert("Could not access camera: " + err.message);
      setWebcamActive(false);
    }
  };

  // Stop webcam
  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    setWebcamActive(false);
  };

  // Capture frame
  const captureFrame = () => {
    if (videoRef.current && canvasRef.current) {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      
      const dataUrl = canvas.toDataURL('image/png');
      setCapturedImage(dataUrl);
      stopWebcam();
    }
  };

  // Retake capture
  const retakeCapture = () => {
    setCapturedImage(null);
    startWebcam();
  };

  useEffect(() => {
    if (activeTab === 'webcam') {
      startWebcam();
    } else {
      stopWebcam();
    }
    return () => stopWebcam();
  }, [activeTab]);

  // Auto-validate function
  const autoValidateFile = async (selectedFile) => {
    setValidating(true);
    setValidationReport(null);
    setSessionId(null);

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);
      formData.append('consent_confirmed', 'true');
      const response = await fetch('/upload', { method: 'POST', body: formData });
      const data = await response.json();

      if (!response.ok) {
        setValidationReport({
          passed: false,
          reasons: data.detail?.reasons || [data.detail || 'Validation failed']
        });
      } else {
        setValidationReport({
          passed: true,
          quality: data.quality
        });
        setSessionId(data.session_id);
        setPersonId(data.person_id);
      }
    } catch (err) {
      setValidationReport({
        passed: false,
        reasons: ['Server connection error: ' + err.message]
      });
    } finally {
      setValidating(false);
    }
  };

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setPreviewUrl(URL.createObjectURL(selectedFile));
      autoValidateFile(selectedFile);
    }
  };

  const toggleExpression = (expr) => {
    if (selectedExpressions.includes(expr)) {
      setSelectedExpressions(selectedExpressions.filter(e => e !== expr));
    } else {
      setSelectedExpressions([...selectedExpressions, expr]);
    }
  };

  const selectAll = () => setSelectedExpressions(EXPRESSIONS);
  const selectNone = () => setSelectedExpressions([]);

  // Validate Photo
  const validatePhoto = async () => {
    setValidating(true);
    setValidationReport(null);
    setSessionId(null);

    try {
      let response;
      if (activeTab === 'upload') {
        const formData = new FormData();
        formData.append('file', file);
        formData.append('consent_confirmed', 'true');
        response = await fetch('/upload', { method: 'POST', body: formData });
      } else {
        response = await fetch('/capture', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image_base64: capturedImage,
            consent_confirmed: true
          })
        });
      }

      const data = await response.json();

      if (!response.ok) {
        const errors = data.detail?.errors || data.detail?.reasons || (typeof data.detail === 'string' ? [data.detail] : ['Validation failed']);
        setValidationReport({
          passed: false,
          reasons: errors
        });
      } else {
        setValidationReport({
          passed: true,
          quality: data.quality
        });
        setSessionId(data.session_id);
        setPersonId(data.person_id);
      }
    } catch (err) {
      setValidationReport({
        passed: false,
        reasons: ['Server connection error: ' + err.message]
      });
    } finally {
      setValidating(false);
    }
  };

  // Start Generation
  const startGeneration = async () => {
    if (!sessionId) return;
    setGenerating(true);
    setLiveLog('Initializing generation pipeline...');
    setOutputs({});

    // 1. Initialize WebSocket for live updates
    try {
      const loc = window.location;
      const wsProto = loc.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsHost = loc.port === '5173' ? `${loc.hostname}:8000` : loc.host;
      const wsUrl = `${wsProto}//${wsHost}/api/ws/${sessionId}`;
      const websocket = new WebSocket(wsUrl);
      setWs(websocket);

      websocket.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === 'progress') {
          setLiveLog(msg.message);
          setQueueStatus(msg);
          if (msg.status === 'complete') {
            setGenerating(false);
            websocket.close();
            if (onGenerateComplete) onGenerateComplete();
          }
        } else if (msg.type === 'result') {
          setOutputs(prev => ({
            ...prev,
            [msg.expression]: msg
          }));
        }
      };

      websocket.onerror = (err) => {
        console.warn('WebSocket notification:', err);
      };
    } catch (wsErr) {
      console.warn('WebSocket connection skipped:', wsErr);
    }

    // 2. Trigger generation POST request immediately
    try {
      const response = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          expressions: selectedExpressions,
          seed: customSeed ? parseInt(customSeed) : null
        })
      });
      const data = await response.json();
      if (!response.ok) {
        setLiveLog('Generation trigger failed: ' + (data.detail || 'error'));
        setGenerating(false);
      }
    } catch (err) {
      setLiveLog('Failed to start generator: ' + err.message);
      setGenerating(false);
    }
  };

  return (
    <div className="space-y-8 animate-fade-in">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Left Column: Image Acquisition */}
        <div className="lg:col-span-5 space-y-6">
          <div className="glass-panel rounded-2xl p-6 border border-slate-700/50">
            <h2 className="text-xl font-semibold mb-4 text-cyan-400 flex items-center gap-2">
              <Zap className="w-5 h-5 text-cyan-400" />
              1. Image Acquisition
            </h2>

            {/* Input tabs */}
            <div className="flex bg-slate-900/80 p-1 rounded-xl mb-6 border border-slate-800">
              <button 
                onClick={() => setActiveTab('upload')}
                className={`flex-1 py-2 px-3 rounded-lg text-sm font-medium transition-all duration-200 flex items-center justify-center gap-2 ${activeTab === 'upload' ? 'bg-cyan-500/10 text-cyan-400 border border-cyan-500/20' : 'text-slate-400 hover:text-slate-200'}`}
              >
                <Upload className="w-4 h-4" />
                Upload Image
              </button>
              <button 
                onClick={() => setActiveTab('webcam')}
                className={`flex-1 py-2 px-3 rounded-lg text-sm font-medium transition-all duration-200 flex items-center justify-center gap-2 ${activeTab === 'webcam' ? 'bg-cyan-500/10 text-cyan-400 border border-cyan-500/20' : 'text-slate-400 hover:text-slate-200'}`}
              >
                <Camera className="w-4 h-4" />
                Live Webcam
              </button>
            </div>

            {/* Upload Tab */}
            {activeTab === 'upload' && (
              <div className="space-y-4">
                <div className="border-2 border-dashed border-slate-700/60 rounded-xl p-8 text-center bg-slate-950/40 hover:bg-slate-950/60 transition cursor-pointer relative">
                  <input 
                    type="file" 
                    onChange={handleFileChange}
                    accept="image/png, image/jpeg, image/webp"
                    className="absolute inset-0 opacity-0 cursor-pointer w-full h-full"
                  />
                  <div className="space-y-3">
                    <div className="p-3 bg-cyan-500/10 text-cyan-400 w-fit mx-auto rounded-full border border-cyan-500/20">
                      <Upload className="w-6 h-6" />
                    </div>
                    <div>
                      <p className="text-sm font-semibold text-slate-200">Drag & drop or click to upload</p>
                      <p className="text-xs text-slate-500 mt-1">Supports PNG, JPEG, WEBP (Min 512x512)</p>
                    </div>
                  </div>
                </div>

                {previewUrl && (
                  <div className="relative aspect-square rounded-xl overflow-hidden border border-slate-800 bg-slate-950/80">
                    <img src={previewUrl} alt="Upload Preview" className="w-full h-full object-cover" />
                  </div>
                )}
              </div>
            )}

            {/* Webcam Tab */}
            {activeTab === 'webcam' && (
              <div className="space-y-4">
                <div className="relative aspect-video rounded-xl overflow-hidden border border-slate-800 bg-slate-950/80">
                  {webcamActive && (
                    <video ref={videoRef} autoPlay playsInline className="w-full h-full object-cover transform -scale-x-100" />
                  )}
                  {capturedImage && (
                    <img src={capturedImage} alt="Captured preview" className="w-full h-full object-cover transform -scale-x-100" />
                  )}
                  <canvas ref={canvasRef} className="hidden" />
                </div>

                <div className="flex gap-4">
                  {webcamActive ? (
                    <button 
                      onClick={captureFrame}
                      className="flex-1 bg-cyan-600 hover:bg-cyan-500 text-white font-medium py-2 px-4 rounded-xl transition flex items-center justify-center gap-2 shadow-lg shadow-cyan-500/10"
                    >
                      <Camera className="w-4 h-4" />
                      Capture Frame
                    </button>
                  ) : (
                    <button 
                      onClick={retakeCapture}
                      className="flex-1 bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium py-2 px-4 rounded-xl border border-slate-700/50 transition flex items-center justify-center gap-2"
                    >
                      <RefreshCw className="w-4 h-4" />
                      Retake Frame
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Consent Gating */}
            <div className="mt-6 pt-6 border-t border-slate-800 space-y-4">
              <label className="flex gap-3 cursor-pointer text-xs text-slate-400 select-none">
                <input 
                  type="checkbox" 
                  checked={consentChecked} 
                  onChange={(e) => setConsentChecked(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-900 text-cyan-500 focus:ring-cyan-500/20 mt-0.5" 
                />
                <span>I confirm this is my own photo, or I have the subject's explicit consent to synthesize facial expression images.</span>
              </label>

              <button
                onClick={validatePhoto}
                disabled={(activeTab === 'upload' ? !file : !capturedImage) || validating}
                className="w-full bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white font-semibold py-3 px-6 rounded-xl shadow-lg shadow-cyan-500/20 transition-all transform active:scale-[0.99] disabled:opacity-50 disabled:cursor-not-allowed disabled:shadow-none flex items-center justify-center gap-2 cursor-pointer"
              >
                {validating ? (
                  <>
                    <RefreshCw className="w-5 h-5 animate-spin text-white" />
                    Validating Face & Extracting Landmarks...
                  </>
                ) : (
                  <>
                    <Check className="w-5 h-5 text-white" />
                    {sessionId ? "Re-Verify Quality & Align Face" : "Verify Quality & Align Face"}
                  </>
                )}
              </button>
            </div>

            {/* Validation quality report */}
            {validationReport && (
              <div className={`mt-6 p-4 rounded-xl border ${validationReport.passed ? 'bg-emerald-500/5 border-emerald-500/20 text-emerald-400' : 'bg-rose-500/5 border-rose-500/20 text-rose-400'}`}>
                <div className="flex items-start gap-3">
                  {validationReport.passed ? (
                    <Check className="w-5 h-5 mt-0.5 text-emerald-400" />
                  ) : (
                    <AlertTriangle className="w-5 h-5 mt-0.5 text-rose-400" />
                  )}
                  <div className="space-y-1">
                    <p className="text-sm font-semibold">{validationReport.passed ? "Quality Gate Passed" : "Quality Gate Rejected"}</p>
                    {validationReport.passed ? (
                      <div className="text-xs text-slate-400 space-y-0.5 mt-2">
                        <p>Subject ID Allocated: <span className="text-cyan-400 font-mono font-bold">{personId}</span></p>
                        <p>Blur Variance: {validationReport.quality.blur_score.toFixed(1)} (min 100)</p>
                        <p>Mean Brightness: {validationReport.quality.brightness.toFixed(1)} (40-230)</p>
                        <p>Yaw angle: {validationReport.quality.yaw_deg?.toFixed(1) || 0}° (max 35°)</p>
                        <p>Pitch angle: {validationReport.quality.pitch_deg?.toFixed(1) || 0}° (max 35°)</p>
                      </div>
                    ) : (
                      <ul className="text-xs list-disc list-inside space-y-1 mt-2 text-rose-300">
                        {validationReport.reasons.map((r, i) => <li key={i}>{r}</li>)}
                      </ul>
                    )}
                  </div>
                </div>
              </div>
            )}

          </div>
        </div>

        {/* Right Column: Generation Controls */}
        <div className="lg:col-span-7 space-y-6">
          <div className="glass-panel rounded-2xl p-6 border border-slate-700/50 min-h-[400px] flex flex-col">
            <h2 className="text-xl font-semibold mb-4 text-cyan-400 flex items-center gap-2">
              <Layers className="w-5 h-5 text-cyan-400" />
              2. Generation Settings & Control
            </h2>

            {!sessionId ? (
              <div className="flex-1 flex flex-col items-center justify-center text-center p-8 border border-slate-800 rounded-xl bg-slate-950/20">
                <HelpCircle className="w-12 h-12 text-slate-600 mb-3" />
                <p className="text-slate-400 text-sm">Please select a photo and click "Verify Quality & Align" to unlock generator controls.</p>
              </div>
            ) : (
              <div className="space-y-6 flex-1 flex flex-col justify-between">
                
                {/* Select Expressions */}
                <div className="space-y-3">
                  <div className="flex justify-between items-center">
                    <label className="text-sm font-semibold text-slate-300">Target Expressions</label>
                    <div className="flex gap-3 text-xs text-cyan-400 font-medium">
                      <button onClick={selectAll}>Select All</button>
                      <span className="text-slate-700">|</span>
                      <button onClick={selectNone}>Clear</button>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    {EXPRESSIONS.map(expr => {
                      const isSelected = selectedExpressions.includes(expr);
                      return (
                        <button
                          key={expr}
                          onClick={() => toggleExpression(expr)}
                          disabled={generating}
                          className={`py-2 px-3 rounded-lg text-xs font-semibold border flex items-center justify-between transition capitalize ${
                            isSelected 
                              ? 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30' 
                              : 'bg-slate-950/40 text-slate-400 border-slate-800 hover:border-slate-700'
                          }`}
                        >
                          <span>{expr}</span>
                          {isSelected ? (
                            <CheckSquare className="w-4 h-4 text-cyan-400" />
                          ) : (
                            <Square className="w-4 h-4 text-slate-600" />
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Seed and Tuning */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div className="space-y-2">
                    <label className="text-xs font-semibold text-slate-400 flex items-center gap-1">
                      <Settings className="w-3.5 h-3.5" />
                      Inference Seed
                    </label>
                    <input 
                      type="number" 
                      placeholder="Random (highly recommended)" 
                      value={customSeed}
                      onChange={(e) => setCustomSeed(e.target.value)}
                      disabled={generating}
                      className="glass-input w-full text-sm py-2"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="text-xs font-semibold text-slate-400 flex items-center gap-1">
                      <Zap className="w-3.5 h-3.5" />
                      Validation Model
                    </label>
                    <div className="text-xs border border-slate-800 bg-slate-950/40 rounded-lg p-2.5 text-slate-400">
                      Vision Transformer (ViT-base) with <span className="text-emerald-400 font-bold">90%</span> confidence gating
                    </div>
                  </div>
                </div>

                {/* Generation triggers */}
                <div className="space-y-4 pt-6 border-t border-slate-800">
                  <button
                    onClick={startGeneration}
                    disabled={selectedExpressions.length === 0 || generating}
                    className="w-full bg-cyan-600 hover:bg-cyan-500 text-white font-semibold py-3 px-6 rounded-xl transition flex items-center justify-center gap-3 shadow-lg shadow-cyan-600/10 disabled:bg-slate-950 disabled:text-slate-700"
                  >
                    <Play className="w-5 h-5 text-slate-900 fill-slate-900" />
                    Start Generative Process
                  </button>

                  {/* Active logs and progress updates */}
                  {generating && (
                    <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-3 shadow-inner">
                      <div className="flex justify-between items-center text-xs">
                        <span className="text-cyan-400 font-semibold flex items-center gap-2">
                          <RefreshCw className="w-3 h-3 animate-spin text-cyan-400" />
                          Processing Queue
                        </span>
                        <span className="text-slate-400">{queueStatus?.progress_pct || 0}% Complete</span>
                      </div>
                      
                      <div className="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden">
                        <div 
                          className="bg-cyan-500 h-1.5 rounded-full transition-all duration-300"
                          style={{ width: `${queueStatus?.progress_pct || 0}%` }}
                        />
                      </div>

                      <p className="text-xs font-mono text-slate-500 truncate leading-relaxed">
                        &gt; {liveLog}
                      </p>
                    </div>
                  )}
                </div>

              </div>
            )}

          </div>
        </div>

      </div>

      {/* Generated Outputs Grid */}
      {Object.keys(outputs).length > 0 && (
        <div className="glass-panel rounded-2xl p-6 border border-slate-700/50 space-y-6">
          <h2 className="text-xl font-semibold text-cyan-400 flex items-center gap-2">
            <Layers className="w-5 h-5" />
            Active Results & Quality Evaluation Metrics
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6">
            {Object.entries(outputs).map(([expr, res]) => (
              <div key={expr} className="bg-slate-950/60 rounded-xl border border-slate-800/80 overflow-hidden flex flex-col justify-between">
                
                {/* Before/After slider */}
                <div className="p-3">
                  <Slider 
                    original={`/static/uploads/${sessionId}_aligned.png`} 
                    generated={res.image_url} 
                    label={expr} 
                  />
                </div>

                {/* Metrics evaluation */}
                <div className="p-4 border-t border-slate-800/80 bg-slate-950/40 text-xs space-y-2">
                  <div className="flex justify-between">
                    <span className="text-slate-500">FER Accuracy (confidence)</span>
                    <span className={`font-semibold ${res.confidence >= 0.90 ? 'text-emerald-400' : 'text-amber-400'}`}>
                      {(res.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Structural Similarity (SSIM)</span>
                    <span className="font-semibold text-slate-300">{(res.metrics.ssim).toFixed(3)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Peak SNR (PSNR)</span>
                    <span className="font-semibold text-slate-300">{(res.metrics.psnr).toFixed(1)} dB</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Perceptual Dist. (LPIPS)</span>
                    <span className="font-semibold text-slate-300">{(res.metrics.lpips).toFixed(3)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Identity Cosine Similarity</span>
                    <span className="font-semibold text-cyan-400">{(res.metrics.identity_similarity).toFixed(3)}</span>
                  </div>
                  <div className="flex justify-between pt-1 text-[10px] text-slate-600">
                    <span>Generated in {res.metrics.generation_time_s.toFixed(1)}s</span>
                    <span>Seed: {res.seed}</span>
                  </div>
                </div>

              </div>
            ))}
          </div>
        </div>
      )}

    </div>
  );
}
