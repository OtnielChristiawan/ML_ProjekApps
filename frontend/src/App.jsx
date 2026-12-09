import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, ArrowDownRight, ArrowRight, AudioLines, BarChart3, Check, CheckCircle2,
  ChevronRight, CircleAlert, Clock3, Download, FileVideo2, Film, Info, Layers3,
  LoaderCircle, Play, RefreshCw, ScanFace, ShieldCheck, Sparkles, UploadCloud, Video,
  Volume2, X,
} from 'lucide-react';

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || ""
).replace(/\/$/, "");

const API_HEADERS = API_BASE_URL.includes("ngrok")
  ? { "ngrok-skip-browser-warning": "true" }
  : {};

const COLORS = {
  Angry: '#f57475',
  Disgust: '#b18cf5',
  Fear: '#ebb568',
  Happy: '#64c8a3',
  Neutral: '#79a7ed',
  Sad: '#a2a8bb',
};
const ID_LABEL = {
  Angry: 'Marah', Disgust: 'Jijik', Fear: 'Takut', Happy: 'Senang',
  Neutral: 'Netral', Sad: 'Sedih',
};
const LABELS = Object.keys(COLORS);
const maxUpload = 120 * 1024 * 1024;
const readable = (seconds) => {
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
};
const pct = (number) => `${(number * 100).toFixed(1)}%`;

function Logo() {
  return (
    <div className="logo-lockup" aria-label="AffectLab">
      <div className="logo-mark"><Activity size={20} strokeWidth={2.8} /></div>
      <div className="logo-type">affect<span>lab</span><span className="logo-period">.</span></div>
      <span className="logo-divider" />
      <span className="logo-sub">RESEARCH STUDIO</span>
    </div>
  );
}
function Status({ state, onRefresh }) {
  const good = state?.status === 'ready';
  return (
    <button onClick={onRefresh} className={`status-pill ${good ? 'ready' : 'offline'}`} title="Periksa kesiapan backend">
      <span className="status-light" />
      {good ? (state?.loaded_in_memory ? 'MODEL ONLINE' : 'MODEL TERSEDIA') : 'SETUP DIPERLUKAN'}
      <RefreshCw size={13} />
    </button>
  );
}
function SectionHeading({ eyebrow, title, description }) {
  return (
    <div className="section-heading">
      <div><span className="eyebrow">{eyebrow}</span><h2>{title}</h2></div>
      {description && <p>{description}</p>}
    </div>
  );
}
function ModelRibbon() {
  return (
    <div className="model-ribbon">
      <span className="ribbon-label">POWERED BY</span>
      <div className="model-ribbon-item"><AudioLines size={17} /> HuBERT <span>AUDIO</span></div>
      <span className="ribbon-plus">+</span>
      <div className="model-ribbon-item"><ScanFace size={17} /> ResNet-18 <span>VISUAL</span></div>
      <ArrowRight className="ribbon-arrow" size={17} />
      <div className="model-ribbon-item final"><Layers3 size={17} /> Gated Fusion <span>FINAL</span></div>
    </div>
  );
}
function EmotionPill({ label, tiny = false }) {
  return (
    <span className={`emotion-pill ${tiny ? 'small' : ''}`} style={{ '--emotion': COLORS[label] || '#8e9bb6' }}>
      <span className="emotion-dot" /> {ID_LABEL[label] || label}
    </span>
  );
}
function ConfidenceBar({ label, amount, compact = false }) {
  return (
    <div className={`confidence-row ${compact ? 'compact' : ''}`}>
      <div className="confidence-label"><span className="legend-dot" style={{ background: COLORS[label] }} />{ID_LABEL[label]}</div>
      <div className="confidence-track"><div className="confidence-fill" style={{ width: `${amount * 100}%`, background: COLORS[label] }} /></div>
      <strong>{pct(amount)}</strong>
    </div>
  );
}
function SaveReport({ analysis }) {
  const save = () => {
    const json = JSON.stringify(analysis, null, 2);
    const file = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(file);
    const link = document.createElement('a');
    link.href = url;
    link.download = `affectlab-${analysis.filename.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9_-]/g, '_')}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };
  return <button className="secondary-button" onClick={save}><Download size={17} /> Export JSON</button>;
}

export default function App() {
  const [status, setStatus] = useState(null);
  const [backendError, setBackendError] = useState(false);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [working, setWorking] = useState(false);
  const [error, setError] = useState('');
  const [analysis, setAnalysis] = useState(null);
  const [selectedSegment, setSelectedSegment] = useState(0);
  const [visualMode, setVisualMode] = useState(null);
  const [debugFrames, setDebugFrames] = useState(null);
  const [showFramePreviews, setShowFramePreviews] = useState(false);
  const inputRef = useRef(null);
  const playerRef = useRef(null);

  const refreshStatus = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/health`, { headers: API_HEADERS });
      if (!response.ok) throw new Error('Backend error');
      const health = await response.json();
      setStatus(health);
      setVisualMode(value => value ?? health.visual_preprocessing_default ?? 'original_center_crop');
      setDebugFrames(value => value ?? Boolean(health.visual_debug_previews));
      setBackendError(false);
    } catch {
      setStatus(null);
      setBackendError(true);
    }
  }, []);

  useEffect(() => { refreshStatus(); }, [refreshStatus]);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  const choose = (picked) => {
    if (!picked) return;
    setError(''); setAnalysis(null); setSelectedSegment(0);
    setShowFramePreviews(false);
    const ext = picked.name.split('.').pop()?.toLowerCase();
    if (!['mp4', 'mov', 'mkv', 'webm', 'avi', 'flv', 'm4v'].includes(ext)) {
      setError('Format tidak didukung. Pilih MP4, MOV, MKV, WEBM, AVI, FLV, atau M4V.');
      return;
    }
    if (picked.size > maxUpload) {
      setError('Ukuran video maksimal 120 MB.');
      return;
    }
    setFile(picked);
    setPreview(URL.createObjectURL(picked));
  };

  const analyze = async () => {
    if (!file || working) return;
    if (status?.status !== 'ready') {
      setError('Backend belum siap. Periksa checkpoint HuBERT dan FFmpeg.');
      return;
    }
    setWorking(true); setError(''); setAnalysis(null);
    const payload = new FormData(); payload.append('file', file);
    payload.append('visual_mode', visualMode || 'original_center_crop');
    payload.append('debug_visual_frames', String(Boolean(debugFrames)));
    try {
      const response = await fetch(`${API_BASE_URL}/api/predict`, { method: 'POST', headers: API_HEADERS, body: payload });
      const responseData = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(responseData.detail || 'Analisis gagal.');
      setAnalysis(responseData);
      setSelectedSegment(0);
      refreshStatus();
    } catch (exception) {
      setError(exception.message || 'Terjadi kesalahan jaringan.');
    } finally { setWorking(false); }
  };

  const jumpTo = (index) => {
    setSelectedSegment(index);
    setShowFramePreviews(false);
    const item = analysis?.segments[index];
    if (item && playerRef.current && Number.isFinite(item.start_sec)) {
      playerRef.current.currentTime = item.start_sec;
    }
  };

  const active = analysis?.segments[selectedSegment];
  const ranked = useMemo(() => analysis ? [...LABELS].sort((a, b) =>
    analysis.overall.probabilities[b] - analysis.overall.probabilities[a]) : [], [analysis]);

  return (
    <div className="app-shell">
      <div className="ambient ambient-a" /><div className="ambient ambient-b" />
      <header className="topbar container">
        <Logo />
        <div className="topbar-right">
          <a className="header-link" href={`${API_BASE_URL || "http://127.0.0.1:8000"}/docs`} target="_blank" rel="noreferrer">API Docs <ArrowDownRight size={16} /></a>
          <Status state={status} onRefresh={refreshStatus} />
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <div className="hero-copy">
            <div className="hero-kicker"><span className="kicker-star"><Sparkles size={14} /></span> MULTIMODAL EMOTION INTELLIGENCE <span className="kicker-version">V 1.0</span></div>
            <h1>Satu video.<br /><span>Enam emosi.</span><br />Lebih banyak insight.</h1>
            <p>Unggah video dan lihat prediksi ekspresi emosi per 3 detik menggunakan gabungan <b>audio, visual, dan gated fusion</b>.</p>
            <div className="hero-tags">
              <span><CheckCircle2 size={15} /> 6 kelas emosi</span>
              <span><Clock3 size={15} /> Interval 3 detik</span>
              <span><ShieldCheck size={15} /> Tanpa retraining</span>
            </div>
          </div>
          <div className="hero-visual" aria-hidden="true">
            <div className="orbit orbit-one" /><div className="orbit orbit-two" />
            <div className="pulse-core"><Activity size={64} strokeWidth={1.1} /></div>
            <div className="floating-label top-floating"><AudioLines size={16} /> AUDIO SIGNAL <span className="floater-line" /></div>
            <div className="floating-label bottom-floating"><Video size={16} /> VISUAL FRAMES <span className="floater-line" /></div>
            <div className="orbit-caption">AFFECTLAB / GATED MODEL 042</div>
          </div>
        </section>

        <ModelRibbon />

        <section className="workspace" id="analyze">
          <SectionHeading eyebrow="01 / MULAI ANALISIS" title="Unggah video kamu" description="Video diproses sementara di server lokal. File dihapus setelah analisis selesai." />
          {(backendError || (status && status.status !== 'ready')) && (
            <div className="notice warning"><CircleAlert size={18} />
              <div><b>{backendError ? 'Backend belum tersambung.' : 'Model belum lengkap.'}</b>
                <span>{backendError ? 'Jalankan backend pada port 8000 terlebih dahulu.' :
                  `Periksa ${status.missing_models.join(', ') || 'FFmpeg/ffprobe'} pada folder proyek.`}</span>
              </div>
            </div>
          )}
          <div className="upload-panel">
            <div className="upload-zone" onDragOver={e => { e.preventDefault(); setDragging(true) }}
              onDragLeave={e => { e.preventDefault(); setDragging(false) }}
              onDrop={e => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files[0]) }}
              data-dragging={dragging}>
              <input ref={inputRef} type="file" accept="video/*,.flv,.mkv,.m4v" hidden onChange={e => choose(e.target.files?.[0])} />
              <div className="upload-icon"><UploadCloud size={33} strokeWidth={1.7} /></div>
              <h3>{file ? 'Video berhasil dipilih' : 'Tarik video ke sini'}</h3>
              <p>{file ? file.name : 'atau pilih langsung dari perangkat kamu'}</p>
              <button className="outlined-button" type="button" onClick={() => inputRef.current?.click()}><Film size={17} /> {file ? 'Ganti video' : 'Pilih file video'}</button>
              <span className="upload-note">MP4, MOV, MKV, WEBM, AVI, FLV · Maks. 120 MB · 120 detik</span>
            </div>
            <div className="upload-aside">
              <div className="aside-head"><span className="aside-icon"><FileVideo2 size={20} /></span><div><strong>Input video</strong><span>Preview sebelum dianalisis</span></div></div>
              {preview ? (
                <video ref={playerRef} className="video-preview" controls preload="metadata" src={preview} />
              ) : (
                <div className="empty-video"><Play size={27} /><span>Belum ada video</span></div>
              )}
              <div className="visual-options">
                <label htmlFor="visual-mode">Preprocessing visual</label>
                <select id="visual-mode" value={visualMode || 'original_center_crop'} onChange={e => setVisualMode(e.target.value)}>
                  <option value="original_center_crop">Baseline: original center crop</option>
                  <option value="face_aware">Eksperimental: face-aware</option>
                </select>
                {visualMode === 'face_aware' && <p>Mode eksperimental; bukan peningkatan akurasi yang sudah terbukti.</p>}
                <label className="debug-toggle">
                  <input type="checkbox" checked={Boolean(debugFrames)} onChange={e => setDebugFrames(e.target.checked)} />
                  Sertakan preview frame debug (sementara)
                </label>
              </div>
              {file && <div className="selected-file"><Check size={15} /><span title={file.name}>{file.name}</span><b>{(file.size / 1024 / 1024).toFixed(1)} MB</b><button title="Hapus file" onClick={() => { setFile(null); setPreview(null); setAnalysis(null) }}><X size={15} /></button></div>}
              <button className="primary-button" disabled={!file || working || status?.status !== 'ready'} onClick={analyze}>
                {working ? <><LoaderCircle className="spinner" size={19} /> Menganalisis video...</> : <><Sparkles size={19} /> Mulai analisis <ArrowRight size={17} /></>}
              </button>
              <p className="aside-privacy"><ShieldCheck size={14} /> Inference asli, tanpa prediksi dummy</p>
            </div>
          </div>
          {error && <div className="notice error" role="alert"><CircleAlert size={18} /><span>{error}</span></div>}
        </section>

        {analysis ? (
          <section className="results" aria-live="polite">
            <SectionHeading eyebrow="02 / HASIL INFERENCE" title="Hasil analisis emosi" description="Rata-rata probabilitas fusion per segmen dan rincian setiap interval waktu." />
            <div className="results-toolbar"><div><span className="subtle">VIDEO</span><strong>{analysis.filename}</strong></div><SaveReport analysis={analysis} /></div>
            <div className="summary-grid">
              <article className="dominant-card">
                <div className="card-top"><span>EMOSI DOMINAN</span><Sparkles size={18} /></div>
                <div className="emotion-large" style={{ color: COLORS[analysis.overall.label] }}>{ID_LABEL[analysis.overall.label]}</div>
                <div className="big-confidence">{pct(analysis.overall.confidence)} <span>probabilitas rerata</span></div>
                <div className="card-accent" style={{ background: COLORS[analysis.overall.label] }} />
              </article>
              <article className="stat-card"><div className="card-top"><span>SEGMENTASI</span><Layers3 size={18} /></div><div className="stat-number">{analysis.segments_count}<span>segmen</span></div><div className="stat-bottom">Setiap ±3 detik</div></article>
              <article className="stat-card"><div className="card-top"><span>DURASI</span><Clock3 size={18} /></div><div className="stat-number">{readable(analysis.analyzed_duration_sec)}</div><div className="stat-bottom">{analysis.skipped_tail_sec > 0 ? `${analysis.skipped_tail_sec.toFixed(1)} detik terakhir dilewati` : 'Seluruh durasi dianalisis'}</div></article>
            </div>
            <div className="analysis-grid">
              <article className="dark-card timeline-card">
                <div className="card-title"><div><span className="eyebrow">EVOLUSI EMOSI</span><h3>Timeline video</h3></div><div className="card-icon"><BarChart3 size={19} /></div></div>
                <p className="small-muted">Klik segmen untuk melihat rincian serta melompat ke waktunya di video.</p>
                <div className="timeline">
                  {analysis.segments.map((item, index) => (
                    <button key={index} className={`timeline-block ${selectedSegment === index ? 'selected' : ''}`}
                      onClick={() => jumpTo(index)} style={{ background: COLORS[item.fusion.label] }}
                      title={`${readable(item.start_sec)}–${readable(item.end_sec)}: ${ID_LABEL[item.fusion.label]}`}>
                      <span>{item.index}</span>
                    </button>
                  ))}
                </div>
                <div className="timeline-range"><span>00:00</span><span>{readable(analysis.analyzed_duration_sec)}</span></div>
                <div className="legend">{LABELS.map(label => <span key={label}><i style={{ background: COLORS[label] }} />{ID_LABEL[label]}</span>)}</div>
                <div className="segment-list">
                  {analysis.segments.map((item, index) => <button key={index} className={`segment-list-item ${index === selectedSegment ? 'active' : ''}`} onClick={() => jumpTo(index)}>
                    <span className="segment-number">{String(item.index).padStart(2, '0')}</span>
                    <span className="segment-time">{readable(item.start_sec)} — {readable(item.end_sec)}</span>
                    <EmotionPill label={item.fusion.label} tiny />
                    <strong>{pct(item.fusion.confidence)}</strong>
                    <ChevronRight size={16} />
                  </button>)}
                </div>
              </article>
              <article className="dark-card breakdown-card">
                <div className="card-title"><div><span className="eyebrow">DETAIL SEGMEN</span><h3>Segmen {active?.index ?? 1} <span>{active && `${readable(active.start_sec)} – ${readable(active.end_sec)}`}</span></h3></div><div className="card-icon"><Activity size={19} /></div></div>
                <div className="selected-prediction">{active && <><EmotionPill label={active.fusion.label} /><strong>{pct(active.fusion.confidence)}</strong></>}</div>
                <div className="confidence-list">{active && LABELS.map(label => <ConfidenceBar key={label} label={label} amount={active.fusion.probabilities[label]} />)}</div>
                <div className="modalities"><div><span><AudioLines size={15} /> Audio-only</span>{active && <><EmotionPill label={active.audio.label} tiny /><strong>{pct(active.audio.confidence)}</strong></>}</div><div><span><ScanFace size={15} /> Visual-only</span>{active && <><EmotionPill label={active.visual.label} tiny /><strong>{pct(active.visual.confidence)}</strong></>}</div></div>
                {active?.visual_analysis && (
                  <div className="visual-analysis-details">
                    <div className="visual-mode-indicator">
                      <ScanFace size={15} />
                      <span>
                        {active.visual_analysis.mode === 'face_aware' ? 'Face-aware (eksperimental)' : 'Original center crop (baseline)'}
                      </span>
                      {active.visual_analysis.fallback_used && <b>Fallback dipakai</b>}
                    </div>
                    {active.visual_analysis.detection_coverage != null && (
                      <p className="coverage-note">
                        Detection coverage: {(active.visual_analysis.detection_coverage * 100).toFixed(0)}%
                        {' '}— cakupan deteksi wajah, bukan probabilitas emosi.
                      </p>
                    )}
                    {active.visual_analysis.low_visual_reliability && (
                      <div className="visual-reliability-warning" role="status">
                        Wajah target tidak cocok pada sebagian besar frame. Visual segmen ini berkeandalan rendah; hasil fusion perlu ditafsirkan hati-hati.
                      </div>
                    )}
                    {debugFrames && active.visual_analysis.frames?.some(frame => frame.preview) && (
                      <button className="preview-toggle" onClick={() => setShowFramePreviews(value => !value)}>
                        {showFramePreviews ? 'Sembunyikan Frame yang Dianalisis' : 'Lihat Frame yang Dianalisis'}
                      </button>
                    )}
                    {showFramePreviews && (
                      <div className="frame-preview-grid">
                        {active.visual_analysis.frames.map((frame, frameIndex) => (
                          <div className="frame-preview" key={frameIndex}>
                            {frame.preview && <img src={frame.preview} alt={`Frame sampel ${frameIndex + 1}`} />}
                            <strong>Frame {frameIndex + 1}</strong>
                            <span>{frame.face_detected === true ? 'Wajah target cocok' : frame.face_detected === false ? 'Fallback crop asli' : 'Deteksi tidak dijalankan'}</span>
                            {frame.bbox && <small>BBox: {frame.bbox.join(', ')}</small>}
                            {frame.confidence != null && <small>Conf. detektor: {pct(frame.confidence)}</small>}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </article>
            </div>
            <article className="dark-card distribution-card">
              <div className="card-title"><div><span className="eyebrow">SELURUH VIDEO</span><h3>Distribusi probabilitas rata-rata</h3></div><div className="card-icon"><BarChart3 size={19} /></div></div>
              <div className="distribution-grid">{ranked.map(label => <ConfidenceBar key={label} label={label} amount={analysis.overall.probabilities[label]} />)}</div>
            </article>
          </section>
        ) : (
          <section className="empty-results">
            <div className="empty-results-icon"><BarChart3 size={26} /></div>
            <div><span className="eyebrow">02 / HASIL ANALISIS</span><h3>Hasil analisis akan muncul di sini</h3><p>Unggah video dan klik “Mulai analisis” untuk melihat timeline, probabilitas, dan perbandingan audio–visual.</p></div>
          </section>
        )}

        <section className="methodology">
          <div className="method-heading"><span className="eyebrow">TENTANG MODEL</span><h2>Dibangun dari eksperimen, <em>bukan asumsi.</em></h2></div>
          <div className="method-cards">
            <div><div className="method-icon"><Volume2 size={21} /></div><h4>Audio backbone</h4><p>HuBERT fine-tuned memproses sinyal audio 16 kHz dan menghasilkan embedding 768D.</p></div>
            <div><div className="method-icon"><ScanFace size={21} /></div><h4>Visual backbone</h4><p>ResNet-18 fine-tuned membaca 8 frame tiap segmen dan menghasilkan embedding 512D.</p></div>
            <div><div className="method-icon"><Layers3 size={21} /></div><h4>Gated Fusion</h4><p>Dua embedding digabung melalui gate terlatih seed 42; tidak ada retraining dalam aplikasi.</p></div>
          </div>
          <div className="research-note"><Info size={18} /><p><strong>Catatan riset:</strong> Test Macro F1 model fusion pada CREMA-D sebesar <b>67,32%</b> (1.140 klip) dengan preprocessing penelitian asli. Skor itu bukan jaminan ketepatan pada video baru. Face-aware mengubah distribusi input dan bersifat eksperimental; evaluasi ulang pada validation atau dataset uji baru diperlukan sebelum mengklaim peningkatan performa. Prediksi bukan bukti keadaan emosional yang sesungguhnya.</p></div>
        </section>
      </main>
      <footer className="footer container"><Logo /><span>CREMA-D RESEARCH PROTOTYPE • 2026</span><span>HuBERT + ResNet-18 + Gated Fusion</span></footer>
    </div>
  );
}
