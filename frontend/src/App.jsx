import React, { useEffect, useRef, useState } from "react";
import {
  Download,
  Film,
  Headphones,
  HeartPulse,
  LayoutGrid,
  Mic,
  Play,
  Settings as SettingsIcon,
  ShieldCheck,
  Square,
  Trash2,
  UserCheck,
  Users,
  Volume2,
} from "lucide-react";

const BACKEND_ORIGIN = import.meta.env.VITE_BACKEND_URL || "";
const API_BASE = `${BACKEND_ORIGIN}/api`;
const WS_URL = BACKEND_ORIGIN
  ? `${BACKEND_ORIGIN.replace(/^http/, "ws")}/api/ws/live`
  : `${window.location.protocol === "https:" ? "wss:" : "ws:"}//${window.location.host}/api/ws/live`;

const LANGUAGES = [
  { code: "auto", name: "Auto-Detect Spoken Language" },
  { code: "en", name: "English" },
  { code: "hi", name: "Hindi (हिन्दी)" },
  { code: "pa", name: "Punjabi (ਪੰਜਾਬੀ)" },
  { code: "es", name: "Spanish" },
  { code: "fr", name: "French" },
  { code: "de", name: "German" },
  { code: "ja", name: "Japanese" },
  { code: "zh", name: "Chinese" },
  { code: "ar", name: "Arabic" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [stats, setStats] = useState({ total_sessions: 0, avg_latency_ms: 0, emotion_distribution: {}, recent_turns: [] });
  const [liveStatus, setLiveStatus] = useState({
    running: false,
    source_lang: "en",
    target_lang: "hi",
    mode: "low_latency",
    voice_mode: "cloned",
    using_headphones: true,
    current_emotion: "neutral",
    last_latency_ms: 0,
    audio_status: "idle",
  });
  const [vadProb, setVadProb] = useState(0);
  const [liveTurns, setLiveTurns] = useState([]);
  const [profiles, setProfiles] = useState([]);
  const [devices, setDevices] = useState([]);

  // Live Earbuds Config
  const [sourceLang, setSourceLang] = useState("en");
  const [targetLang, setTargetLang] = useState("hi");
  const [mode, setMode] = useState("low_latency");
  const [voiceMode, setVoiceMode] = useState("cloned");
  const [selectedProfileId, setSelectedProfileId] = useState("");
  const [usingHeadphones, setUsingHeadphones] = useState(true);
  const [selectedMic, setSelectedMic] = useState("");

  // Multi-Actor Movie Dubbing State
  const [dubFile, setDubFile] = useState(null);
  const [dubTargetLang, setDubTargetLang] = useState("hi");
  const [dubSourceLang, setDubSourceLang] = useState("auto");
  const [speaker1Profile, setSpeaker1Profile] = useState("");
  const [speaker2Profile, setSpeaker2Profile] = useState("");
  const [dubLoading, setDubLoading] = useState(false);
  const [dubProgress, setDubProgress] = useState(0);
  const [dubStage, setDubStage] = useState("");
  const [dubReport, setDubReport] = useState(null);

  // Voice Profile Enrollment + In-Browser Recorder
  const [spkName, setSpkName] = useState("");
  const [spkGender, setSpkGender] = useState("male");
  const [spkLang, setSpkLang] = useState("en");
  const [consentChecked, setConsentChecked] = useState(false);
  const [consentNote, setConsentNote] = useState("Authorized self-recorded voice reference.");
  const [spkAudioFile, setSpkAudioFile] = useState(null);
  const [isRecordingRef, setIsRecordingRef] = useState(false);
  const [previewLoadingId, setPreviewLoadingId] = useState(null);

  const wsRef = useRef(null);
  const pollTimerRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const recordedChunksRef = useRef([]);

  const refreshData = async () => {
    try {
      const [sRes, pRes, dRes] = await Promise.all([
        fetch(`${API_BASE}/dashboard/stats`).then((r) => r.json()),
        fetch(`${API_BASE}/voice-profiles`).then((r) => r.json()),
        fetch(`${API_BASE}/devices`).then((r) => r.json()),
      ]);
      setStats(sRes);
      if (sRes.live_status) setLiveStatus((prev) => ({ ...prev, ...sRes.live_status }));
      setProfiles(pRes.profiles || []);
      setDevices(dRes.input_devices || []);
    } catch (err) {
      console.error("Backend sync error:", err);
    }
  };

  useEffect(() => {
    refreshData();
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === "vad") {
        setVadProb(data.probability || 0);
      } else if (data.type === "status") {
        setLiveStatus((prev) => ({ ...prev, ...data }));
      } else if (data.type === "translation_turn") {
        setLiveTurns((prev) => [data, ...prev].slice(0, 30));
        setLiveStatus((prev) => ({
          ...prev,
          current_emotion: data.emotion,
          last_latency_ms: data.latency?.total_ms || 0,
        }));
        refreshData();
      }
    };

    return () => {
      ws.close();
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    };
  }, []);

  const syncLiveConfig = async (overrides = {}) => {
    const payload = {
      source_lang: overrides.source_lang ?? sourceLang,
      target_lang: overrides.target_lang ?? targetLang,
      mode: overrides.mode ?? mode,
      voice_mode: overrides.voice_mode ?? voiceMode,
      profile_id: overrides.profile_id ?? selectedProfileId,
      using_headphones: overrides.using_headphones ?? usingHeadphones,
      ...(selectedMic !== "" ? { mic_device_index: Number(selectedMic) } : {}),
    };
    const res = await fetch(`${API_BASE}/live/configure`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => r.json());
    if (res.live_status) setLiveStatus((prev) => ({ ...prev, ...res.live_status }));
  };

  const liveStreamRef = useRef(null);
  const audioCtxRef = useRef(null);
  const processorRef = useRef(null);

  const encodeWav16k = (float32Samples, sampleRate) => {
    const ratio = sampleRate / 16000;
    const outLen = Math.floor(float32Samples.length / ratio);
    const pcm16 = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const s = Math.max(-1, Math.min(1, float32Samples[Math.floor(i * ratio)]));
      pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    const buf = new ArrayBuffer(44 + pcm16.length * 2);
    const view = new DataView(buf);
    const writeStr = (off, str) => { for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i)); };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + pcm16.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, pcm16.length * 2, true);
    new Int16Array(buf, 44).set(pcm16);
    let bin = "";
    const bytes = new Uint8Array(buf);
    for (let i = 0; i < bytes.byteLength; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin);
  };

  const handleStartLive = async () => {
    try {
      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
        wsRef.current = new WebSocket(WS_URL);
        wsRef.current.onmessage = (event) => {
          const data = JSON.parse(event.data);
          if (data.type === "translation_turn") {
            setLiveTurns((prev) => [data, ...prev].slice(0, 30));
            setLiveStatus((prev) => ({
              ...prev,
              current_emotion: data.emotion,
              last_latency_ms: data.latency?.total_ms || 0,
              audio_status: "listening",
            }));
            if (data.audio_base64) playBase64Audio(data.audio_base64);
          } else if (data.type === "error") {
            console.error("Live translation error:", data.message);
            setLiveStatus((prev) => ({ ...prev, audio_status: "listening" }));
          }
        };
      }

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      liveStreamRef.current = stream;
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;

      let speechBuffer = [];
      let isSpeaking = false;
      let silenceFrames = 0;

      processor.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0);
        let sum = 0;
        for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
        const rms = Math.sqrt(sum / input.length);
        setVadProb(Math.min(1, rms * 12));

        if (rms > 0.015) {
          isSpeaking = true;
          silenceFrames = 0;
          speechBuffer.push(new Float32Array(input));
          setLiveStatus((prev) => ({ ...prev, running: true, audio_status: "speaking" }));
        } else if (isSpeaking) {
          speechBuffer.push(new Float32Array(input));
          silenceFrames += 1;
          if (silenceFrames >= 8 && speechBuffer.length >= 6) {
            const totalLen = speechBuffer.reduce((acc, a) => acc + a.length, 0);
            const merged = new Float32Array(totalLen);
            let offset = 0;
            for (const chunk of speechBuffer) { merged.set(chunk, offset); offset += chunk.length; }
            speechBuffer = [];
            isSpeaking = false;
            silenceFrames = 0;

            if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
              setLiveStatus((prev) => ({ ...prev, audio_status: "translating" }));
              const wavB64 = encodeWav16k(merged, ctx.sampleRate);
              wsRef.current.send(JSON.stringify({
                type: "browser_audio",
                audio_base64: wavB64,
                source_lang: sourceLang,
                target_lang: targetLang,
                voice_mode: voiceMode,
                profile_id: selectedProfileId,
              }));
            }
          }
        }
      };

      source.connect(processor);
      processor.connect(ctx.destination);
      setLiveStatus((prev) => ({ ...prev, running: true, audio_status: "listening" }));
    } catch (err) {
      alert("Microphone or Backend Connection Error: " + err.message + "\n\nVerify VITE_BACKEND_URL is set in Vercel Production Environment Variables.");
    }
  };

  const handleStopLive = async () => {
    processorRef.current?.disconnect();
    audioCtxRef.current?.close();
    liveStreamRef.current?.getTracks().forEach((t) => t.stop());
    setVadProb(0);
    setLiveStatus((prev) => ({ ...prev, running: false, audio_status: "idle" }));
  };

  const playBase64Audio = (b64) => {
    const audio = new Audio(`data:audio/wav;base64,${b64}`);
    audio.play();
  };

  const handleDubSubmit = async (e) => {
    e.preventDefault();
    if (!dubFile) return;
    setDubLoading(true);
    setDubReport(null);
    setDubProgress(2);
    setDubStage("Uploading media & initializing multi-speaker XTTS-v2 engine...");

    const mapObj = {};
    if (speaker1Profile) mapObj["Speaker_01"] = speaker1Profile;
    if (speaker2Profile) mapObj["Speaker_02"] = speaker2Profile;

    const form = new FormData();
    form.append("media_file", dubFile);
    form.append("target_lang", dubTargetLang);
    form.append("source_lang", dubSourceLang);
    form.append("speaker_profile_map_json", JSON.stringify(mapObj));

    try {
      const startRes = await fetch(`${API_BASE}/dubbing/start`, { method: "POST", body: form });
      const startData = await startRes.json();
      if (!startRes.ok) throw new Error(startData.detail || "Failed to start dubbing");

      const jobId = startData.job_id;
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);

      pollTimerRef.current = setInterval(async () => {
        try {
          const st = await fetch(`${API_BASE}/dubbing/status/${jobId}`).then((r) => r.json());
          setDubProgress(st.progress_pct ?? 0);
          setDubStage(st.stage || "Processing...");

          if (st.status === "completed") {
            clearInterval(pollTimerRef.current);
            setDubReport(st.report);
            setDubLoading(false);
          } else if (st.status === "failed") {
            clearInterval(pollTimerRef.current);
            setDubLoading(false);
            alert("Dubbing failed: " + (st.error || "Unknown error"));
          }
        } catch (err) {
          console.error("Polling error:", err);
        }
      }, 750);
    } catch (err) {
      setDubLoading(false);
      alert("Dubbing error: " + err.message);
    }
  };

  const toggleBrowserMicRecord = async () => {
    if (isRecordingRef) {
      mediaRecorderRef.current?.stop();
      setIsRecordingRef(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      recordedChunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) recordedChunksRef.current.push(e.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(recordedChunksRef.current, { type: "audio/webm" });
        const file = new File([blob], "browser_voice_sample.webm", { type: "audio/webm" });
        setSpkAudioFile(file);
        stream.getTracks().forEach((t) => t.stop());
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecordingRef(true);
    } catch (err) {
      alert("Microphone access denied: " + err.message);
    }
  };

  const handleEnrollProfile = async (e) => {
    e.preventDefault();
    if (!spkAudioFile || !consentChecked) {
      alert("Please provide a voice sample (record or upload) and confirm consent.");
      return;
    }
    const form = new FormData();
    form.append("speaker_name", spkName);
    form.append("gender", spkGender);
    form.append("primary_language", spkLang);
    form.append("consent_verified", "true");
    form.append("consent_note", consentNote);
    form.append("audio_file", spkAudioFile);

    const res = await fetch(`${API_BASE}/voice-profiles/enroll`, { method: "POST", body: form });
    if (res.ok) {
      setSpkName("");
      setSpkAudioFile(null);
      setConsentChecked(false);
      refreshData();
    } else {
      const err = await res.json();
      alert(err.detail || "Enrollment failed");
    }
  };

  const handlePreviewProfile = async (pid) => {
    setPreviewLoadingId(pid);
    try {
      const form = new FormData();
      form.append("text", "नमस्ते, यह मेरी असली आवाज़ का क्रॉस-लैंग्वेज क्लोन परीक्षण है।");
      form.append("language", "hi");
      form.append("emotion", "happy");
      const res = await fetch(`${API_BASE}/voice-profiles/${pid}/preview`, { method: "POST", body: form }).then((r) => r.json());
      if (res.preview_url) {
        const audio = new Audio(`${BACKEND_ORIGIN}${res.preview_url}`);
        audio.play();
      }
    } finally {
      setPreviewLoadingId(null);
    }
  };

  const handleDeleteProfile = async (pid) => {
    await fetch(`${API_BASE}/voice-profiles/${pid}`, { method: "DELETE" });
    refreshData();
  };

  const latestTurn = liveTurns[0];

  return (
    <div className="layout">
      <aside className="sidebar">
        <div>
          <div className="logo-wrap">
            <div className="logo-mark">VL</div>
            <div>
              <div className="logo-title">VoxLingo Studio</div>
              <div className="logo-sub">Neural Voice & Dubbing OS</div>
            </div>
          </div>

          <div className="nav-section-label">Core Workspaces</div>
          <button className={`nav-item ${activeTab === "dashboard" ? "active" : ""}`} onClick={() => setActiveTab("dashboard")}>
            <LayoutGrid size={17} /> Overview & Quick Launch
          </button>
          <button className={`nav-item ${activeTab === "live" ? "active" : ""}`} onClick={() => setActiveTab("live")}>
            <Headphones size={17} /> Live Earbuds Translator
          </button>
          <button className={`nav-item ${activeTab === "dubbing" ? "active" : ""}`} onClick={() => setActiveTab("dubbing")}>
            <Film size={17} /> Multi-Actor Video Dubber
          </button>

          <div className="nav-section-label">Voice & Diagnostics</div>
          <button className={`nav-item ${activeTab === "profiles" ? "active" : ""}`} onClick={() => setActiveTab("profiles")}>
            <UserCheck size={17} /> Voice Cloning Profiles
          </button>
          <button className={`nav-item ${activeTab === "emotion" ? "active" : ""}`} onClick={() => setActiveTab("emotion")}>
            <HeartPulse size={17} /> Prosody & Tone Telemetry
          </button>
          <button className={`nav-item ${activeTab === "settings" ? "active" : ""}`} onClick={() => setActiveTab("settings")}>
            <SettingsIcon size={17} /> Audio Routing & Mode
          </button>
        </div>

        <div className="privacy-pill">
          <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", fontWeight: 700, marginBottom: "0.2rem" }}>
            <ShieldCheck size={14} /> 100% Local On-Device AI
          </div>
          XTTS-v2, Whisper, NLLB-200 & ECAPA-TDNN execute locally with consent enforcement.
        </div>
      </aside>

      <main className="workspace">
        <header className="topbar">
          <div>
            <h1>
              {activeTab === "dashboard" && "Studio Command Center"}
              {activeTab === "live" && "Live Earbuds Voice Translator"}
              {activeTab === "dubbing" && "Multi-Speaker Movie & Video Dubbing"}
              {activeTab === "profiles" && "Speaker Voiceprint Enrollment"}
              {activeTab === "emotion" && "Vocal Emotion & Prosody Telemetry"}
              {activeTab === "settings" && "Hardware Audio & Latency Settings"}
            </h1>
            <p>Cross-lingual speech translation with XTTS-v2 neural voice preservation & multi-actor diarization</p>
          </div>

          <div className="status-cluster">
            <span className={`pill ${liveStatus.running ? "pill-live" : ""}`}>
              <span className="dot" /> {liveStatus.running ? `LIVE • ${liveStatus.audio_status.toUpperCase()}` : "STANDBY"}
            </span>
            <span className="pill">
              {liveStatus.source_lang.toUpperCase()} → {liveStatus.target_lang.toUpperCase()}
            </span>
            <span className="pill">
              Tone: <strong style={{ color: "var(--text-primary)", textTransform: "capitalize" }}>{liveStatus.current_emotion}</strong>
            </span>
          </div>
        </header>

        {/* OVERVIEW DASHBOARD */}
        {activeTab === "dashboard" && (
          <div>
            <div className="hero-grid">
              <div className="hero-card">
                <div>
                  <span className="pill pill-live" style={{ marginBottom: "0.75rem" }}>
                    <Headphones size={13} /> Real-Time Earbuds Mode
                  </span>
                  <h2 style={{ fontSize: "1.25rem", marginBottom: "0.45rem" }}>
                    Live Voice Translation in the Speaker&apos;s Own Voice
                  </h2>
                  <p style={{ color: "var(--text-secondary)", fontSize: "0.88rem" }}>
                    Listen through standard earbuds as incoming speech in English, Hindi, Punjabi, or 6 other languages is translated in real time while preserving the speaker&apos;s exact vocal identity and human tone.
                  </p>
                </div>
                <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
                  {!liveStatus.running ? (
                    <button className="btn btn-primary" onClick={() => { setActiveTab("live"); handleStartLive(); }}>
                      <Play size={15} /> Launch Live Earbuds Session
                    </button>
                  ) : (
                    <button className="btn btn-danger" onClick={handleStopLive}>
                      <Square size={15} /> Stop Active Stream
                    </button>
                  )}
                  <button className="btn btn-ghost" onClick={() => setActiveTab("live")}>
                    Configure Languages
                  </button>
                </div>
              </div>

              <div className="hero-card">
                <div>
                  <span className="pill" style={{ color: "var(--brand-indigo)", borderColor: "rgba(129,140,248,0.35)", marginBottom: "0.75rem" }}>
                    <Users size={13} /> Multi-Cast Neural Dubbing
                  </span>
                  <h2 style={{ fontSize: "1.25rem", marginBottom: "0.45rem" }}>
                    AI Movie & Video Dubber (Every Actor Cloned Separately)
                  </h2>
                  <p style={{ color: "var(--text-secondary)", fontSize: "0.88rem" }}>
                    Automatically separates multiple speakers (man, woman, boy, girl), builds a dedicated XTTS-v2 voiceprint for each person in the video, preserves background music/SFX, and tracks live 0%–100% progress.
                  </p>
                </div>
                <div>
                  <button className="btn btn-emerald" onClick={() => setActiveTab("dubbing")}>
                    <Film size={15} /> Open Video Dubbing Studio
                  </button>
                </div>
              </div>
            </div>

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "1rem" }}>
                <h3 style={{ fontSize: "1rem" }}>Recent Translation History ({stats.total_sessions} logged turns)</h3>
                <span className="pill">Avg Latency: {stats.avg_latency_ms} ms</span>
              </div>
              <table className="table">
                <thead>
                  <tr>
                    <th>Language Pair</th>
                    <th>Original Utterance</th>
                    <th>Translated Output</th>
                    <th>Detected Tone</th>
                    <th>Voice Identity</th>
                  </tr>
                </thead>
                <tbody>
                  {(stats.recent_turns || []).slice(0, 8).map((t) => (
                    <tr key={t.id}>
                      <td><strong>{t.source_lang.toUpperCase()} → {t.target_lang.toUpperCase()}</strong></td>
                      <td>{t.source_text}</td>
                      <td style={{ color: "var(--brand-primary)" }}>{t.translated_text}</td>
                      <td><span className="pill" style={{ textTransform: "capitalize" }}>{t.detected_emotion}</span></td>
                      <td style={{ color: "var(--text-secondary)" }}>{t.speaker_id}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* LIVE EARBUDS TRANSLATOR */}
        {activeTab === "live" && (
          <div>
            <div className="card">
              <div className="controls-bar">
                <div>
                  <label className="field-label">Incoming Speaker Language</label>
                  <select value={sourceLang} onChange={(e) => { setSourceLang(e.target.value); syncLiveConfig({ source_lang: e.target.value }); }}>
                    {LANGUAGES.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                  </select>
                </div>

                <div>
                  <label className="field-label">Your Earbuds Language</label>
                  <select value={targetLang} onChange={(e) => { setTargetLang(e.target.value); syncLiveConfig({ target_lang: e.target.value }); }}>
                    {LANGUAGES.filter((l) => l.code !== "auto").map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                  </select>
                </div>

                <div>
                  <label className="field-label">Voice Synthesis Mode</label>
                  <select value={voiceMode} onChange={(e) => { setVoiceMode(e.target.value); syncLiveConfig({ voice_mode: e.target.value }); }}>
                    <option value="cloned">Clone Speaker&apos;s Exact Voice (XTTS-v2)</option>
                    <option value="standard">Fast Standard Neural Voice</option>
                  </select>
                </div>

                {voiceMode === "cloned" && (
                  <div>
                    <label className="field-label">Voice Reference Source</label>
                    <select value={selectedProfileId} onChange={(e) => { setSelectedProfileId(e.target.value); syncLiveConfig({ profile_id: e.target.value }); }}>
                      <option value="">Auto-Clone Live Speaker from Mic</option>
                      {profiles.map((p) => <option key={p.profile_id} value={p.profile_id}>{p.speaker_name} ({p.gender})</option>)}
                    </select>
                  </div>
                )}

                <div style={{ marginLeft: "auto", display: "flex", gap: "0.75rem", alignItems: "center" }}>
                  <div>
                    <label className="field-label">Live Mic Activity</label>
                    <div className="waveform-strip">
                      {[0.3, 0.6, 1.0, 0.8, 0.5, 0.9, 0.7, 0.4].map((mult, i) => (
                        <div
                          key={i}
                          className="wave-bar"
                          style={{ height: `${Math.max(4, Math.round(vadProb * 24 * mult))}px` }}
                        />
                      ))}
                    </div>
                  </div>

                  {!liveStatus.running ? (
                    <button className="btn btn-primary" onClick={handleStartLive}><Play size={15} /> Start Earbuds Live</button>
                  ) : (
                    <button className="btn btn-danger" onClick={handleStopLive}><Square size={15} /> Stop</button>
                  )}
                </div>
              </div>
            </div>

            <div className="transcript-feed">
              {liveTurns.length === 0 ? (
                <div className="card" style={{ color: "var(--text-secondary)", textAlign: "center", padding: "2.5rem" }}>
                  Connect your earbuds, choose the speaker&apos;s language above, and click <strong>Start Earbuds Live</strong>.
                </div>
              ) : (
                liveTurns.map((turn, idx) => (
                  <div className="transcript-item" key={idx}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem" }}>
                      <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
                        <span className="pill pill-live">{turn.source_lang_name} → {turn.target_lang.toUpperCase()}</span>
                        <span className="pill">Tone: {turn.emotion} ({Math.round(turn.emotion_confidence * 100)}%)</span>
                        <span className="pill">Engine: {turn.tts_engine}</span>
                        {turn.speaker_similarity > 0 && <span className="pill">Voice Match: {Math.round(turn.speaker_similarity * 100)}%</span>}
                      </div>
                      <button className="btn btn-ghost" onClick={() => playBase64Audio(turn.audio_base64)}>
                        <Volume2 size={14} /> Replay ({turn.latency?.total_ms} ms)
                      </button>
                    </div>
                    <p style={{ color: "var(--text-secondary)", fontSize: "0.88rem" }}>Original: {turn.source_text}</p>
                    <p style={{ fontSize: "1.08rem", fontWeight: 600, marginTop: "0.3rem" }}>{turn.translated_text}</p>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* MULTI-ACTOR VIDEO DUBBING STUDIO */}
        {activeTab === "dubbing" && (
          <div>
            <form className="card" onSubmit={handleDubSubmit}>
              <div className="controls-bar">
                <div>
                  <label className="field-label">Source Video / Audio File</label>
                  <input type="file" accept="video/*,audio/*" onChange={(e) => setDubFile(e.target.files[0])} required />
                </div>
                <div>
                  <label className="field-label">Original Video Language</label>
                  <select value={dubSourceLang} onChange={(e) => setDubSourceLang(e.target.value)}>
                    {LANGUAGES.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                  </select>
                </div>
                <div>
                  <label className="field-label">Target Dubbing Language</label>
                  <select value={dubTargetLang} onChange={(e) => setDubTargetLang(e.target.value)}>
                    {LANGUAGES.filter((l) => l.code !== "auto").map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                  </select>
                </div>
                <div>
                  <label className="field-label">Speaker 01 Voice Override</label>
                  <select value={speaker1Profile} onChange={(e) => setSpeaker1Profile(e.target.value)}>
                    <option value="">Auto-Clone Actor 01 from Video</option>
                    {profiles.map((p) => <option key={p.profile_id} value={p.profile_id}>{p.speaker_name}</option>)}
                  </select>
                </div>
                <div>
                  <label className="field-label">Speaker 02 Voice Override</label>
                  <select value={speaker2Profile} onChange={(e) => setSpeaker2Profile(e.target.value)}>
                    <option value="">Auto-Clone Actor 02 from Video</option>
                    {profiles.map((p) => <option key={p.profile_id} value={p.profile_id}>{p.speaker_name}</option>)}
                  </select>
                </div>
                <button className="btn btn-emerald" type="submit" disabled={dubLoading}>
                  {dubLoading ? `Processing (${dubProgress}%)` : "Dub Video with Actor Voices"}
                </button>
              </div>

              {(dubLoading || dubProgress > 0) && (
                <div style={{ marginTop: "1.25rem", padding: "1rem 1.2rem", background: "var(--bg-elevated)", borderRadius: "10px", border: "1px solid var(--border-subtle)" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.5rem", fontSize: "0.88rem", fontWeight: 600 }}>
                    <span>{dubStage}</span>
                    <span style={{ color: dubProgress === 100 ? "var(--emerald)" : "var(--brand-primary)", fontSize: "1rem" }}>
                      {dubProgress}%
                    </span>
                  </div>
                  <div style={{ width: "100%", height: "10px", background: "var(--bg-canvas)", borderRadius: "999px", overflow: "hidden" }}>
                    <div
                      style={{
                        width: `${dubProgress}%`,
                        height: "100%",
                        background: dubProgress === 100 ? "var(--emerald)" : "linear-gradient(90deg, #0284c7, #38bdf8)",
                        transition: "width 0.35s ease",
                      }}
                    />
                  </div>
                </div>
              )}
            </form>

            {dubReport && (
              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "1rem" }}>
                  <div>
                    <h3 style={{ fontSize: "1.05rem" }}>
                      Dubbed Output Ready • {dubReport.total_speakers_detected} Distinct Speakers & {dubReport.dialogue_lines_count} Dialogue Lines
                    </h3>
                    <p style={{ color: "var(--text-secondary)", fontSize: "0.83rem" }}>
                      Mean A/V Sync Offset: {dubReport.avg_av_sync_error_ms} ms • Completed in {dubReport.processing_time_sec}s
                    </p>
                  </div>
                  <a className="btn btn-primary" href={`${BACKEND_ORIGIN}${dubReport.download_url}`} download>
                    <Download size={15} /> Download Dubbed MP4
                  </a>
                </div>

                {dubReport.cast_summary && dubReport.cast_summary.length > 0 && (
                  <div className="cast-grid">
                    {dubReport.cast_summary.map((actor) => (
                      <div className="cast-card" key={actor.speaker_label}>
                        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.3rem" }}>
                          <strong>{actor.speaker_label}</strong>
                          <span className="pill" style={{ textTransform: "capitalize" }}>{actor.register}</span>
                        </div>
                        <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                          Pitch: {actor.avg_pitch_hz} Hz • {actor.lines_count} lines
                        </div>
                        <div style={{ fontSize: "0.76rem", color: "var(--brand-primary)", marginTop: "0.25rem" }}>
                          Voice: {actor.voice_source}
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {dubReport.download_url.endsWith(".mp4") && (
                  <video controls src={`${BACKEND_ORIGIN}${dubReport.download_url}`} style={{ width: "100%", maxHeight: "400px", borderRadius: "10px", marginBottom: "1.25rem", background: "#000" }} />
                )}

                <table className="table">
                  <thead>
                    <tr>
                      <th>Timestamp</th>
                      <th>Speaker</th>
                      <th>Tone</th>
                      <th>Original Dialogue</th>
                      <th>Translated Dub</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(dubReport.dialogues || []).map((d) => (
                      <tr key={d.segment_id}>
                        <td style={{ whiteSpace: "nowrap" }}>{d.start_sec}s – {d.end_sec}s</td>
                        <td><strong>{d.speaker_label}</strong></td>
                        <td><span className="pill" style={{ textTransform: "capitalize" }}>{d.emotion}</span></td>
                        <td style={{ color: "var(--text-secondary)" }}>{d.source_text}</td>
                        <td>{d.translated_text}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* VOICE CLONING PROFILES */}
        {activeTab === "profiles" && (
          <div>
            <form className="card" onSubmit={handleEnrollProfile}>
              <h3 style={{ fontSize: "1rem", marginBottom: "0.85rem" }}>Enroll Authorized Speaker Voiceprint</h3>
              <div className="controls-bar" style={{ marginBottom: "0.9rem" }}>
                <div>
                  <label className="field-label">Speaker Name</label>
                  <input type="text" placeholder="e.g. Ashish Gupta" value={spkName} onChange={(e) => setSpkName(e.target.value)} required />
                </div>
                <div>
                  <label className="field-label">Vocal Register</label>
                  <select value={spkGender} onChange={(e) => setSpkGender(e.target.value)}>
                    <option value="male">Male / Boy Register</option>
                    <option value="female">Female / Girl Register</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">Primary Language</label>
                  <select value={spkLang} onChange={(e) => setSpkLang(e.target.value)}>
                    {LANGUAGES.filter((l) => l.code !== "auto").map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                  </select>
                </div>
                <div>
                  <label className="field-label">Record via Mic (6–10s) or Upload WAV</label>
                  <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                    <button type="button" className={`btn ${isRecordingRef ? "btn-danger" : "btn-ghost"}`} onClick={toggleBrowserMicRecord}>
                      <Mic size={14} /> {isRecordingRef ? "Stop Recording" : "Record Mic"}
                    </button>
                    <input type="file" accept="audio/*" onChange={(e) => setSpkAudioFile(e.target.files[0])} />
                  </div>
                </div>
              </div>

              {spkAudioFile && (
                <div style={{ fontSize: "0.82rem", color: "var(--emerald)", marginBottom: "0.75rem" }}>
                  Ready audio sample: {spkAudioFile.name}
                </div>
              )}

              <div className="controls-bar">
                <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.86rem" }}>
                  <input type="checkbox" checked={consentChecked} onChange={(e) => setConsentChecked(e.target.checked)} required />
                  Explicit speaker consent verified for voice cloning.
                </label>
                <input type="text" value={consentNote} onChange={(e) => setConsentNote(e.target.value)} style={{ flex: 1 }} />
                <button className="btn btn-primary" type="submit">Save Voice Profile</button>
              </div>
            </form>

            <div className="card">
              <table className="table">
                <thead>
                  <tr>
                    <th>Profile ID</th>
                    <th>Speaker Name</th>
                    <th>Register</th>
                    <th>Median Pitch</th>
                    <th>Consent Record</th>
                    <th>Test & Manage</th>
                  </tr>
                </thead>
                <tbody>
                  {profiles.map((p) => (
                    <tr key={p.profile_id}>
                      <td><code>{p.profile_id}</code></td>
                      <td><strong>{p.speaker_name}</strong></td>
                      <td style={{ textTransform: "capitalize" }}>{p.gender}</td>
                      <td>{p.median_pitch_hz} Hz</td>
                      <td style={{ color: "var(--text-secondary)" }}>{p.consent_note}</td>
                      <td style={{ display: "flex", gap: "0.5rem" }}>
                        <button
                          className="btn btn-ghost"
                          disabled={previewLoadingId === p.profile_id}
                          onClick={() => handlePreviewProfile(p.profile_id)}
                        >
                          <Volume2 size={14} /> {previewLoadingId === p.profile_id ? "Generating..." : "Test Hindi Clone"}
                        </button>
                        <button className="btn btn-danger" onClick={() => handleDeleteProfile(p.profile_id)}>
                          <Trash2 size={14} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* EMOTION TELEMETRY */}
        {activeTab === "emotion" && (
          <div className="hero-grid">
            <div className="card">
              <h3 style={{ fontSize: "1rem", marginBottom: "0.85rem" }}>Latest Turn Prosody & Acoustic Metrics</h3>
              {latestTurn ? (
                <div style={{ display: "grid", gap: "0.65rem", fontSize: "0.9rem" }}>
                  <div><strong>Primary Emotion:</strong> <span style={{ textTransform: "capitalize" }}>{latestTurn.emotion}</span> ({Math.round(latestTurn.emotion_confidence * 100)}%)</div>
                  <div><strong>Mean Fundamental Frequency (F0):</strong> {latestTurn.acoustics?.mean_pitch_hz} Hz (±{latestTurn.acoustics?.pitch_std_hz} Hz)</div>
                  <div><strong>Articulation Rate:</strong> {latestTurn.acoustics?.speaking_rate} syllables/sec</div>
                  <div><strong>Vocal Intensity:</strong> {latestTurn.acoustics?.intensity_db} dB</div>
                  <div><strong>Pause Ratio:</strong> {Math.round((latestTurn.acoustics?.pause_ratio || 0) * 100)}%</div>
                </div>
              ) : (
                <p style={{ color: "var(--text-secondary)", fontSize: "0.88rem" }}>Run a live translation turn to inspect acoustic prosody metrics.</p>
              )}
            </div>

            <div className="card">
              <h3 style={{ fontSize: "1rem", marginBottom: "0.85rem" }}>Session Emotion Distribution</h3>
              {Object.entries(stats.emotion_distribution || {}).map(([emo, count]) => (
                <div key={emo} style={{ display: "flex", justifyContent: "space-between", padding: "0.55rem 0", borderBottom: "1px solid var(--border-subtle)" }}>
                  <span style={{ textTransform: "capitalize" }}>{emo}</span>
                  <span className="pill">{count} turns</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* SETTINGS */}
        {activeTab === "settings" && (
          <div className="card" style={{ maxWidth: "640px", display: "grid", gap: "1.1rem" }}>
            <div>
              <label className="field-label">Inference Latency vs. Accuracy Profile</label>
              <select value={mode} onChange={(e) => { setMode(e.target.value); syncLiveConfig({ mode: e.target.value }); }}>
                <option value="low_latency">Low-Latency Mode (Whisper Small, 600ms VAD hang)</option>
                <option value="high_accuracy">High-Accuracy Mode (Whisper Medium, 1150ms VAD hang)</option>
              </select>
            </div>

            <div>
              <label className="field-label">Microphone / Earbuds Input Device</label>
              <select value={selectedMic} onChange={(e) => { setSelectedMic(e.target.value); syncLiveConfig({ mic_device_index: Number(e.target.value) }); }}>
                <option value="">System Default Microphone / Earbuds</option>
                {devices.map((d) => <option key={d.index} value={d.index}>[{d.index}] {d.name}</option>)}
              </select>
            </div>

            <label style={{ display: "flex", alignItems: "center", gap: "0.6rem", fontSize: "0.9rem" }}>
              <input
                type="checkbox"
                checked={usingHeadphones}
                onChange={(e) => { setUsingHeadphones(e.target.checked); syncLiveConfig({ using_headphones: e.target.checked }); }}
              />
              Earbuds / Headphones Connected (Prevents speaker feedback loops)
            </label>
          </div>
        )}
      </main>
    </div>
  );
}
