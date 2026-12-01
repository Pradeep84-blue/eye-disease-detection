import React, { useState, useEffect, useRef } from 'react';
import { Eye, UploadCloud, AlertCircle, RefreshCw } from 'lucide-react';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const BADGE_COLORS = {
  Normal: { bg: '#dcfce7', text: '#166534', bar: '#16a34a' },
  Cataract: { bg: '#fef3c7', text: '#92400e', bar: '#d97706' },
  'Diabetic Retinopathy': { bg: '#fee2e2', text: '#991b1b', bar: '#dc2626' },
  Glaucoma: { bg: '#ede9fe', text: '#5b21b6', bar: '#7c3aed' }
};

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [backendOnline, setBackendOnline] = useState(null);
  const [models, setModels] = useState([]);
  const [selectedModelId, setSelectedModelId] = useState('');
  const fileInputRef = useRef(null);

  useEffect(() => {
    checkBackend();
    const timer = setInterval(checkBackend, 15000);
    return () => clearInterval(timer);
  }, []);

  const checkBackend = async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/ping`);
      if (!res.ok) {
        setBackendOnline(false);
        return;
      }
      setBackendOnline(true);
      const modelsRes = await fetch(`${API_BASE_URL}/models`);
      if (modelsRes.ok) {
        const data = await modelsRes.json();
        setModels(data.models || []);
        setSelectedModelId((prev) => prev || data.default_model || '');
      }
    } catch {
      setBackendOnline(false);
    }
  };

  const handleFileSelect = (selected) => {
    if (!selected) return;
    if (!selected.type.startsWith('image/')) {
      setError('Please select a valid image file (JPG, JPEG, or PNG).');
      return;
    }
    setError(null);
    setResult(null);
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handlePredict = async () => {
    if (!file) return;
    setIsLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const query = selectedModelId ? `?model_id=${encodeURIComponent(selectedModelId)}` : '';
      const response = await fetch(`${API_BASE_URL}/predict${query}`, {
        method: 'POST',
        body: formData
      });
      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || `Request failed (${response.status})`);
      }
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || 'Could not connect to backend server.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleClear = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const badgeStyle = result
    ? (BADGE_COLORS[result.class] || { bg: '#dbeafe', text: '#1e40af', bar: '#2563eb' })
    : null;
  const confidencePct = result
    ? (parseFloat(result.confidence) * (result.confidence <= 1.0 ? 100 : 1)).toFixed(2)
    : '0.00';
  const probabilities = result?.probabilities ? Object.entries(result.probabilities) : [];
  const clinical = result?.clinical_info || {};

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* Simple Top Header */}
      <header style={{
        backgroundColor: '#ffffff',
        borderBottom: '1px solid var(--border)',
        padding: '0.9rem 1.5rem'
      }}>
        <div style={{
          maxWidth: '960px',
          margin: '0 auto',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '0.75rem'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <Eye size={24} color="#2563eb" />
            <h1 style={{ fontSize: '1.2rem', fontWeight: 700 }}>Eye Disease Detection</h1>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', flexWrap: 'wrap' }}>
            {models.length > 1 && (
              <select
                value={selectedModelId}
                onChange={(e) => {
                  setSelectedModelId(e.target.value);
                  setResult(null);
                }}
                style={{
                  padding: '0.35rem 0.65rem',
                  borderRadius: '6px',
                  border: '1px solid var(--border)',
                  backgroundColor: '#ffffff',
                  fontSize: '0.85rem',
                  color: 'var(--text-main)'
                }}
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id} ({m.architecture})
                  </option>
                ))}
              </select>
            )}

            <span style={{
              fontSize: '0.82rem',
              color: backendOnline ? '#16a34a' : (backendOnline === null ? '#d97706' : '#dc2626'),
              fontWeight: 600
            }}>
              ● {backendOnline ? 'Server Online' : (backendOnline === null ? 'Connecting...' : 'Server Offline')}
            </span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main style={{ flex: 1, maxWidth: '960px', width: '100%', margin: '2rem auto', padding: '0 1.25rem' }}>
        <div style={{ textAlign: 'center', marginBottom: '1.75rem' }}>
          <h2 style={{ fontSize: '1.6rem', fontWeight: 700, marginBottom: '0.35rem' }}>
            Retinal Image Classification
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem' }}>
            Upload an eye fundus image to detect <strong>Cataract</strong>, <strong>Diabetic Retinopathy</strong>, <strong>Glaucoma</strong>, or <strong>Normal</strong>.
          </p>
        </div>

        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
          gap: '1.5rem',
          alignItems: 'start'
        }}>
          {/* Left Card: Upload */}
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
              <h3 style={{ fontSize: '1.05rem', fontWeight: 600 }}>Upload Image</h3>
              {preview && (
                <button onClick={handleClear} className="btn-secondary" style={{ padding: '0.35rem 0.7rem', fontSize: '0.82rem' }}>
                  <RefreshCw size={14} /> Clear
                </button>
              )}
            </div>

            <div
              onDrop={handleDrop}
              onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
              onDragLeave={(e) => { e.preventDefault(); setIsDragging(false); }}
              onClick={() => fileInputRef.current?.click()}
              style={{
                border: `2px dashed ${isDragging ? '#2563eb' : '#cbd5e1'}`,
                backgroundColor: isDragging ? '#eff6ff' : '#f8fafc',
                borderRadius: '8px',
                padding: preview ? '0.75rem' : '2.5rem 1rem',
                textAlign: 'center',
                cursor: 'pointer'
              }}
            >
              <input
                type="file"
                ref={fileInputRef}
                onChange={(e) => handleFileSelect(e.target.files?.[0])}
                accept="image/*"
                style={{ display: 'none' }}
              />

              {preview ? (
                <div>
                  <img
                    src={preview}
                    alt="Uploaded eye scan"
                    style={{
                      width: '100%',
                      maxHeight: '280px',
                      objectFit: 'contain',
                      borderRadius: '6px',
                      backgroundColor: '#000000'
                    }}
                  />
                  <p style={{ marginTop: '0.6rem', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                    Click or drop another image to replace
                  </p>
                </div>
              ) : (
                <div>
                  <UploadCloud size={36} color="#2563eb" style={{ marginBottom: '0.6rem' }} />
                  <p style={{ fontWeight: 600, marginBottom: '0.25rem' }}>
                    Drag &amp; drop an eye image here
                  </p>
                  <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginBottom: '0.9rem' }}>
                    Supports JPG, JPEG, PNG
                  </p>
                  <span className="btn-secondary" style={{ fontSize: '0.85rem' }}>
                    Choose File
                  </span>
                </div>
              )}
            </div>

            {preview && (
              <button
                onClick={handlePredict}
                disabled={isLoading || backendOnline === false}
                className="btn-primary"
                style={{ width: '100%', marginTop: '1rem' }}
              >
                {isLoading ? 'Predicting...' : 'Predict Eye Disease'}
              </button>
            )}

            {error && (
              <div style={{
                marginTop: '0.9rem',
                padding: '0.75rem',
                borderRadius: '8px',
                backgroundColor: '#fee2e2',
                color: '#991b1b',
                fontSize: '0.85rem',
                display: 'flex',
                alignItems: 'center',
                gap: '0.45rem'
              }}>
                <AlertCircle size={16} />
                <span>{error}</span>
              </div>
            )}
          </div>

          {/* Right Card: Prediction Result */}
          <div className="card">
            <h3 style={{ fontSize: '1.05rem', fontWeight: 600, marginBottom: '1rem' }}>
              Prediction Result
            </h3>

            {result ? (
              <div>
                <div style={{
                  backgroundColor: badgeStyle.bg,
                  color: badgeStyle.text,
                  padding: '1rem',
                  borderRadius: '8px',
                  marginBottom: '1.25rem',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center'
                }}>
                  <div>
                    <div style={{ fontSize: '0.75rem', fontWeight: 600, textTransform: 'uppercase' }}>
                      Detected Class
                    </div>
                    <div style={{ fontSize: '1.4rem', fontWeight: 700 }}>
                      {result.class}
                    </div>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontSize: '0.75rem', fontWeight: 600, textTransform: 'uppercase' }}>
                      Confidence
                    </div>
                    <div style={{ fontSize: '1.3rem', fontWeight: 700 }}>
                      {confidencePct}%
                    </div>
                  </div>
                </div>

                {/* Class Probabilities */}
                <div style={{ marginBottom: '1.25rem' }}>
                  <p style={{ fontSize: '0.88rem', fontWeight: 600, marginBottom: '0.55rem' }}>
                    Class Probabilities
                  </p>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                    {probabilities.map(([cls, prob]) => {
                      const pct = (prob * 100).toFixed(1);
                      const barColor = (BADGE_COLORS[cls] && BADGE_COLORS[cls].bar) || '#2563eb';
                      return (
                        <div key={cls}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.2rem' }}>
                            <span>{cls}</span>
                            <span style={{ fontWeight: 600 }}>{pct}%</span>
                          </div>
                          <div style={{ height: '7px', backgroundColor: '#e2e8f0', borderRadius: '999px', overflow: 'hidden' }}>
                            <div style={{ height: '100%', width: `${pct}%`, backgroundColor: barColor }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {clinical.description && (
                  <div style={{
                    backgroundColor: '#f8fafc',
                    border: '1px solid var(--border)',
                    borderRadius: '8px',
                    padding: '0.85rem',
                    marginBottom: '0.9rem',
                    fontSize: '0.85rem'
                  }}>
                    <strong>About:</strong> {clinical.description}
                  </div>
                )}

                {clinical.recommendations && clinical.recommendations.length > 0 && (
                  <div style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
                    <strong style={{ color: 'var(--text-main)' }}>Suggested Next Steps:</strong>
                    <ul style={{ paddingLeft: '1.2rem', marginTop: '0.3rem' }}>
                      {clinical.recommendations.map((rec, i) => (
                        <li key={i} style={{ marginBottom: '0.2rem' }}>{rec}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ) : (
              <div style={{ padding: '2.5rem 1rem', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
                Upload an image on the left and click <strong>Predict Eye Disease</strong> to view the classification result.
              </div>
            )}
          </div>
        </div>
      </main>

      <footer style={{
        textAlign: 'center',
        padding: '1rem',
        fontSize: '0.82rem',
        color: 'var(--text-muted)',
        borderTop: '1px solid var(--border)',
        backgroundColor: '#ffffff'
      }}>
        Eye Disease Detection Project • Built with TensorFlow, FastAPI &amp; React
      </footer>
    </div>
  );
}
