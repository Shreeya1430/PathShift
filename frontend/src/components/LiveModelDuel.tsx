import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Play, RefreshCw } from 'lucide-react';
import { api, BACKBONE_COLORS, fmtPct, PatchItem } from '../lib/api';

const STAINS = [
  { id: 'raw', label: 'Raw RGB' },
  { id: 'macenko_norm', label: 'Macenko' },
  { id: 'reinhard_norm', label: 'Reinhard' },
  { id: 'stain_aug', label: 'Stain Aug' },
];

/**
 * REAL live PyTorch inference duel directly inside the homepage.
 * Fetches genuine Centre 2 OOD patches and calls POST /api/inference/compare
 * to race Phikon, DenseNet-121, and ResNet-50 on demand.
 */
export function LiveModelDuel() {
  const [samples, setSamples] = useState<PatchItem[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [stain, setStain] = useState('raw');
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([
      api.patches({ center: 2, label: 1, limit: 2 }),
      api.patches({ center: 2, label: 0, limit: 2 }),
    ])
      .then(([pos, neg]) => {
        const list = [...pos.items, ...neg.items];
        setSamples(list);
        if (list.length > 0) setSelectedId(list[0].image_id);
      })
      .catch(() => {});
  }, []);

  const runDuel = async () => {
    if (!selectedId) return;
    setRunning(true);
    setError(null);
    try {
      const res = await api.comparePatch({ image_id: selectedId, stain_mode: stain });
      setResult(res);
    } catch (e: any) {
      setError(e?.message || 'Inference call failed');
    } finally {
      setRunning(false);
    }
  };

  const activePatch = samples.find((s) => s.image_id === selectedId);
  const allPreds: any[] = result?.predictions || [];
  const strategyKey = stain === 'macenko_norm' ? 'macenko_linear' : stain === 'reinhard_norm' ? 'reinhard_linear' : stain === 'stain_aug' ? 'stain_aug_adapter' : 'raw_linear';
  const matched = allPreds.filter((p) => p.strategy_id === strategyKey);
  const predictions: any[] = matched.length > 0 ? matched : allPreds.filter((p) => p.strategy_id === 'raw_linear');

  return (
    <div style={{ display: 'grid', gap: '1.3rem' }}>
      <div className="df-split" style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 0.9fr) minmax(0, 1.1fr)', gap: '1.6rem', alignItems: 'center' }}>
        {/* Left: Real OOD Patch Picker + Stain Mode + Run */}
        <div style={{ minWidth: 0, display: 'grid', gap: '1rem' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '0.55rem' }}>
            {samples.map((p) => {
              const act = selectedId === p.image_id;
              return (
                <button
                  key={p.image_id}
                  type="button"
                  data-cursor="PICK"
                  onClick={() => { setSelectedId(p.image_id); setResult(null); }}
                  style={{
                    padding: '3px',
                    background: act ? '#e4794f' : 'rgba(22,18,16,0.55)',
                    border: `1px solid ${act ? '#e4794f' : 'rgba(247,241,232,0.18)'}`,
                    cursor: 'pointer',
                    textAlign: 'left',
                  }}
                >
                  <img
                    src={api.patchImageUrl(p.image_id, stain)}
                    alt={`Centre 2 sample #${p.image_id}`}
                    style={{ width: '100%', aspectRatio: '1 / 1', objectFit: 'cover', display: 'block' }}
                  />
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.54rem', color: act ? '#1c1714' : '#c9beb0', padding: '3px 2px 1px', fontWeight: 700 }}>
                    {p.label === 1 ? 'POS' : 'NEG'} #{p.image_id}
                  </div>
                </button>
              );
            })}
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', alignItems: 'center' }}>
            {STAINS.map((st) => {
              const act = stain === st.id;
              return (
                <button
                  key={st.id}
                  type="button"
                  onClick={() => { setStain(st.id); setResult(null); }}
                  style={{
                    padding: '0.36rem 0.78rem',
                    borderRadius: '999px',
                    border: `1px solid ${act ? '#dfbe78' : 'rgba(247,241,232,0.22)'}`,
                    background: act ? '#dfbe78' : 'transparent',
                    color: act ? '#1c1714' : '#c9beb0',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.64rem',
                    fontWeight: 700,
                    cursor: 'pointer',
                  }}
                >
                  {st.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            data-cursor="RUN"
            disabled={running || !selectedId}
            onClick={runDuel}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '0.5rem',
              padding: '0.82rem 1.4rem',
              borderRadius: '999px',
              border: '1px solid #e4794f',
              background: '#e4794f',
              color: '#1c1714',
              fontSize: '0.78rem',
              fontWeight: 700,
              letterSpacing: '0.08em',
              textTransform: 'uppercase',
              cursor: running ? 'wait' : 'pointer',
            }}
          >
            {running ? <RefreshCw size={14} className="spin" /> : <Play size={14} />}
            {running ? 'Running Real PyTorch Inference…' : 'Run Live 3-Model Inference'}
          </button>
        </div>

        {/* Right: Live Model Race Output Gauges */}
        <div style={{ minWidth: 0, padding: '1.45rem', background: 'rgba(22,18,16,0.72)', border: '1px solid rgba(247,241,232,0.18)', minHeight: '190px', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          {error && <div style={{ color: '#e36a81', fontSize: '0.82rem' }}>{error}</div>}
          {!result && !error && (
            <div style={{ color: '#c9beb0', fontSize: '0.88rem', lineHeight: 1.6 }}>
              Select any real unseen <strong style={{ color: '#f7f1e8' }}>Centre 2</strong> patch
              {activePatch ? ` (#${activePatch.image_id}, ground truth: ${activePatch.label_name.toUpperCase()})` : ''} and click{' '}
              <strong style={{ color: '#e4794f' }}>Run Live 3-Model Inference</strong> to execute real PyTorch predictions on the backend.
            </div>
          )}

          {predictions.length > 0 && (
            <div style={{ display: 'grid', gap: '0.95rem' }}>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.62rem', letterSpacing: '0.14em', color: '#dfbe78' }}>
                {allPreds.length} REAL CHECKPOINTS &middot; GT: {activePatch?.label === 1 ? 'TUMOUR' : 'NORMAL'} &middot; {strategyKey.toUpperCase()}
              </div>
              {predictions.map((pr: any) => {
                const prob = pr.tumor_probability ?? 0;
                const predLabel = pr.prediction === 'tumor' ? 1 : 0;
                const correct = activePatch ? predLabel === activePatch.label : null;
                const col = BACKBONE_COLORS[pr.backbone] || '#e4794f';
                return (
                  <div key={`${pr.backbone}-${pr.strategy_id}`}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', fontSize: '0.8rem', marginBottom: '0.3rem' }}>
                      <span style={{ color: '#f7f1e8', fontWeight: 700 }}>{pr.backbone_name || pr.backbone}</span>
                      <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.72rem', color: correct === false ? '#d14964' : col }}>
                        P(T) {fmtPct(prob, 1)} {correct !== null ? (correct ? '· ✓' : '· ✗') : ''}
                      </span>
                    </div>
                    <div style={{ height: '6px', background: 'rgba(247,241,232,0.1)', overflow: 'hidden' }}>
                      <motion.div
                        initial={{ scaleX: 0 }}
                        animate={{ scaleX: Math.max(0.01, Math.min(1, prob)) }}
                        transition={{ duration: 0.75, ease: [0.22, 1, 0.36, 1] }}
                        style={{ height: '100%', width: '100%', transformOrigin: '0% 50%', background: col }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
