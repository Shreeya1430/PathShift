import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { api, fmtPct, SlideViewerData } from '../lib/api';

const OOD_SLIDES = [
  { id: 'c2_s28_p051_n2', label: 'C2 · Tumour (#28)', tag: 'POS' },
  { id: 'c2_s22_p042_n3', label: 'C2 · Tumour (#22)', tag: 'POS' },
  { id: 'c2_s29_p052_n1', label: 'C2 · Tumour (#29)', tag: 'POS' },
  { id: 'c2_s24_p045_n1', label: 'C2 · Normal (#24)', tag: 'NEG' },
];

const BACKBONES = [
  { id: 'phikon', label: 'Phikon' },
  { id: 'resnet50_imagenet', label: 'ResNet-50' },
  { id: 'densenet121_imagenet', label: 'DenseNet-121' },
];

function heatColor(v: number): string {
  const c = Math.max(0, Math.min(1, v));
  if (c < 0.35) return `rgba(164, 184, 118, ${0.22 + c * 0.8})`;
  if (c < 0.68) return `rgba(223, 190, 120, ${0.42 + (c - 0.35) * 1.1})`;
  return `rgba(209, 73, 100, ${0.65 + (c - 0.68) * 1.1})`;
}

/**
 * Interactive Whole-Slide Attention-MIL Heatmap Lens (Active Theory × Hello Monday).
 * Visualizes genuine Centre 2 OOD patch coordinates, real Attention-MIL weights (aₖ),
 * threshold filtering, and a live magnifying loupe fetching real PNG tissue tiles.
 */
export function AttentionMilLens() {
  const [slideId, setSlideId] = useState(OOD_SLIDES[0].id);
  const [backbone, setBackbone] = useState('phikon');
  const [overlay, setOverlay] = useState<'attention' | 'prob' | 'gt'>('attention');
  const [threshold, setThreshold] = useState(0);
  const [data, setData] = useState<SlideViewerData | null>(null);
  const [hovered, setHovered] = useState<SlideViewerData['patches'][number] | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    api
      .slideViewer(slideId, backbone)
      .then((res) => {
        if (!alive) return;
        setData(res);
        // Auto-pick the highest-attention patch for immediate visual payoff
        const top = [...res.patches].sort((a, b) => (b.attention_norm || 0) - (a.attention_norm || 0))[0];
        setHovered(top || null);
      })
      .catch(() => {})
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, [slideId, backbone]);

  const spanX = data ? Math.max(1, data.bounds.max_x - data.bounds.min_x) : 1;
  const spanY = data ? Math.max(1, data.bounds.max_y - data.bounds.min_y) : 1;

  return (
    <div style={{ display: 'grid', gap: '1.4rem' }}>
      {/* Interactive Controls Bar */}
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '0.85rem' }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
          {OOD_SLIDES.map((s) => {
            const act = slideId === s.id;
            return (
              <button
                key={s.id}
                type="button"
                data-cursor="LOAD"
                onClick={() => setSlideId(s.id)}
                style={{
                  padding: '0.38rem 0.8rem',
                  borderRadius: '999px',
                  border: `1px solid ${act ? '#e4794f' : 'rgba(247,241,232,0.24)'}`,
                  background: act ? '#e4794f' : 'rgba(22,18,16,0.45)',
                  color: act ? '#1c1714' : '#e5dccf',
                  fontSize: '0.7rem',
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                {s.label}
              </button>
            );
          })}
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
          {BACKBONES.map((b) => {
            const act = backbone === b.id;
            return (
              <button
                key={b.id}
                type="button"
                onClick={() => setBackbone(b.id)}
                style={{
                  padding: '0.38rem 0.78rem',
                  borderRadius: '999px',
                  border: `1px solid ${act ? '#dfbe78' : 'rgba(247,241,232,0.2)'}`,
                  background: act ? '#dfbe78' : 'transparent',
                  color: act ? '#1c1714' : '#c9beb0',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.66rem',
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                {b.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Spatial Slide Map + Magnifying Loupe */}
      <div className="df-split" style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.38fr) minmax(0, 0.82fr)', gap: '1.6rem', alignItems: 'stretch' }}>
        <div
          data-cursor="INSPECT"
          style={{
            minWidth: 0,
            position: 'relative',
            height: '360px',
            background: '#221d1a',
            border: '1px solid rgba(247,241,232,0.22)',
            overflow: 'hidden',
          }}
        >
          {/* Coordinate Gridlines */}
          <div className="hud-grid-bg" style={{ position: 'absolute', inset: 0, opacity: 0.45, pointerEvents: 'none' }} />

          {data && (
            <div style={{ position: 'absolute', inset: '22px' }}>
              {data.patches.map((p) => {
                const lx = ((p.x_coord - data.bounds.min_x) / spanX) * 100;
                const ly = ((p.y_coord - data.bounds.min_y) / spanY) * 100;
                const score =
                  overlay === 'attention'
                    ? p.attention_norm
                    : overlay === 'prob'
                    ? p.pred_prob ?? 0
                    : p.ground_truth;
                const dim = overlay === 'attention' && p.attention_norm * 100 < threshold;
                const isSel = hovered?.image_id === p.image_id;
                const size = isSel ? 18 : 10 + p.attention_norm * 10;

                return (
                  <motion.button
                    key={p.image_id}
                    type="button"
                    onMouseEnter={() => setHovered(p)}
                    onClick={() => setHovered(p)}
                    animate={{
                      scale: isSel ? 1.28 : 1,
                      opacity: dim ? 0.14 : 0.94,
                    }}
                    transition={{ type: 'spring', stiffness: 320, damping: 22 }}
                    title={`Patch #${p.image_id} · aₖ=${p.attention_weight?.toFixed(4)}`}
                    style={{
                      position: 'absolute',
                      left: `${Math.max(2, Math.min(98, lx))}%`,
                      top: `${Math.max(2, Math.min(98, ly))}%`,
                      transform: 'translate(-50%, -50%)',
                      width: `${size}px`,
                      height: `${size}px`,
                      borderRadius: '50%',
                      border: isSel ? '2px solid #f7f1e8' : '1px solid rgba(28,23,20,0.45)',
                      background:
                        overlay === 'gt'
                          ? p.ground_truth === 1
                            ? '#e4794f'
                            : '#a4b876'
                          : heatColor(score),
                      boxShadow: isSel ? '0 0 18px rgba(228,121,79,0.75)' : 'none',
                      cursor: 'pointer',
                      padding: 0,
                    }}
                  />
                );
              })}
            </div>
          )}

          {/* Live Slide Probability Pill */}
          <div
            style={{
              position: 'absolute',
              top: '12px',
              left: '14px',
              padding: '0.35rem 0.72rem',
              background: 'rgba(18,14,12,0.82)',
              border: '1px solid rgba(247,241,232,0.2)',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.62rem',
              color: '#f7f1e8',
            }}
          >
            {loading ? 'LOADING SLIDE…' : data ? `MIL P(TUMOUR) = ${fmtPct(data.mil_slide_tumor_prob, 2)} · GT: ${data.slide_label === 1 ? 'POS' : 'NEG'}` : '—'}
          </div>

          {/* Overlay Switcher */}
          <div style={{ position: 'absolute', bottom: '12px', left: '14px', display: 'flex', gap: '0.35rem' }}>
            {([['attention', 'Attention aₖ'], ['prob', 'P(Tumour)'], ['gt', 'Ground Truth']] as const).map(([id, lbl]) => (
              <button
                key={id}
                type="button"
                onClick={() => setOverlay(id)}
                style={{
                  padding: '0.28rem 0.62rem',
                  border: `1px solid ${overlay === id ? '#e4794f' : 'rgba(247,241,232,0.22)'}`,
                  background: overlay === id ? '#e4794f' : 'rgba(18,14,12,0.78)',
                  color: overlay === id ? '#1c1714' : '#c9beb0',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.58rem',
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        {/* Right: Real Patch Magnifying Loupe + Threshold Filter */}
        <div
          style={{
            minWidth: 0,
            padding: '1.35rem',
            background: 'rgba(22,18,16,0.68)',
            border: '1px solid rgba(247,241,232,0.18)',
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
            gap: '1rem',
          }}
        >
          {hovered ? (
            <div>
              <div style={{ display: 'flex', gap: '0.9rem', alignItems: 'center', marginBottom: '0.9rem' }}>
                <img
                  src={api.patchImageUrl(hovered.image_id, 'raw')}
                  alt={`Magnified real patch #${hovered.image_id}`}
                  style={{ width: '92px', height: '92px', objectFit: 'cover', border: '1px solid #e4794f', flexShrink: 0 }}
                />
                <div style={{ minWidth: 0 }}>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.6rem', color: '#dfbe78', letterSpacing: '0.12em' }}>
                    LOUPE &middot; #{hovered.image_id}
                  </div>
                  <div style={{ fontFamily: 'var(--font-heading)', fontSize: '1.55rem', color: '#f7f1e8', lineHeight: 1.05, marginBlock: '0.2rem' }}>
                    {hovered.ground_truth === 1 ? 'Tumour Nest' : 'Normal Tissue'}
                  </div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.62rem', color: '#c9beb0' }}>
                    ({hovered.x_coord}, {hovered.y_coord})
                  </div>
                </div>
              </div>

              <div style={{ display: 'grid', gap: '0.45rem', fontFamily: 'var(--font-mono)', fontSize: '0.68rem', color: '#c9beb0' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid rgba(247,241,232,0.12)', paddingBottom: '0.32rem' }}>
                  <span>Attention aₖ</span>
                  <strong style={{ color: '#dfbe78' }}>{hovered.attention_weight?.toFixed(4) ?? '—'}</strong>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid rgba(247,241,232,0.12)', paddingBottom: '0.32rem' }}>
                  <span>Patch P(Tumour)</span>
                  <strong style={{ color: '#e4794f' }}>{fmtPct(hovered.pred_prob)}</strong>
                </div>
              </div>
            </div>
          ) : (
            <div style={{ fontSize: '0.84rem', color: '#c9beb0' }}>Hover any dot in the slide mosaic to magnify its real tissue tile.</div>
          )}

          <div style={{ borderTop: '1px solid rgba(247,241,232,0.14)', paddingTop: '0.85rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: '0.62rem', color: '#dfbe78', marginBottom: '0.4rem' }}>
              <span>ISOLATE TOP ATTENTION</span>
              <span>&ge; {threshold}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={95}
              step={5}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              aria-label="Filter visible slide patches by normalized attention threshold"
              style={{ width: '100%', accentColor: '#e4794f', cursor: 'pointer' }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
