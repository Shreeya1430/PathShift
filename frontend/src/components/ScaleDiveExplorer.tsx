import { useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { api, PatchItem } from '../lib/api';

interface ScaleStop {
  id: string;
  index: string;
  sizeLabel: string;
  logScale: string;
  title: string;
  role: string;
  detail: string;
  formula: string;
  accent: string;
  ringRatio: number; // Relative optical aperture diameter
  visual: 'wsi' | 'region' | 'patch' | 'token' | 'nucleus' | 'vector' | 'logit';
}

const SCALE_STOPS: ScaleStop[] = [
  {
    id: 'wsi',
    index: '01 / 07',
    sizeLabel: '20 mm',
    logScale: '2 × 10⁻² m',
    title: 'Whole-Slide Image (WSI)',
    role: 'Slide-Level MIL Branch',
    detail: 'A scanned sentinel lymph-node glass slide spans ~100,000 × 100,000 pixels (~10 billion pixels). Only a single binary patient/slide label exists across 50 official annotated CAMELYON17 slides.',
    formula: 'Bag B_s = { h_1, h_2, …, h_N } → Gated Attention-MIL',
    accent: '#97a668',
    ringRatio: 1.0,
    visual: 'wsi',
  },
  {
    id: 'region',
    index: '02 / 07',
    sizeLabel: '2 mm',
    logScale: '2 × 10⁻³ m',
    title: 'Tissue Region & Focus',
    role: 'Attention-MIL Aggregation',
    detail: 'Metastatic tumour nests occupy a tiny fraction of each lymph node. Attention-MIL scores each patch weight aₖ via tanh/sigmoid gating.',
    formula: 'a_k = softmax( wᵀ (tanh(V h_k) ⊙ σ(U h_k)) )',
    accent: '#d8b46e',
    ringRatio: 0.78,
    visual: 'region',
  },
  {
    id: 'patch',
    index: '03 / 07',
    sizeLabel: '48 µm',
    logScale: '4.8 × 10⁻⁵ m',
    title: 'WILDS-Camelyon17 Patch',
    role: 'Official Patch Benchmark',
    detail: 'Each PNG tile measures 96 × 96 pixels at 0.5 µm/px. Only the central 32 × 32 px region determines the binary tumour label. Displayed right: a genuine WILDS-Camelyon17 patch served directly from disk.',
    formula: 'x_i ∈ ℝ^(96×96×3),   y_i ∈ {0, 1} on centre 32×32 px',
    accent: '#e27b4f',
    ringRatio: 0.6,
    visual: 'patch',
  },
  {
    id: 'token',
    index: '04 / 07',
    sizeLabel: '8 µm',
    logScale: '8 × 10⁻⁶ m',
    title: 'ViT Patch Sub-Token',
    role: 'Self-Supervised Attention',
    detail: 'Phikon (ViT-B/16 iBOT) slices the resized 224 × 224 patch into a 14 × 14 grid of 16 × 16 px tokens, capturing morphological relationships across cell boundaries that resist simple colour drift.',
    formula: 'Z_0 = [x_cls; E x_p¹; …; E x_p¹⁹⁶] + E_pos',
    accent: '#c93855',
    ringRatio: 0.44,
    visual: 'token',
  },
  {
    id: 'nucleus',
    index: '05 / 07',
    sizeLabel: '6 µm',
    logScale: '6 × 10⁻⁶ m',
    title: 'Cell Nucleus & Optical Density',
    role: 'H&E Stain Shift Origin',
    detail: 'Hospital scanners and dye batches shift Beer–Lambert absorption in optical density space. Rigid Macenko deconvolution aligns dye vectors.',
    formula: 'OD = −log₁₀(I / I₀) ≈ C_H · v_H + C_E · v_E',
    accent: '#c93855',
    ringRatio: 0.34,
    visual: 'nucleus',
  },
  {
    id: 'vector',
    index: '06 / 07',
    sizeLabel: '768-D',
    logScale: 'Latent Manifold',
    title: 'Frozen Feature Embedding',
    role: 'Cached Representation Space',
    detail: 'Each patch maps into a fixed embedding vector cached as compressed .npz archives: Phikon (768-D), DenseNet-121 (1,024-D), and ResNet-50 (2,048-D). A zero-initialized residual adapter tunes only a tiny bottleneck.',
    formula: 'h′ = h + α · W_up( GELU( W_down( LN(h) ) ) )',
    accent: '#d8b46e',
    ringRatio: 0.28,
    visual: 'vector',
  },
  {
    id: 'logit',
    index: '07 / 07',
    sizeLabel: '1 Logit',
    logScale: 'P(y = 1 | x)',
    title: 'Cross-Centre Decision',
    role: 'Calibrated Prediction',
    detail: 'A linear probe or residual adapter outputs binary tumour probability on unseen Hospital Centre 2 (OOD test).',
    formula: 'P(y=1 | h) = σ(wᵀ h + b),   ECE = Σ (|B_m|/N)|p̄_m − ȳ_m|',
    accent: '#e27b4f',
    ringRatio: 0.22,
    visual: 'logit',
  },
];

// Deterministic decorative waveform heights representing vector slot indices (clearly illustrative diagram)
const VECTOR_BARS = Array.from({ length: 36 }, (_, i) =>
  Math.round(18 + 68 * Math.abs(Math.sin(i * 0.62) * Math.cos(i * 0.27) + 0.25 * Math.sin(i * 1.4)))
);

export function ScaleDiveExplorer() {
  const [idx, setIdx] = useState(2); // Open right on the striking real 48 µm WILDS patch!
  const [samplePatch, setSamplePatch] = useState<PatchItem | null>(null);

  useEffect(() => {
    api
      .patches({ center: 2, label: 1, limit: 1 })
      .then((res) => {
        if (res.items.length > 0) setSamplePatch(res.items[0]);
      })
      .catch(() => {});
  }, []);

  const current = SCALE_STOPS[idx];
  const goTo = (next: number) => {
    const clamped = Math.max(0, Math.min(SCALE_STOPS.length - 1, next));
    if (clamped !== idx) {
      setIdx(clamped);
    }
  };

  return (
    <div style={{ width: '100%' }}>
      {/* Interactive Scale Aperture + Narrative Split */}
      <div
        className="df-split"
        style={{
          display: 'grid',
          gridTemplateColumns: 'minmax(0, 0.95fr) minmax(0, 1.05fr)',
          gap: 'clamp(2rem, 5vw, 4.5rem)',
          alignItems: 'center',
        }}
      >
        {/* Left: Neal.fun-style Proportional Optical Aperture Visualizer */}
        <div
          style={{
            minWidth: 0,
            position: 'relative',
            aspectRatio: '1 / 1',
            maxWidth: '470px',
            width: '100%',
            marginInline: 'auto',
            border: '1px solid var(--line-strong)',
            background: 'var(--bg-graphite)',
            boxShadow: 'var(--shadow-subtle)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            overflow: 'hidden',
          }}
        >
          {/* Crosshair Registration Lines (darkroom.engineering) */}
          <div style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
            <div style={{ position: 'absolute', top: '50%', left: 0, right: 0, height: '1px', background: 'var(--line-hairline)' }} />
            <div style={{ position: 'absolute', left: '50%', top: 0, bottom: 0, width: '1px', background: 'var(--line-hairline)' }} />
            <span style={{ position: 'absolute', top: '12px', left: '14px', fontFamily: 'var(--font-mono)', fontSize: '0.62rem', color: 'var(--ink-dim)' }}>
              {current.index}
            </span>
            <span style={{ position: 'absolute', top: '12px', right: '14px', fontFamily: 'var(--font-mono)', fontSize: '0.62rem', color: current.accent }}>
              {current.logScale}
            </span>
            <span style={{ position: 'absolute', bottom: '12px', left: '14px', fontFamily: 'var(--font-mono)', fontSize: '0.62rem', color: 'var(--ink-dim)' }}>
              LOG₁₀ APERTURE
            </span>
          </div>

          {/* Outer Reference Concentric Rings */}
          {[0.92, 0.72, 0.52, 0.34].map((r, i) => (
            <motion.div
              key={i}
              animate={{
                scale: 1 + (idx - 2) * (0.045 + i * 0.015),
                opacity: 0.14 + (i === 1 ? 0.14 : 0),
              }}
              transition={{ type: 'spring', stiffness: 110, damping: 20 }}
              style={{
                position: 'absolute',
                width: `${r * 100}%`,
                height: `${r * 100}%`,
                borderRadius: '50%',
                border: '1px dashed var(--line-strong)',
                pointerEvents: 'none',
              }}
            />
          ))}

          {/* Active Stage Visual */}
          <AnimatePresence mode="wait">
            <motion.div
              key={current.id}
              initial={{ opacity: 0, scale: 0.76 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 1.24 }}
              transition={{ duration: 0.42, ease: [0.22, 1, 0.36, 1] }}
              style={{
                position: 'relative',
                zIndex: 4,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                width: '74%',
                height: '74%',
              }}
            >
              {(current.visual === 'patch' || current.visual === 'token') && samplePatch ? (
                <div style={{ position: 'relative', width: '216px', height: '216px', border: `1px solid ${current.accent}`, padding: '6px', background: 'rgba(12,9,8,0.6)' }}>
                  <img
                    src={api.patchImageUrl(samplePatch.image_id, 'raw')}
                    alt={`Real WILDS-Camelyon17 patch #${samplePatch.image_id}`}
                    style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                  />
                  {current.visual === 'patch' && (
                    <div
                      title="Central 32×32 px labelled region"
                      style={{
                        position: 'absolute',
                        top: '50%',
                        left: '50%',
                        transform: 'translate(-50%, -50%)',
                        width: '33.3%',
                        height: '33.3%',
                        border: '1.5px solid #e27b4f',
                        boxShadow: '0 0 0 9999px rgba(5,4,4,0.22)',
                        pointerEvents: 'none',
                      }}
                    />
                  )}
                  {current.visual === 'token' && (
                    <div
                      style={{
                        position: 'absolute',
                        inset: '6px',
                        display: 'grid',
                        gridTemplateColumns: 'repeat(6, 1fr)',
                        gridTemplateRows: 'repeat(6, 1fr)',
                        pointerEvents: 'none',
                      }}
                    >
                      {Array.from({ length: 36 }).map((_, k) => (
                        <div
                          key={k}
                          style={{
                            border: '0.5px solid rgba(216,180,110,0.42)',
                            background: k === 14 || k === 15 || k === 20 || k === 21 ? 'rgba(201,56,85,0.28)' : 'transparent',
                          }}
                        />
                      ))}
                    </div>
                  )}
                  <div style={{ position: 'absolute', bottom: '-24px', left: 0, right: 0, textAlign: 'center', fontFamily: 'var(--font-mono)', fontSize: '0.6rem', color: 'var(--ink-muted)' }}>
                    REAL PATCH #{samplePatch.image_id} &middot; C{samplePatch.center} &middot; {samplePatch.label_name.toUpperCase()}
                  </div>
                </div>
              ) : current.visual === 'wsi' ? (
                <svg viewBox="0 0 220 220" width="220" height="220" aria-hidden="true">
                  <path d="M40,95 C38,48 92,28 142,46 C188,62 200,124 166,164 C132,202 68,196 46,154 Z" fill="rgba(151,166,104,0.12)" stroke="#97a668" strokeWidth="1.4" />
                  <path d="M98,84 C118,74 148,88 144,116 C140,142 108,148 94,126 Z" fill="rgba(201,56,85,0.26)" stroke="#c93855" strokeWidth="1.2" />
                  <rect x="114" y="98" width="16" height="16" fill="none" stroke="#e27b4f" strokeWidth="1.6" />
                  <text x="110" y="208" textAnchor="middle" fill="var(--ink-muted)" fontSize="9" fontFamily="Consolas, monospace">ILLUSTRATIVE WSI CONTOUR · 100k² PX</text>
                </svg>
              ) : current.visual === 'region' ? (
                <svg viewBox="0 0 220 220" width="220" height="220" aria-hidden="true">
                  {Array.from({ length: 64 }).map((_, k) => {
                    const row = Math.floor(k / 8);
                    const col = k % 8;
                    const dist = Math.hypot(col - 3.6, row - 3.4);
                    const w = Math.max(0, 1 - dist / 4.2);
                    const fill = w > 0.62 ? '#c93855' : w > 0.36 ? '#e27b4f' : w > 0.16 ? '#d8b46e' : 'rgba(245,239,229,0.06)';
                    return <rect key={k} x={24 + col * 22} y={18 + row * 22} width="19" height="19" fill={fill} fillOpacity={0.25 + w * 0.68} />;
                  })}
                  <text x="110" y="208" textAnchor="middle" fill="var(--ink-muted)" fontSize="9" fontFamily="Consolas, monospace">ATTENTION-MIL SCHEMATIC · aₖ WEIGHTS</text>
                </svg>
              ) : current.visual === 'nucleus' ? (
                <svg viewBox="0 0 220 220" width="220" height="220" aria-hidden="true">
                  <circle cx="110" cy="110" r="78" fill="rgba(201,56,85,0.1)" stroke="#c93855" strokeWidth="1" strokeDasharray="4 4" />
                  <circle cx="110" cy="110" r="52" fill="rgba(201,56,85,0.28)" stroke="#e27b4f" strokeWidth="1.5" />
                  <circle cx="102" cy="100" r="14" fill="rgba(216,180,110,0.45)" />
                  <circle cx="126" cy="122" r="9" fill="rgba(245,239,229,0.25)" />
                  <line x1="30" y1="110" x2="190" y2="110" stroke="#d8b46e" strokeWidth="0.9" />
                  <text x="110" y="208" textAnchor="middle" fill="var(--ink-muted)" fontSize="9" fontFamily="Consolas, monospace">BEER-LAMBERT ABSORPTION · ~6 µm</text>
                </svg>
              ) : current.visual === 'vector' ? (
                <div style={{ width: '90%', textAlign: 'center' }}>
                  <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'center', gap: '3px', height: '120px', paddingInline: '8px' }}>
                    {VECTOR_BARS.map((h, k) => (
                      <motion.div
                        key={k}
                        initial={{ scaleY: 0 }}
                        animate={{ scaleY: 1 }}
                        transition={{ delay: k * 0.012, duration: 0.4 }}
                        style={{
                          flex: 1,
                          height: `${h}%`,
                          transformOrigin: 'bottom',
                          background: k % 3 === 0 ? '#e27b4f' : k % 2 === 0 ? '#d8b46e' : '#c93855',
                          opacity: 0.85,
                        }}
                      />
                    ))}
                  </div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.62rem', color: 'var(--ink-muted)', marginTop: '12px' }}>
                    ILLUSTRATIVE VECTOR · ℝ⁷⁶⁸ (PHIKON CLS)
                  </div>
                </div>
              ) : (
                <div style={{ textAlign: 'center' }}>
                  <div style={{ fontFamily: 'var(--font-heading)', fontSize: '4.6rem', color: current.accent, lineHeight: 0.95 }}>
                    LOCO
                  </div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.68rem', letterSpacing: '0.16em', color: 'var(--ink-bone)', marginTop: '0.6rem' }}>
                    5-CENTRE LOCO MEAN
                  </div>
                  <div style={{ fontSize: '0.76rem', color: 'var(--ink-muted)', marginTop: '0.4rem' }}>
                    Phikon Raw + Adapter &middot; Worst Gap 4.9%
                  </div>
                </div>
              )}
            </motion.div>
          </AnimatePresence>
        </div>

        {/* Right: Monumental Scale Readout + Scrub Narrative */}
        <div style={{ minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.7rem', letterSpacing: '0.18em', textTransform: 'uppercase', color: current.accent }}>
              {current.role}
            </span>
            <div style={{ display: 'flex', gap: '0.4rem' }}>
              <button
                type="button"
                aria-label="Zoom out scale"
                onClick={() => goTo(idx - 1)}
                disabled={idx === 0}
                style={{
                  width: '34px',
                  height: '34px',
                  borderRadius: '50%',
                  border: '1px solid var(--line-strong)',
                  background: 'transparent',
                  color: 'var(--ink-primary)',
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  cursor: idx === 0 ? 'not-allowed' : 'pointer',
                  opacity: idx === 0 ? 0.35 : 1,
                }}
              >
                <ChevronLeft size={15} />
              </button>
              <button
                type="button"
                aria-label="Zoom in scale"
                onClick={() => goTo(idx + 1)}
                disabled={idx === SCALE_STOPS.length - 1}
                style={{
                  width: '34px',
                  height: '34px',
                  borderRadius: '50%',
                  border: '1px solid var(--line-strong)',
                  background: 'transparent',
                  color: 'var(--ink-primary)',
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  cursor: idx === SCALE_STOPS.length - 1 ? 'not-allowed' : 'pointer',
                  opacity: idx === SCALE_STOPS.length - 1 ? 0.35 : 1,
                }}
              >
                <ChevronRight size={15} />
              </button>
            </div>
          </div>

          <AnimatePresence mode="wait">
            <motion.div
              key={current.id}
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -14 }}
              transition={{ duration: 0.32 }}
            >
              <div style={{ fontFamily: 'var(--font-heading)', fontSize: 'clamp(3.2rem, 6.2vw, 5.4rem)', lineHeight: 0.92, color: current.accent, marginBottom: '0.5rem' }}>
                {current.sizeLabel}
              </div>
              <h3 style={{ fontFamily: 'var(--font-heading)', fontSize: 'clamp(1.7rem, 2.8vw, 2.4rem)', fontWeight: 400, color: 'var(--ink-primary)', margin: '0 0 1rem' }}>
                {current.title}
              </h3>
              <p style={{ fontSize: '0.98rem', lineHeight: 1.72, color: 'var(--ink-muted)', maxWidth: '52ch', margin: '0 0 1.4rem' }}>
                {current.detail}
              </p>
              <div
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.78rem',
                  color: 'var(--ink-bone)',
                  borderLeft: `2px solid ${current.accent}`,
                  padding: '0.65rem 1rem',
                  background: 'var(--glass-bg-soft)',
                }}
              >
                {current.formula}
              </div>
            </motion.div>
          </AnimatePresence>
        </div>
      </div>

      {/* Neal.fun Logarithmic Ruler Scrubber */}
      <div style={{ marginTop: '2.8rem', paddingTop: '1.4rem', borderTop: '1px solid var(--line-hairline)' }}>
        <input
          type="range"
          min={0}
          max={SCALE_STOPS.length - 1}
          step={1}
          value={idx}
          onChange={(e) => goTo(Number(e.target.value))}
          aria-label="Zoom across computational pathology scales"
          style={{ width: '100%', accentColor: '#e27b4f', cursor: 'pointer', marginBottom: '0.9rem' }}
        />
        <div style={{ display: 'grid', gridTemplateColumns: `repeat(${SCALE_STOPS.length}, minmax(0, 1fr))`, gap: '0.35rem' }}>
          {SCALE_STOPS.map((stop, sIdx) => {
            const active = sIdx === idx;
            return (
              <button
                key={stop.id}
                type="button"
                onClick={() => goTo(sIdx)}
                style={{
                  border: 'none',
                  borderTop: `2px solid ${active ? stop.accent : 'var(--line-hairline)'}`,
                  background: 'transparent',
                  padding: '0.55rem 0.25rem',
                  textAlign: 'left',
                  cursor: 'pointer',
                  transition: 'border-color 0.2s ease',
                }}
              >
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.7rem', fontWeight: 700, color: active ? stop.accent : 'var(--ink-dim)' }}>
                  {stop.sizeLabel}
                </div>
                <div className="scale-stop-name" style={{ fontSize: '0.7rem', color: active ? 'var(--ink-primary)' : 'var(--ink-muted)', marginTop: '0.12rem', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                  {stop.title.split(' ')[0]}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      <style>{`
        @media (max-width: 720px) {
          .scale-stop-name { display: none; }
        }
      `}</style>
    </div>
  );
}
