import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { api, PatchItem } from '../lib/api';
import type { StainMix } from './MicroscopeStageCanvas';

interface StainCurtainCompareProps {
  stainMix: StainMix;
  onChangeMix: (mix: StainMix) => void;
  activePreset: number;
  onSelectPreset: (c: number) => void;
  presets: Record<number, { label: string; mix: StainMix }>;
}

const MODES = [
  { id: 'macenko_norm', label: 'Macenko', note: 'Preview · research use only' },
  { id: 'reinhard_norm', label: 'Reinhard', note: 'Preview · research use only' },
  { id: 'stain_aug', label: 'Stain Aug', note: 'Preview · research use only' },
] as const;

export function StainCurtainCompare({
  stainMix,
  onChangeMix,
  activePreset,
  onSelectPreset,
  presets,
}: StainCurtainCompareProps) {
  const [patch, setPatch] = useState<PatchItem | null>(null);
  const [compareMode, setCompareMode] = useState<'macenko_norm' | 'reinhard_norm' | 'stain_aug'>('macenko_norm');
  const [split, setSplit] = useState(52);

  useEffect(() => {
    api
      .patches({ center: activePreset, label: 1, limit: 1 })
      .then((res) => {
        if (res.items.length > 0) setPatch(res.items[0]);
      })
      .catch(() => {});
  }, [activePreset]);

  const liveDeltaE = (
    Math.hypot(
      stainMix.hematoxylin - presets[0].mix.hematoxylin,
      stainMix.eosin - presets[0].mix.eosin,
      (stainMix.scannerTemp - presets[0].mix.scannerTemp) * 0.5
    ) * 18.4
  ).toFixed(1);

  const modeMeta = MODES.find((m) => m.id === compareMode)!;

  return (
    <div
      className="df-split"
      style={{
        display: 'grid',
        gridTemplateColumns: 'minmax(0, 0.95fr) minmax(0, 1.05fr)',
        gap: 'clamp(2rem, 5vw, 4.5rem)',
        alignItems: 'center',
      }}
    >
      {/* Left: Real WILDS Patch Draggable Curtain Comparator */}
      <div style={{ minWidth: 0 }}>
        <div
          style={{
            position: 'relative',
            aspectRatio: '1 / 1',
            maxWidth: '430px',
            width: '100%',
            border: '1px solid var(--line-strong)',
            background: 'var(--bg-deep)',
            overflow: 'hidden',
            userSelect: 'none',
          }}
        >
          {patch ? (
            <>
              {/* Base: Transformed Stain Image */}
              <img
                src={api.patchImageUrl(patch.image_id, compareMode)}
                alt={`${modeMeta.label} processed real WILDS patch #${patch.image_id}`}
                style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
              />
              {/* Clipped Top: Raw Original Image */}
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  clipPath: `inset(0 ${100 - split}% 0 0)`,
                  pointerEvents: 'none',
                }}
              >
                <img
                  src={api.patchImageUrl(patch.image_id, 'raw')}
                  alt={`Raw original real WILDS patch #${patch.image_id}`}
                  style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                />
              </div>
              {/* Razor brass curtain divider */}
              <div
                style={{
                  position: 'absolute',
                  top: 0,
                  bottom: 0,
                  left: `${split}%`,
                  width: '1.5px',
                  background: '#d8b46e',
                  boxShadow: '0 0 12px rgba(216,180,110,0.8)',
                  pointerEvents: 'none',
                }}
              />
              <span style={{ position: 'absolute', top: '12px', left: '12px', padding: '0.2rem 0.52rem', background: 'rgba(5,4,4,0.82)', fontFamily: 'var(--font-mono)', fontSize: '0.6rem', color: '#f5efe5', letterSpacing: '0.1em' }}>
                RAW · C{patch.center}
              </span>
              <span style={{ position: 'absolute', top: '12px', right: '12px', padding: '0.2rem 0.52rem', background: 'rgba(5,4,4,0.82)', fontFamily: 'var(--font-mono)', fontSize: '0.6rem', color: '#e27b4f', letterSpacing: '0.1em' }}>
                {modeMeta.label.toUpperCase()}
              </span>
              <input
                type="range"
                min={4}
                max={96}
                value={split}
                onChange={(e) => setSplit(Number(e.target.value))}
                aria-label="Drag split curtain between raw and processed WILDS patch"
                style={{
                  position: 'absolute',
                  inset: 0,
                  width: '100%',
                  height: '100%',
                  opacity: 0,
                  cursor: 'ew-resize',
                  margin: 0,
                }}
              />
            </>
          ) : (
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: 'var(--ink-dim)', fontSize: '0.85rem' }}>
              Loading real WILDS patch&hellip;
            </div>
          )}
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', marginTop: '0.9rem' }}>
          {MODES.map((m) => {
            const act = compareMode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setCompareMode(m.id);
                }}
                style={{
                  padding: '0.4rem 0.85rem',
                  borderRadius: '999px',
                  border: `1px solid ${act ? 'var(--accent-primary)' : 'var(--line-hairline)'}`,
                  background: act ? 'var(--accent-primary)' : 'transparent',
                  color: act ? 'var(--ink-on-accent)' : 'var(--ink-muted)',
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                {m.label}
              </button>
            );
          })}
        </div>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.68rem', color: 'var(--accent-gold)', marginTop: '0.6rem' }}>
          {patch ? `REAL PATCH #${patch.image_id} (${patch.label_name.toUpperCase()}) · ` : ''}
          {modeMeta.note}
        </div>
      </div>

      {/* Right: Smoked Crystal Condenser Console (Drives the live 3D WebGL Monolith!) */}
      <div
        className="crosshair-frame"
        style={{
          minWidth: 0,
          padding: '2.1rem',
          background: 'var(--bg-graphite)',
          boxShadow: 'var(--shadow-subtle)',
          borderTop: '2px solid var(--accent-gold)',
          borderBottom: '1px solid var(--line-hairline)',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: '1.35rem' }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.66rem', letterSpacing: '0.16em', color: 'var(--ink-muted)' }}>
            LIVE 3D SHADER &middot; OD = &minus;log(I/240)
          </span>
          <span style={{ fontFamily: 'var(--font-heading)', fontSize: '2.1rem', color: 'var(--accent-primary)' }}>
            &Delta;E {liveDeltaE}
          </span>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '1.6rem' }}>
          {[0, 1, 2, 3, 4].map((c) => {
            const act = activePreset === c;
            return (
              <button
                key={c}
                type="button"
                onClick={() => {
                  onSelectPreset(c);
                  onChangeMix(presets[c].mix);
                }}
                style={{
                  padding: '0.36rem 0.78rem',
                  borderRadius: '999px',
                  border: `1px solid ${act ? 'var(--accent-gold)' : 'var(--line-hairline)'}`,
                  background: act ? 'var(--accent-gold)' : 'transparent',
                  color: act ? '#1c1714' : 'var(--ink-muted)',
                  fontSize: '0.68rem',
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                {presets[c].label}
              </button>
            );
          })}
        </div>

        <div style={{ display: 'grid', gap: '1.35rem' }}>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: '0.7rem', letterSpacing: '0.1em', color: 'var(--accent-rose)', marginBottom: '0.42rem' }}>
              <span>HAEMATOXYLIN</span><span>{Math.round(stainMix.hematoxylin * 100)}%</span>
            </div>
            <input type="range" min={0} max={1} step={0.01} value={stainMix.hematoxylin} onChange={(e) => onChangeMix({ ...stainMix, hematoxylin: Number(e.target.value) })} style={{ width: '100%', accentColor: '#c93855', cursor: 'pointer' }} />
          </div>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: '0.7rem', letterSpacing: '0.1em', color: 'var(--accent-primary)', marginBottom: '0.42rem' }}>
              <span>EOSIN</span><span>{Math.round(stainMix.eosin * 100)}%</span>
            </div>
            <input type="range" min={0} max={1} step={0.01} value={stainMix.eosin} onChange={(e) => onChangeMix({ ...stainMix, eosin: Number(e.target.value) })} style={{ width: '100%', accentColor: '#e27b4f', cursor: 'pointer' }} />
          </div>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: '0.7rem', letterSpacing: '0.1em', color: 'var(--accent-sage)', marginBottom: '0.42rem' }}>
              <span>LAMP TEMPERATURE</span><span>{stainMix.scannerTemp > 0 ? '+' : ''}{stainMix.scannerTemp.toFixed(2)}</span>
            </div>
            <input type="range" min={-1} max={1} step={0.02} value={stainMix.scannerTemp} onChange={(e) => onChangeMix({ ...stainMix, scannerTemp: Number(e.target.value) })} style={{ width: '100%', accentColor: '#97a668', cursor: 'pointer' }} />
          </div>
        </div>

        <div style={{ marginTop: '1.6rem', paddingTop: '0.95rem', borderTop: '1px solid var(--line-hairline)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.8rem' }}>
          <span style={{ color: 'var(--ink-muted)' }}>Adjust dials to morph the 3D monolith live</span>
          <Link to="/preprocessing" style={{ color: 'var(--accent-gold)', fontWeight: 700, whiteSpace: 'nowrap' }}>
            Full Stain Lab &rarr;
          </Link>
        </div>
      </div>
    </div>
  );
}
