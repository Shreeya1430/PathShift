import { useState } from 'react';
import { motion } from 'framer-motion';
import { StainStatsResponse } from '../lib/api';

interface StainShiftMatrixProps {
  stainStats: StainStatsResponse | null;
}

/**
 * Interactive 5×5 CIE76 ΔE Stain Distance Matrix (Hello Monday × Verholy tactile precision).
 * Hover or click any pair of hospitals to inspect exact colour shift and real RGB swatches.
 */
export function StainShiftMatrix({ stainStats }: StainShiftMatrixProps) {
  const [selected, setSelected] = useState<[number, number]>([0, 2]);
  if (!stainStats) {
    return <div style={{ fontSize: '0.86rem', color: '#c9beb0' }}>Loading real CIE76 ΔE matrix&hellip;</div>;
  }

  const ids = [0, 1, 2, 3, 4];
  const [srcId, dstId] = selected;
  const src = stainStats.centres.find((c) => c.center === srcId);
  const dst = stainStats.centres.find((c) => c.center === dstId);
  const pairDe = stainStats.delta_e_matrix?.[String(srcId)]?.[String(dstId)] ?? 0;

  let maxDe = 1;
  for (const a of ids) {
    for (const b of ids) {
      const v = stainStats.delta_e_matrix?.[String(a)]?.[String(b)] ?? 0;
      if (v > maxDe) maxDe = v;
    }
  }

  return (
    <div className="df-split" style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.15fr) minmax(0, 0.85fr)', gap: '1.8rem', alignItems: 'center' }}>
      <div style={{ minWidth: 0, overflowX: 'auto' }}>
        <div style={{ display: 'grid', gridTemplateColumns: '52px repeat(5, minmax(46px, 1fr))', gap: '5px', minWidth: '300px' }}>
          <div />
          {ids.map((b) => (
            <div key={b} style={{ textAlign: 'center', fontFamily: 'var(--font-mono)', fontSize: '0.68rem', fontWeight: 700, color: dstId === b ? '#e4794f' : '#c9beb0', paddingBottom: '4px' }}>
              C{b}
            </div>
          ))}

          {ids.map((a) => (
            <div key={`row-${a}`} style={{ display: 'contents' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', paddingRight: '8px', fontFamily: 'var(--font-mono)', fontSize: '0.68rem', fontWeight: 700, color: srcId === a ? '#e4794f' : '#c9beb0' }}>
                C{a}
              </div>
              {ids.map((b) => {
                const v = stainStats.delta_e_matrix?.[String(a)]?.[String(b)] ?? 0;
                const norm = v / maxDe;
                const isSel = srcId === a && dstId === b;
                const isCross = srcId === a || dstId === b;
                const bg =
                  a === b
                    ? 'rgba(247,241,232,0.06)'
                    : norm > 0.65
                    ? `rgba(209,73,100,${0.32 + norm * 0.56})`
                    : norm > 0.35
                    ? `rgba(228,121,79,${0.26 + norm * 0.48})`
                    : `rgba(164,184,118,${0.18 + norm * 0.36})`;
                return (
                  <motion.button
                    key={`${a}-${b}`}
                    type="button"
                    whileHover={{ scale: 1.07 }}
                    transition={{ type: 'spring', stiffness: 420, damping: 20 }}
                    onMouseEnter={() => setSelected([a, b])}
                    onClick={() => setSelected([a, b])}
                    style={{
                      aspectRatio: '1.15 / 1',
                      border: isSel ? '2px solid #f7f1e8' : isCross ? '1px solid rgba(223,190,120,0.45)' : '1px solid rgba(247,241,232,0.12)',
                      background: bg,
                      color: '#f7f1e8',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.72rem',
                      fontWeight: isSel ? 700 : 500,
                      cursor: 'pointer',
                    }}
                  >
                    {v.toFixed(1)}
                  </motion.button>
                );
              })}
            </div>
          ))}
        </div>
      </div>

      {/* Selected Pair Real Tissue Swatch Comparator */}
      <div style={{ minWidth: 0, padding: '1.45rem', background: 'rgba(22,18,16,0.68)', border: '1px solid rgba(247,241,232,0.18)' }}>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.62rem', letterSpacing: '0.14em', color: '#dfbe78', marginBottom: '0.5rem' }}>
          PAIRWISE CIE76 SHIFT
        </div>
        <div style={{ fontFamily: 'var(--font-heading)', fontSize: '3.4rem', color: '#e4794f', lineHeight: 0.95, marginBottom: '0.4rem' }}>
          &Delta;E {pairDe.toFixed(2)}
        </div>
        <div style={{ fontSize: '0.84rem', color: '#e5dccf', marginBottom: '1.2rem' }}>
          {src?.name} &rarr; {dst?.name}
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
          {([src, dst] as const).map((item, idx) => (
            <div key={idx} style={{ border: '1px solid rgba(247,241,232,0.14)', padding: '0.65rem' }}>
              <div style={{ height: '30px', background: item?.hex_swatch || '#6e665e', marginBottom: '0.45rem', border: '1px solid rgba(247,241,232,0.22)' }} />
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.64rem', color: '#f7f1e8' }}>C{item?.center} &middot; {item?.hex_swatch}</div>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.58rem', color: '#c9beb0', marginTop: '2px' }}>
                RGB {item?.rgb_mean.map((v) => v.toFixed(0)).join('/')}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
