import { useEffect, useRef, useState } from 'react';
import { motion, useScroll, useTransform } from 'framer-motion';
import { api, PatchItem, StainStatsResponse } from '../lib/api';

/**
 * Verholy-inspired serene, warm editorial gallery strip showcasing
 * 5 genuine WILDS tissue patches — one from each hospital centre (C0–C4) —
 * moving gently with calm horizontal scroll parallax.
 */
export function VerholySanctuaryBand({ stainStats }: { stainStats: StainStatsResponse | null }) {
  const ref = useRef<HTMLDivElement>(null);
  const [samples, setSamples] = useState<Array<PatchItem | null>>([null, null, null, null, null]);
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start end', 'end start'] });
  const shiftX = useTransform(scrollYProgress, [0, 1], [-22, 22]);

  useEffect(() => {
    Promise.all([0, 1, 2, 3, 4].map((c) => api.patches({ center: c, label: 1, limit: 1 })))
      .then((res) => setSamples(res.map((r) => r.items[0] || null)))
      .catch(() => {});
  }, []);

  return (
    <div ref={ref} style={{ overflow: 'hidden', paddingBlock: '1rem' }}>
      <div style={{ textAlign: 'center', marginBottom: '2.2rem' }}>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.64rem', letterSpacing: '0.24em', color: '#dfbe78', marginBottom: '0.65rem' }}>
          PAUSE &middot; OBSERVE THE TISSUE
        </div>
        <div style={{ fontFamily: 'var(--font-heading)', fontSize: 'clamp(1.9rem, 3.6vw, 3rem)', fontStyle: 'italic', color: '#f7f1e8', lineHeight: 1.12 }}>
          Five laboratories. One quiet morphology.
        </div>
      </div>

      <motion.div
        style={{
          x: shiftX,
          display: 'grid',
          gridTemplateColumns: 'repeat(5, minmax(150px, 1fr))',
          gap: '1.15rem',
        }}
      >
        {[0, 1, 2, 3, 4].map((c) => {
          const patch = samples[c];
          const stat = stainStats?.centres.find((s) => s.center === c);
          return (
            <motion.div
              key={c}
              whileHover={{ y: -8 }}
              transition={{ type: 'spring', stiffness: 240, damping: 20 }}
              style={{
                background: 'rgba(22,18,16,0.58)',
                border: '1px solid rgba(247,241,232,0.16)',
                padding: '0.65rem',
              }}
            >
              <div style={{ aspectRatio: '1 / 1.08', overflow: 'hidden', background: '#26211e', marginBottom: '0.7rem' }}>
                {patch && (
                  <img
                    src={api.patchImageUrl(patch.image_id, 'raw')}
                    alt={`Real tumour patch from Hospital Centre ${c}`}
                    style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                  />
                )}
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.22rem' }}>
                <span style={{ fontFamily: 'var(--font-heading)', fontSize: '1.15rem', color: '#f7f1e8' }}>Centre {c}</span>
                {stat && <span style={{ width: '14px', height: '14px', borderRadius: '50%', background: stat.hex_swatch, border: '1px solid rgba(247,241,232,0.3)' }} />}
              </div>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.6rem', color: '#c9beb0' }}>
                &Delta;E {stat ? stat.delta_e_from_c0.toFixed(1) : '—'} &middot; {patch ? `#${patch.image_id}` : '…'}
              </div>
            </motion.div>
          );
        })}
      </motion.div>
    </div>
  );
}
