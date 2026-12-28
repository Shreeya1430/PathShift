import { useRef } from 'react';
import {
  motion,
  useAnimationFrame,
  useMotionValue,
  useScroll,
  useSpring,
  useTransform,
  useVelocity,
} from 'framer-motion';

const ITEMS = [
  { tag: 'SLIDE MIL', text: 'Pilot · see experiment status' },
  { tag: 'OOD TEST C2', text: 'Pilot · see experiment status' },
  { tag: 'SHIFT FINDING', text: 'Pilot · see experiment status' },
  { tag: '5-CENTRE LOCO', text: 'Pilot · see experiment status' },
  { tag: 'FEW-SHOT', text: 'Pilot · see experiment status' },
  { tag: 'DATASET', text: '1,200 Real WILDS-Camelyon17 Patches' },
];

/**
 * Resn-inspired scroll-velocity-reactive kinetic typography ribbon.
 * Scrolling faster accelerates and tilts the ribbon physically; hovering slows it gracefully.
 */
export function ResnVelocityRibbon() {
  const baseX = useMotionValue(0);
  const pausedRef = useRef(false);
  const { scrollY } = useScroll();
  const scrollVel = useVelocity(scrollY);
  const smoothVel = useSpring(scrollVel, { damping: 45, stiffness: 320 });
  const skewX = useTransform(smoothVel, [-1800, 1800], [-6, 6]);
  const velBoost = useTransform(smoothVel, [-2000, 0, 2000], [-2.8, 0, 2.8]);

  useAnimationFrame((_, delta) => {
    const dt = Math.min(delta, 50) / 1000;
    const speed = (pausedRef.current ? 1.2 : 4.4) + Math.abs(velBoost.get()) * 3.2;
    const dir = velBoost.get() < -0.4 ? 1 : -1;
    let next = baseX.get() + dir * speed * dt;
    if (next <= -50) next += 50;
    if (next > 0) next -= 50;
    baseX.set(next);
  });

  const xPct = useTransform(baseX, (v) => `${v}%`);
  const doubled = [...ITEMS, ...ITEMS];

  return (
    <div
      onMouseEnter={() => { pausedRef.current = true; }}
      onMouseLeave={() => { pausedRef.current = false; }}
      style={{
        width: '100%',
        overflow: 'hidden',
        borderTop: '1px solid rgba(247,241,232,0.22)',
        borderBottom: '1px solid rgba(247,241,232,0.22)',
        background: 'rgba(26, 22, 19, 0.72)',
        backdropFilter: 'blur(12px)',
        paddingBlock: '1.05rem',
        userSelect: 'none',
      }}
    >
      <motion.div
        style={{
          x: xPct,
          skewX,
          display: 'flex',
          alignItems: 'center',
          gap: '2.6rem',
          width: 'max-content',
        }}
      >
        {doubled.map((it, idx) => (
          <div key={idx} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.9rem', whiteSpace: 'nowrap' }}>
            <span
              style={{
                padding: '0.18rem 0.56rem',
                borderRadius: '999px',
                border: '1px solid rgba(228,121,79,0.65)',
                color: '#e4794f',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.6rem',
                fontWeight: 700,
                letterSpacing: '0.12em',
              }}
            >
              {it.tag}
            </span>
            <span style={{ fontFamily: 'var(--font-heading)', fontSize: '1.42rem', color: '#f7f1e8', letterSpacing: '-0.01em' }}>
              {it.text}
            </span>
            <span style={{ color: '#dfbe78', fontSize: '0.9rem' }}>&diams;</span>
          </div>
        ))}
      </motion.div>
    </div>
  );
}
