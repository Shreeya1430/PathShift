import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AnimatePresence, motion, useMotionValue, useSpring } from 'framer-motion';
import { ArrowUpRight } from 'lucide-react';

export interface ModuleEntry {
  num: string;
  to: string;
  name: string;
  desc: string;
  stat: string;
  color: string;
}

/**
 * Louis Ansa-inspired editorial module directory with a smooth spring-tracking
 * floating preview card following the pointer across each row.
 */
export function LouisAnsaHoverIndex({ modules }: { modules: ModuleEntry[] }) {
  const [hovered, setHovered] = useState<ModuleEntry | null>(null);
  const mx = useMotionValue(0);
  const my = useMotionValue(0);
  const sx = useSpring(mx, { stiffness: 260, damping: 24 });
  const sy = useSpring(my, { stiffness: 260, damping: 24 });

  const onMove = (e: React.MouseEvent<HTMLDivElement>) => {
    mx.set(e.clientX + 24);
    my.set(e.clientY - 56);
  };

  return (
    <div onMouseMove={onMove} onMouseLeave={() => setHovered(null)} style={{ position: 'relative' }}>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(275px, 1fr))', gap: '0 2.6rem' }}>
        {modules.map((t) => (
          <Link
            key={t.to}
            to={t.to}
            data-cursor="OPEN"
            onMouseEnter={() => setHovered(t)}
            className="platform-link-row"
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              paddingBlock: '1.15rem',
              borderTop: '1px solid rgba(247,241,232,0.14)',
            }}
          >
            <div>
              <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.72rem' }}>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.72rem', color: t.color }}>{t.num}</span>
                <span style={{ fontFamily: 'var(--font-heading)', fontSize: '1.42rem', color: '#f7f1e8' }}>{t.name}</span>
              </div>
              <div style={{ fontSize: '0.76rem', color: '#c9beb0', paddingLeft: '1.85rem', marginTop: '0.18rem' }}>{t.desc}</div>
            </div>
            <ArrowUpRight size={17} color={t.color} />
          </Link>
        ))}
      </div>

      {/* Floating Cursor-Tracked Preview Card (Louis Ansa signature) */}
      <AnimatePresence>
        {hovered && (
          <motion.div
            aria-hidden="true"
            initial={{ opacity: 0, scale: 0.88 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.88 }}
            transition={{ duration: 0.18 }}
            style={{
              position: 'fixed',
              top: 0,
              left: 0,
              x: sx,
              y: sy,
              width: '236px',
              padding: '1rem 1.15rem',
              background: 'rgba(22,18,16,0.95)',
              backdropFilter: 'blur(18px)',
              borderTop: `2.5px solid ${hovered.color}`,
              border: '1px solid rgba(247,241,232,0.22)',
              boxShadow: '0 22px 54px rgba(0,0,0,0.45)',
              pointerEvents: 'none',
              zIndex: 820,
            }}
            className="louis-preview-card"
          >
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.58rem', letterSpacing: '0.16em', color: hovered.color, marginBottom: '0.35rem' }}>
              MODULE {hovered.num}
            </div>
            <div style={{ fontFamily: 'var(--font-heading)', fontSize: '1.38rem', color: '#f7f1e8', lineHeight: 1.08, marginBottom: '0.35rem' }}>
              {hovered.name}
            </div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.68rem', color: '#dfbe78' }}>
              {hovered.stat}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <style>{`
        @media (max-width: 960px) {
          .louis-preview-card { display: none !important; }
        }
      `}</style>
    </div>
  );
}
