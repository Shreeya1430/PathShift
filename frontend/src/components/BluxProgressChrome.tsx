import { useState } from 'react';
import { AnimatePresence, motion, useScroll, useSpring } from 'framer-motion';
import { ChevronUp } from 'lucide-react';

interface ChapterItem {
  id: string;
  code: string;
  name: string;
  depth: string;
}

/**
 * Bluxstudio-inspired sleek top scroll-progress hairline + floating lateral chapter pill.
 */
export function BluxProgressChrome({
  chapters,
  activeIdx,
  onJump,
}: {
  chapters: ChapterItem[];
  activeIdx: number;
  onJump: (idx: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, { stiffness: 180, damping: 28, restDelta: 0.001 });
  const current = chapters[activeIdx] || chapters[0];

  return (
    <>
      {/* Razor-thin brass scroll progress ribbon pinned to top edge */}
      <motion.div
        aria-hidden="true"
        style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          height: '2.5px',
          background: 'linear-gradient(90deg, #a4b876, #dfbe78, #e4794f, #d14964)',
          transformOrigin: '0% 50%',
          scaleX,
          zIndex: 700,
          pointerEvents: 'none',
        }}
      />

      {/* Floating lateral chapter switcher pill (bottom-left) */}
      <div
        className="blux-chapter-pill"
        style={{
          position: 'fixed',
          left: '22px',
          bottom: '22px',
          zIndex: 420,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'flex-start',
          gap: '0.5rem',
        }}
      >
        <AnimatePresence>
          {open && (
            <motion.div
              initial={{ opacity: 0, y: 12, scale: 0.94 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 10, scale: 0.95 }}
              transition={{ duration: 0.22 }}
              style={{
                padding: '0.5rem',
                background: 'rgba(26, 22, 19, 0.92)',
                backdropFilter: 'blur(18px)',
                border: '1px solid rgba(247,241,232,0.22)',
                display: 'grid',
                gap: '0.18rem',
                minWidth: '188px',
              }}
            >
              {chapters.map((c, idx) => {
                const act = idx === activeIdx;
                return (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => { onJump(idx); setOpen(false); }}
                    style={{
                      border: 'none',
                      background: act ? 'rgba(228,121,79,0.2)' : 'transparent',
                      color: act ? '#e4794f' : '#e5dccf',
                      padding: '0.42rem 0.65rem',
                      textAlign: 'left',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.64rem',
                      cursor: 'pointer',
                    }}
                  >
                    <span>{c.code} &middot; {c.name}</span>
                    <span style={{ color: '#9e9284' }}>{c.depth}</span>
                  </button>
                );
              })}
            </motion.div>
          )}
        </AnimatePresence>

        <button
          type="button"
          data-cursor="JUMP"
          onClick={() => setOpen((o) => !o)}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '0.65rem',
            padding: '0.52rem 0.95rem',
            borderRadius: '999px',
            border: '1px solid rgba(247,241,232,0.28)',
            background: 'rgba(26, 22, 19, 0.84)',
            backdropFilter: 'blur(14px)',
            color: '#f7f1e8',
            fontFamily: 'var(--font-mono)',
            fontSize: '0.64rem',
            letterSpacing: '0.1em',
            cursor: 'pointer',
          }}
        >
          <span style={{ color: '#e4794f', fontWeight: 700 }}>{current.code} / 0{chapters.length - 1}</span>
          <span>{current.name.toUpperCase()}</span>
          <ChevronUp size={13} style={{ transform: open ? 'rotate(180deg)' : 'rotate(0deg)', transition: 'transform 0.2s ease' }} />
        </button>
      </div>
    </>
  );
}
