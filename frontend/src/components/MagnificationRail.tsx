import { useEffect, useState } from 'react';

const CHAPTERS = [
  { id: 'hero', mag: '1×', label: 'Opening' },
  { id: 'stain', mag: '5×', label: 'Stain' },
  { id: 'centres', mag: '10×', label: 'Centres' },
  { id: 'few-shot', mag: '20×', label: 'Few-Shot' },
  { id: 'results', mag: '40×', label: 'Results' },
  { id: 'atlas', mag: 'MIL', label: 'Atlas' },
];

/**
 * Interactive right-edge magnification gauge inspired by neal.fun/deep-sea.
 * Descends smoothly as the visitor scrolls through the PathShift story.
 */
export function MagnificationRail() {
  const [activeIdx, setActiveIdx] = useState(0);
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    const onScroll = () => {
      const docH = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      setProgress(Math.min(1, Math.max(0, window.scrollY / docH)));

      let best = 0;
      for (let i = 0; i < CHAPTERS.length; i++) {
        const el = document.getElementById(CHAPTERS[i].id);
        if (el && el.getBoundingClientRect().top <= window.innerHeight * 0.45) {
          best = i;
        }
      }
      setActiveIdx(best);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const jump = (id: string) => {
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <aside
      aria-label="Scroll magnification guide"
      className="mag-rail"
      style={{
        position: 'fixed',
        right: '18px',
        top: '50%',
        transform: 'translateY(-50%)',
        zIndex: 400,
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'flex-end',
        gap: '0.65rem',
        padding: '0.75rem 0.65rem',
        background: 'var(--bg-graphite)',
        border: '1px solid var(--line-strong)',
        boxShadow: 'var(--shadow-subtle)',
      }}
    >
      <div className="mono" style={{ fontSize: '0.62rem', fontWeight: 700, color: 'var(--accent-primary)', letterSpacing: '0.08em' }}>
        {CHAPTERS[activeIdx].mag}
      </div>

      <div style={{ position: 'relative', display: 'flex', flexDirection: 'column', gap: '0.6rem', paddingRight: '10px' }}>
        {/* Brass ruler line */}
        <div
          style={{
            position: 'absolute',
            right: '2px',
            top: 0,
            bottom: 0,
            width: '2px',
            background: 'var(--line-hairline)',
          }}
        >
          <div
            style={{
              width: '100%',
              height: `${progress * 100}%`,
              background: 'var(--accent-primary)',
              transition: 'height 0.1s linear',
            }}
          />
        </div>

        {CHAPTERS.map((ch, idx) => {
          const act = idx === activeIdx;
          return (
            <button
              key={ch.id}
              type="button"
              onClick={() => jump(ch.id)}
              style={{
                border: 'none',
                background: 'none',
                cursor: 'pointer',
                padding: 0,
                textAlign: 'right',
                display: 'flex',
                alignItems: 'center',
                gap: '0.45rem',
                fontSize: '0.64rem',
                fontWeight: act ? 700 : 500,
                color: act ? 'var(--accent-primary)' : 'var(--ink-dim)',
                transition: 'color 0.2s ease',
              }}
            >
              <span>{ch.label}</span>
              <span
                style={{
                  width: act ? '7px' : '5px',
                  height: act ? '7px' : '5px',
                  borderRadius: '50%',
                  background: act ? 'var(--accent-primary)' : 'var(--line-strong)',
                  position: 'relative',
                  right: '-11px',
                }}
              />
            </button>
          );
        })}
      </div>

      <style>{`
        @media (max-width: 1180px) {
          .mag-rail { display: none !important; }
        }
      `}</style>
    </aside>
  );
}
