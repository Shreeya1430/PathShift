import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, MotionStyle, useMotionValue, useSpring } from 'framer-motion';

/**
 * Silky spring-physics optical reticle cursor (Louis Ansa × Active Theory inspired).
 * Morphs cleanly over interactive elements and hides automatically on touch devices
 * or when `prefers-reduced-motion` is enabled.
 */
export function OpticalCursor() {
  const [enabled, setEnabled] = useState(false);
  const [label, setLabel] = useState<string>('');
  const [hovering, setHovering] = useState(false);
  const [ripples, setRipples] = useState<Array<{ id: number; x: number; y: number }>>([]);
  const x = useMotionValue(-100);
  const y = useMotionValue(-100);
  const sx = useSpring(x, { stiffness: 360, damping: 28, mass: 0.45 });
  const sy = useSpring(y, { stiffness: 360, damping: 28, mass: 0.45 });

  useEffect(() => {
    const coarse = window.matchMedia('(pointer: coarse)').matches;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (coarse || reduced) return;
    setEnabled(true);

    const onMove = (e: MouseEvent) => {
      x.set(e.clientX);
      y.set(e.clientY);
      const target = e.target as HTMLElement | null;
      const tagged = target?.closest('[data-cursor]') as HTMLElement | null;
      const clickable = target?.closest('a, button, input[type="range"], canvas');
      if (tagged) {
        setLabel(tagged.getAttribute('data-cursor') || '');
        setHovering(true);
      } else if (clickable) {
        setLabel('');
        setHovering(true);
      } else {
        setLabel('');
        setHovering(false);
      }
    };

    const onClick = (e: MouseEvent) => {
      const id = Date.now() + Math.random();
      setRipples((prev) => [...prev.slice(-3), { id, x: e.clientX, y: e.clientY }]);
      setTimeout(() => setRipples((prev) => prev.filter((r) => r.id !== id)), 560);
    };

    window.addEventListener('mousemove', onMove, { passive: true });
    window.addEventListener('mousedown', onClick, { passive: true });
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mousedown', onClick);
    };
  }, [x, y]);

  if (!enabled) return null;

  return (
    <>
      {/* Resn-style playful expanding brass aperture ripple on every click */}
      <AnimatePresence>
        {ripples.map((rp) => (
          <motion.span
            key={rp.id}
            aria-hidden="true"
            initial={{ opacity: 0.72, scale: 0.3 }}
            animate={{ opacity: 0, scale: 2.35 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.52, ease: [0.22, 1, 0.36, 1] }}
            style={{
              position: 'fixed',
              left: rp.x - 18,
              top: rp.y - 18,
              width: 36,
              height: 36,
              borderRadius: '50%',
              border: '1.5px solid #dfbe78',
              pointerEvents: 'none',
              zIndex: 988,
            }}
          />
        ))}
      </AnimatePresence>

      <motion.div
      aria-hidden="true"
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        x: sx,
        y: sy,
        translateX: '-50%',
        translateY: '-50%',
        pointerEvents: 'none',
        zIndex: 990,
      }}
    >
      <motion.div
        animate={{
          width: label ? 68 : hovering ? 40 : 18,
          height: label ? 68 : hovering ? 40 : 18,
          backgroundColor: label ? 'rgba(228, 121, 79, 0.92)' : hovering ? 'rgba(228, 121, 79, 0.14)' : 'rgba(247, 241, 232, 0.0)',
          borderColor: label ? '#e4794f' : hovering ? '#e4794f' : 'rgba(247, 241, 232, 0.72)',
        }}
        transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
        style={{
          borderRadius: '50%',
          border: '1px solid rgba(247, 241, 232, 0.72)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          backdropFilter: hovering ? 'blur(2px)' : 'none',
        }}
      >
        {label ? (
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '0.52rem',
              fontWeight: 700,
              letterSpacing: '0.1em',
              color: '#1c1714',
              textTransform: 'uppercase',
            }}
          >
            {label}
          </span>
        ) : (
          <span
            style={{
              width: hovering ? 4 : 3,
              height: hovering ? 4 : 3,
              borderRadius: '50%',
              background: '#e4794f',
            }}
          />
        )}
      </motion.div>
    </motion.div>
    </>
  );
}

/**
 * Tactile magnetic wrapper that gently pulls interactive CTAs toward the pointer
 * (Hello Monday × Louis Ansa micro-interaction).
 */
export function MagneticWrap({
  children,
  strength = 0.24,
  style,
}: {
  children: React.ReactNode;
  strength?: number;
  style?: MotionStyle;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const mx = useMotionValue(0);
  const my = useMotionValue(0);
  const sx = useSpring(mx, { stiffness: 260, damping: 18 });
  const sy = useSpring(my, { stiffness: 260, damping: 18 });

  const onMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = ref.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    mx.set((e.clientX - (rect.left + rect.width / 2)) * strength);
    my.set((e.clientY - (rect.top + rect.height / 2)) * strength);
  };
  const onLeave = () => {
    mx.set(0);
    my.set(0);
  };

  return (
    <motion.div
      ref={ref}
      onMouseMove={onMove}
      onMouseLeave={onLeave}
      style={{ display: 'inline-block', x: sx, y: sy, ...style }}
    >
      {children}
    </motion.div>
  );
}
