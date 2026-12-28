import { useEffect, useRef, useState } from 'react';
import { motion, MotionStyle, useInView, useMotionValue, useSpring, useTransform } from 'framer-motion';

/** Smoothly counts from 0 to target value when scrolled into view */
export function AnimatedCounter({
  value,
  decimals = 0,
  suffix = '',
  duration = 1200,
}: {
  value: number | null | undefined;
  decimals?: number;
  suffix?: string;
  duration?: number;
}) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.3 });
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    if (!inView || value === null || value === undefined || Number.isNaN(value)) return;
    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      // Cubic ease-out
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplay(value * eased);
      if (t < 1) raf = requestAnimationFrame(tick);
      else setDisplay(value);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [inView, value, duration]);

  if (value === null || value === undefined || Number.isNaN(value)) {
    return <span ref={ref}>&mdash;</span>;
  }

  const formatted = decimals > 0 ? display.toFixed(decimals) : Math.round(display).toLocaleString();
  return (
    <span ref={ref}>
      {formatted}
      {suffix}
    </span>
  );
}

/** Tactile 3D perspective tilt container that reacts physically to pointer movement */
export function TiltCard({
  children,
  className = '',
  style = {},
  maxTilt = 7,
}: {
  children: React.ReactNode;
  className?: string;
  style?: MotionStyle;
  maxTilt?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const mx = useMotionValue(0);
  const my = useMotionValue(0);
  const rotateY = useSpring(useTransform(mx, [-0.5, 0.5], [-maxTilt, maxTilt]), { stiffness: 260, damping: 22 });
  const rotateX = useSpring(useTransform(my, [-0.5, 0.5], [maxTilt, -maxTilt]), { stiffness: 260, damping: 22 });
  const glareX = useTransform(mx, [-0.5, 0.5], ['0%', '100%']);
  const glareY = useTransform(my, [-0.5, 0.5], ['0%', '100%']);

  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = ref.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    mx.set((e.clientX - rect.left) / rect.width - 0.5);
    my.set((e.clientY - rect.top) / rect.height - 0.5);
  };

  const handleLeave = () => {
    mx.set(0);
    my.set(0);
  };

  return (
    <motion.div
      ref={ref}
      className={className}
      onMouseMove={handleMove}
      onMouseLeave={handleLeave}
      style={{
        perspective: 900,
        transformStyle: 'preserve-3d',
        rotateX,
        rotateY,
        position: 'relative',
        overflow: 'hidden',
        ...style,
      }}
    >
      {children}
      <motion.div
        aria-hidden="true"
        style={{
          pointerEvents: 'none',
          position: 'absolute',
          inset: 0,
          background: 'radial-gradient(circle at 50% 50%, rgba(255,243,226,0.22), transparent 55%)',
          left: glareX,
          top: glareY,
          transform: 'translate(-50%, -50%)',
          width: '180%',
          height: '180%',
          opacity: 0.35,
        }}
      />
    </motion.div>
  );
}

/** Animated horizontal bar that sweeps outward on scroll */
export function AnimatedStatBar({
  label,
  valuePct,
  color,
  sublabel,
}: {
  label: string;
  valuePct: number;
  color: string;
  sublabel?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.3 });

  return (
    <div ref={ref} style={{ marginBottom: '1rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: '0.32rem' }}>
        <span style={{ fontWeight: 700, fontSize: '0.86rem', color: 'var(--ink-primary)' }}>{label}</span>
        <span className="mono" style={{ fontWeight: 700, fontSize: '0.86rem', color }}>
          <AnimatedCounter value={valuePct} decimals={1} suffix="%" duration={1000} />
        </span>
      </div>
      <div style={{ height: '4px', background: 'var(--line-hairline)', overflow: 'hidden', position: 'relative' }}>
        <motion.div
          initial={{ scaleX: 0 }}
          animate={{ scaleX: inView ? Math.min(1, valuePct / 100) : 0 }}
          transition={{ duration: 0.9, ease: [0.22, 1, 0.36, 1] }}
          style={{
            height: '100%',
            width: '100%',
            transformOrigin: '0% 50%',
            background: color,
            boxShadow: `0 0 10px ${color}`,
          }}
        />
      </div>
      {sublabel && <div style={{ fontSize: '0.72rem', color: 'var(--ink-dim)', marginTop: '0.2rem' }}>{sublabel}</div>}
    </div>
  );
}
