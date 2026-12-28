import { useEffect, useRef, useState } from 'react';
import { useInView } from 'framer-motion';

const GLYPHS = '0123456789ABCDEF//[]+-*';

interface ScrambleTextProps {
  text: string;
  trigger?: 'mount' | 'inView' | 'hover';
  durationMs?: number;
  className?: string;
  style?: React.CSSProperties;
}

/**
 * Igloo-inspired kinetic glyph-scramble decoder for HUD labels and chapter headers.
 * Lightweight rAF loop with zero external dependencies and clean reduced-motion fallback.
 */
export function ScrambleText({
  text,
  trigger = 'inView',
  durationMs = 680,
  className,
  style,
}: ScrambleTextProps) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.25 });
  const [out, setOut] = useState(text);
  const rafRef = useRef<number>(0);

  const runScramble = () => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setOut(text);
      return;
    }
    cancelAnimationFrame(rafRef.current);
    const start = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / durationMs);
      const lockedCount = Math.floor(p * text.length);
      let next = '';
      for (let i = 0; i < text.length; i++) {
        const ch = text[i];
        if (i < lockedCount || ch === ' ' || ch === '\n') {
          next += ch;
        } else {
          next += GLYPHS[Math.floor((now * 0.04 + i * 7) % GLYPHS.length)];
        }
      }
      setOut(next);
      if (p < 1) rafRef.current = requestAnimationFrame(tick);
      else setOut(text);
    };
    rafRef.current = requestAnimationFrame(tick);
  };

  useEffect(() => {
    if (trigger === 'mount') runScramble();
    return () => cancelAnimationFrame(rafRef.current);
  }, [text]);

  useEffect(() => {
    if (trigger === 'inView' && inView) runScramble();
  }, [inView, trigger]);

  return (
    <span
      ref={ref}
      className={className}
      style={style}
      onMouseEnter={trigger === 'hover' ? runScramble : undefined}
    >
      {out}
    </span>
  );
}
