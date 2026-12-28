import { useEffect, useRef, useState } from 'react';
import { useLocation } from 'react-router-dom';

/**
 * Hairline Champagne→Tissue-Pink optical scroll-progress beam along the header edge.
 */
export function OpticalProgressBeam() {
  const barRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let raf = 0;
    const update = () => {
      raf = 0;
      const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      const pct = Math.min(1, Math.max(0, window.scrollY / max));
      if (barRef.current) {
        barRef.current.style.transform = `scaleX(${pct})`;
      }
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    update();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, []);

  return (
    <div className="ps-scroll-beam" aria-hidden="true">
      <div ref={barRef} className="ps-scroll-beam-fill" />
    </div>
  );
}

/**
 * Subtle GPU-composited microscope aperture pulse on route change (never delays interaction).
 */
export function OpticalShutter() {
  const { pathname } = useLocation();
  const prev = useRef(pathname);
  const [pulse, setPulse] = useState(0);

  useEffect(() => {
    if (prev.current !== pathname) {
      prev.current = pathname;
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      setPulse((n) => n + 1);
    }
  }, [pathname]);

  if (!pulse) return null;
  return <div key={pulse} className="ps-optical-shutter" aria-hidden="true" />;
}
