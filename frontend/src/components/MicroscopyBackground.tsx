import { useEffect, useRef } from 'react';

interface Cell {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  baseR: number;
  phase: number;
  speed: number;
  color: string;
  ring: boolean;
  depth: number;
}

/**
 * Full-bleed living optical-microscopy background canvas.
 * Renders serene, organic, translucent H&E-inspired cellular forms, fine neural
 * embedding filaments, and drifting spore particles in our Colorlib warm cream,
 * deep burgundy, terracotta, olive, and antique gold palette (zero blue).
 */
export function MicroscopyBackground() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let width = 0;
    let height = 0;
    let raf = 0;
    const mouse = { x: -999, y: -999, active: false };

    const COLORS_LIGHT = ['#6b1c2a', '#c65d3a', '#606c38', '#a47e32', '#4c1a22'];
    const COLORS_DARK = ['#cf697d', '#df7a56', '#9cb06d', '#d5b162', '#b35c6b'];

    const createCells = (w: number, h: number): Cell[] => {
      const count = Math.min(46, Math.max(24, Math.floor((w * h) / 28000)));
      return Array.from({ length: count }, (_, i) => {
        const depth = 0.4 + Math.random() * 0.9;
        const baseR = (10 + Math.random() * 44) * depth;
        return {
          x: Math.random() * w,
          y: Math.random() * h,
          vx: (Math.random() - 0.5) * 0.42 * depth,
          vy: (Math.random() - 0.5) * 0.34 * depth,
          r: baseR,
          baseR,
          phase: Math.random() * Math.PI * 2,
          speed: 0.008 + Math.random() * 0.012,
          color: COLORS_LIGHT[i % COLORS_LIGHT.length],
          ring: i % 3 === 0,
          depth,
        };
      });
    };

    let cells: Cell[] = [];

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      cells = createCells(width, height);
    };
    resize();
    window.addEventListener('resize', resize);

    const onMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      mouse.x = e.clientX - rect.left;
      mouse.y = e.clientY - rect.top;
      mouse.active = mouse.y >= 0 && mouse.y <= rect.height;
    };
    const onLeave = () => {
      mouse.active = false;
    };
    window.addEventListener('mousemove', onMove, { passive: true });
    window.addEventListener('mouseleave', onLeave);

    let t = 0;
    const render = () => {
      t += 0.01;
      const dark = document.documentElement.getAttribute('data-theme') === 'dark';
      const palette = dark ? COLORS_DARK : COLORS_LIGHT;
      ctx.clearRect(0, 0, width, height);

      // Faint moving optical microscope calibration rings drifting slowly in background
      ctx.save();
      const cx = width * 0.72 + Math.sin(t * 0.45) * 24;
      const cy = height * 0.48 + Math.cos(t * 0.32) * 18;
      ctx.strokeStyle = dark ? 'rgba(255,243,226,0.06)' : 'rgba(76,26,34,0.08)';
      ctx.lineWidth = 1;
      for (const rad of [130, 220, 310, 410]) {
        ctx.beginPath();
        ctx.arc(cx, cy, rad + Math.sin(t + rad * 0.01) * 6, 0, Math.PI * 2);
        ctx.stroke();
      }
      // Subtle hairline reticle through calibration rings
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      ctx.moveTo(cx - 440, cy);
      ctx.lineTo(cx + 440, cy);
      ctx.moveTo(cx, cy - 360);
      ctx.lineTo(cx, cy + 360);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      // Update positions & organic breathing
      for (let i = 0; i < cells.length; i++) {
        const c = cells[i];
        c.color = palette[i % palette.length];
        c.phase += c.speed;
        c.r = c.baseR * (0.9 + Math.sin(c.phase) * 0.14);

        c.x += c.vx + Math.sin(t * 0.7 + c.phase) * 0.18;
        c.y += c.vy + Math.cos(t * 0.55 + c.phase) * 0.16;

        // Gentle cursor interaction: cells part gracefully like fluid under a lens
        if (mouse.active) {
          const dx = c.x - mouse.x;
          const dy = c.y - mouse.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 170 && dist > 1) {
            const push = (1 - dist / 170) * 1.45 * c.depth;
            c.x += (dx / dist) * push;
            c.y += (dy / dist) * push;
          }
        }

        // Seamless wrap-around
        if (c.x < -c.r * 2) c.x = width + c.r;
        if (c.x > width + c.r * 2) c.x = -c.r;
        if (c.y < -c.r * 2) c.y = height + c.r;
        if (c.y > height + c.r * 2) c.y = -c.r;
      }

      // Draw ultra-fine connecting embedding filaments between nearby cells
      ctx.lineWidth = 0.85;
      for (let i = 0; i < cells.length; i++) {
        for (let j = i + 1; j < cells.length; j++) {
          const a = cells[i];
          const b = cells[j];
          const d = Math.hypot(a.x - b.x, a.y - b.y);
          const maxD = 155;
          if (d < maxD) {
            const alpha = (1 - d / maxD) * (dark ? 0.22 : 0.18);
            ctx.strokeStyle = dark ? `rgba(223,122,86,${alpha})` : `rgba(76,26,34,${alpha})`;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
        }
      }

      // Draw translucent organic stained-cell membranes + nuclei
      for (const c of cells) {
        ctx.save();
        ctx.translate(c.x, c.y);

        // Soft cytoplasmic stain wash
        ctx.beginPath();
        ctx.arc(0, 0, c.r, 0, Math.PI * 2);
        ctx.fillStyle = c.color;
        ctx.globalAlpha = dark ? 0.14 : 0.105;
        ctx.fill();

        // Crisp delicate membrane outline
        ctx.beginPath();
        ctx.arc(0, 0, c.r, 0, Math.PI * 2);
        ctx.strokeStyle = c.color;
        ctx.globalAlpha = dark ? 0.34 : 0.28;
        ctx.lineWidth = c.ring ? 1.4 : 0.9;
        ctx.stroke();

        // Inner nucleus or double concentric ring
        if (c.ring) {
          ctx.beginPath();
          ctx.arc(Math.sin(c.phase) * c.r * 0.12, Math.cos(c.phase) * c.r * 0.12, c.r * 0.34, 0, Math.PI * 2);
          ctx.fillStyle = c.color;
          ctx.globalAlpha = dark ? 0.28 : 0.22;
          ctx.fill();
        } else {
          ctx.beginPath();
          ctx.arc(0, 0, Math.max(2.2, c.r * 0.14), 0, Math.PI * 2);
          ctx.fillStyle = c.color;
          ctx.globalAlpha = dark ? 0.42 : 0.36;
          ctx.fill();
        }

        ctx.restore();
      }

      raf = requestAnimationFrame(render);
    };

    render();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseleave', onLeave);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      style={{
        position: 'absolute',
        inset: 0,
        width: '100%',
        height: '100%',
        display: 'block',
        pointerEvents: 'none',
      }}
    />
  );
}
