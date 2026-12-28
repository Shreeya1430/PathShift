import { useEffect, useRef } from 'react';
import type { StainMix } from './MicroscopeStageCanvas';

interface DarkfieldCanvasProps {
  stage: number;
  stainMix: StainMix;
  onCoords?: (x: number, y: number) => void;
}

interface GlowCell {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  phase: number;
  speed: number;
  role: 'crimson' | 'copper' | 'brass' | 'olive';
  ring: boolean;
}

/**
 * Full-bleed DARKFIELD FLUORESCENCE × ViT LATENT SPACE CANVAS.
 * Renders luminous additive-blended stained tissue halos drifting across deep velvet
 * obsidian glass, while your cursor acts as an illuminated condenser spotlight
 * revealing a crisp Vision Transformer patch-token grid.
 * ZERO blue, purple, or cyan — pure eosin crimson, molten copper, brass & olive.
 */
export function DarkfieldCanvas({ stage, stainMix, onCoords }: DarkfieldCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stageRef = useRef(stage);
  const mixRef = useRef(stainMix);
  const onCoordsRef = useRef(onCoords);

  useEffect(() => { stageRef.current = stage; }, [stage]);
  useEffect(() => { mixRef.current = stainMix; }, [stainMix]);
  useEffect(() => { onCoordsRef.current = onCoords; }, [onCoords]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let w = 0;
    let h = 0;
    let raf = 0;
    let smoothZoom = 1;
    let sx = 0.65;
    let sy = 0.45;
    const mouse = { x: 0.65, y: 0.45, active: false };

    const roles: GlowCell['role'][] = ['crimson', 'copper', 'brass', 'olive'];
    const cells: GlowCell[] = Array.from({ length: 42 }, (_, i) => ({
      x: Math.random(),
      y: Math.random(),
      vx: (Math.random() - 0.5) * 0.00028,
      vy: (Math.random() - 0.5) * 0.00022,
      r: i % 4 === 0 ? 110 + Math.random() * 140 : i % 3 === 0 ? 48 + Math.random() * 68 : 14 + Math.random() * 28,
      phase: Math.random() * Math.PI * 2,
      speed: 0.006 + Math.random() * 0.01,
      role: roles[i % roles.length],
      ring: i % 5 === 0,
    }));

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      w = window.innerWidth;
      h = window.innerHeight;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener('resize', resize);

    const onMove = (e: MouseEvent) => {
      mouse.x = e.clientX / Math.max(w, 1);
      mouse.y = e.clientY / Math.max(h, 1);
      mouse.active = true;
      onCoordsRef.current?.(Math.round(mouse.x * 24500), Math.round(mouse.y * 18900));
    };
    window.addEventListener('mousemove', onMove, { passive: true });

    let t = 0;
    const ZOOMS = [1.0, 1.18, 1.32, 1.48, 1.65, 1.05];

    const frame = () => {
      t += 0.014;
      const dark = document.documentElement.getAttribute('data-theme') !== 'light';
      const mix = mixRef.current;
      smoothZoom += ((ZOOMS[stageRef.current] ?? 1) - smoothZoom) * 0.045;
      sx += (mouse.x - sx) * 0.08;
      sy += (mouse.y - sy) * 0.08;

      // Clear background
      ctx.globalCompositeOperation = 'source-over';
      ctx.fillStyle = dark ? '#0c0908' : '#f3ede2';
      ctx.fillRect(0, 0, w, h);

      // Luminous pigment colors driven by live stain mixer dials!
      const hPow = 0.28 + mix.hematoxylin * 0.72;
      const ePow = 0.25 + mix.eosin * 0.75;
      const warm = mix.scannerTemp * 26;

      const colorMap: Record<GlowCell['role'], string> = {
        crimson: `${Math.min(255, Math.max(0, Math.round(190 + warm)))}, ${Math.min(255, Math.max(0, Math.round(48 + mix.eosin * 30)))}, ${Math.min(255, Math.max(0, Math.round(80 - warm * 0.4)))}`,
        copper: `${Math.min(255, Math.max(0, Math.round(224 + warm * 0.8)))}, ${Math.min(255, Math.max(0, Math.round(118 + mix.eosin * 24)))}, ${Math.min(255, Math.max(0, Math.round(74 - warm * 0.5)))}`,
        brass: `${Math.min(255, Math.max(0, Math.round(212 + warm * 0.5)))}, 172, 98`,
        olive: `154, 168, ${Math.min(255, Math.max(0, Math.round(102 - warm * 0.4)))}`,
      };

      // Additive darkfield luminescence!
      ctx.save();
      ctx.translate(w / 2, h / 2);
      ctx.scale(smoothZoom, smoothZoom);
      ctx.translate(-w / 2, -h / 2);
      ctx.globalCompositeOperation = dark ? 'lighter' : 'multiply';

      for (const c of cells) {
        c.phase += c.speed;
        c.x += c.vx + Math.sin(t * 0.4 + c.phase) * 0.00018;
        c.y += c.vy + Math.cos(t * 0.35 + c.phase) * 0.00015;
        if (c.x < -0.18) c.x = 1.18;
        if (c.x > 1.18) c.x = -0.18;
        if (c.y < -0.18) c.y = 1.18;
        if (c.y > 1.18) c.y = -0.18;

        const px = c.x * w;
        const py = c.y * h;
        const rr = c.r * (0.92 + Math.sin(c.phase) * 0.1);
        const rgb = colorMap[c.role];
        const intensity =
          c.role === 'crimson' ? hPow * (dark ? 0.24 : 0.14)
          : c.role === 'copper' ? ePow * (dark ? 0.22 : 0.13)
          : dark ? 0.14 : 0.09;

        const grad = ctx.createRadialGradient(px, py, rr * 0.04, px, py, rr);
        grad.addColorStop(0, `rgba(${rgb}, ${intensity})`);
        grad.addColorStop(0.55, `rgba(${rgb}, ${intensity * 0.35})`);
        grad.addColorStop(1, `rgba(${rgb}, 0)`);

        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(px, py, rr, 0, Math.PI * 2);
        ctx.fill();

        if (c.ring) {
          ctx.strokeStyle = `rgba(${rgb}, ${dark ? 0.22 : 0.18})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(px, py, rr * 0.42, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.restore();

      // Precision optical ViT token grid illuminated softly around cursor spotlight!
      ctx.globalCompositeOperation = 'source-over';
      const lx = sx * w;
      const ly = sy * h;
      const spotR = 230;
      const cellS = 44;

      ctx.save();
      ctx.beginPath();
      ctx.arc(lx, ly, spotR, 0, Math.PI * 2);
      ctx.clip();

      const startX = Math.floor((lx - spotR) / cellS) * cellS;
      const startY = Math.floor((ly - spotR) / cellS) * cellS;
      for (let gx = startX; gx < lx + spotR; gx += cellS) {
        for (let gy = startY; gy < ly + spotR; gy += cellS) {
          const d = Math.hypot(gx + cellS / 2 - lx, gy + cellS / 2 - ly);
          const falloff = Math.max(0, 1 - d / spotR);
          if (falloff <= 0.02) continue;
          ctx.strokeStyle = dark
            ? `rgba(212, 175, 106, ${falloff * 0.26})`
            : `rgba(92, 22, 40, ${falloff * 0.18})`;
          ctx.lineWidth = 0.7;
          ctx.strokeRect(gx + 1, gy + 1, cellS - 2, cellS - 2);
          // Occasional tiny attention pulse inside spotlight
          const hash = Math.abs(Math.sin((gx * 12.9898 + gy * 78.233) * 0.01));
          if (hash > 0.84) {
            ctx.fillStyle = dark
              ? `rgba(224, 122, 82, ${falloff * 0.22})`
              : `rgba(158, 50, 38, ${falloff * 0.14})`;
            ctx.fillRect(gx + 2, gy + 2, cellS - 4, cellS - 4);
          }
        }
      }
      ctx.restore();

      // Thin rotating optical condenser ring orbiting right side
      const rx = w * 0.72;
      const ry = h * 0.5;
      ctx.save();
      ctx.strokeStyle = dark ? 'rgba(212, 175, 106, 0.14)' : 'rgba(92, 22, 40, 0.12)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(rx, ry, Math.min(w, h) * 0.34, t * 0.08, t * 0.08 + Math.PI * 1.4);
      ctx.stroke();
      ctx.strokeStyle = dark ? 'rgba(200, 62, 88, 0.16)' : 'rgba(158, 50, 38, 0.14)';
      ctx.setLineDash([3, 9]);
      ctx.beginPath();
      ctx.arc(rx, ry, Math.min(w, h) * 0.42, -t * 0.06, -t * 0.06 + Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      // Subtle cinematic vignette on dark mode
      if (dark) {
        const vig = ctx.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.28, w / 2, h / 2, Math.max(w, h) * 0.78);
        vig.addColorStop(0, 'rgba(0,0,0,0)');
        vig.addColorStop(1, 'rgba(0,0,0,0.62)');
        ctx.fillStyle = vig;
        ctx.fillRect(0, 0, w, h);
      }

      raf = requestAnimationFrame(frame);
    };
    frame();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
      window.removeEventListener('mousemove', onMove);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      style={{ position: 'fixed', inset: 0, width: '100vw', height: '100vh', display: 'block', pointerEvents: 'none', zIndex: 0 }}
    />
  );
}
