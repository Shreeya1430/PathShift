import { useEffect, useRef } from 'react';

export interface StainMix {
  hematoxylin: number;
  eosin: number;
  scannerTemp: number;
}

interface MicroscopeStageCanvasProps {
  stage: number;
  stainMix: StainMix;
  showLoupe?: boolean;
  darkSurface?: boolean;
  onCoords?: (x: number, y: number) => void;
}

interface TissueCell {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  lobes: number;
  phase: number;
  speed: number;
  kind: 'stroma' | 'tumor_nest' | 'lymphocyte' | 'matrix';
  attn: number;
}

/**
 * SIGNATURE DUAL-WORLD CANVAS: HISTOPATHOLOGY  ×  VISION TRANSFORMER (ML)
 *
 * Outside the cursor lens: organic H&E stained lymph-node tissue (haematoxylin oxblood
 * nuclei, eosin terracotta stroma, botanical olive matrix, drifting optical micrometer ticks).
 *
 * Inside the brass-rimmed optical ML scanner lens: the EXACT same tissue transforms live into
 * Vision Transformer patch tokens, subtle attention heat cells, embedding filament vectors,
 * and floating token telemetry — visually unifying Pathology + Machine Learning in one living scene.
 */
export function MicroscopeStageCanvas({
  stage,
  stainMix,
  showLoupe = true,
  darkSurface = false,
  onCoords,
}: MicroscopeStageCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stageRef = useRef(stage);
  const stainRef = useRef(stainMix);
  const darkRef = useRef(darkSurface);
  const loupeRef = useRef(showLoupe);
  const onCoordsRef = useRef(onCoords);

  useEffect(() => { stageRef.current = stage; }, [stage]);
  useEffect(() => { stainRef.current = stainMix; }, [stainMix]);
  useEffect(() => { darkRef.current = darkSurface; }, [darkSurface]);
  useEffect(() => { loupeRef.current = showLoupe; }, [showLoupe]);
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
    let smoothX = 0.68;
    let smoothY = 0.48;
    const mouse = { x: 0.68, y: 0.48, active: false };

    const cells: TissueCell[] = Array.from({ length: 68 }, (_, i) => {
      const kind: TissueCell['kind'] =
        i % 7 === 0 ? 'stroma' : i % 4 === 0 ? 'tumor_nest' : i % 2 === 0 ? 'lymphocyte' : 'matrix';
      return {
        x: Math.random(),
        y: Math.random(),
        vx: (Math.random() - 0.5) * 0.00024,
        vy: (Math.random() - 0.5) * 0.0002,
        r: kind === 'stroma' ? 54 + Math.random() * 44 : kind === 'tumor_nest' ? 22 + Math.random() * 20 : kind === 'lymphocyte' ? 7 + Math.random() * 8 : 13 + Math.random() * 14,
        lobes: 5 + (i % 4),
        phase: Math.random() * Math.PI * 2,
        speed: 0.008 + Math.random() * 0.011,
        kind,
        attn: kind === 'tumor_nest' ? 0.65 + Math.random() * 0.34 : kind === 'stroma' ? 0.25 + Math.random() * 0.25 : 0.06 + Math.random() * 0.22,
      };
    });

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      w = Math.max(1, rect.width);
      h = Math.max(1, rect.height);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener('resize', resize);

    const onMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      mouse.x = (e.clientX - rect.left) / Math.max(rect.width, 1);
      mouse.y = (e.clientY - rect.top) / Math.max(rect.height, 1);
      mouse.active = true;
      if (onCoordsRef.current) {
        onCoordsRef.current(Math.round(mouse.x * 24500), Math.round(mouse.y * 18900));
      }
    };
    window.addEventListener('mousemove', onMove, { passive: true });

    const mixRGB = (a: number[], b: number[], t: number) =>
      a.map((v, i) => Math.round(v + (b[i] - v) * Math.min(1, Math.max(0, t))));

    const drawBlob = (cx: number, cy: number, r: number, lobes: number, phase: number) => {
      ctx.beginPath();
      const steps = 32;
      for (let i = 0; i <= steps; i++) {
        const a = (i / steps) * Math.PI * 2;
        const wob = 1 + Math.sin(a * lobes + phase) * 0.1 + Math.cos(a * (lobes - 2) - phase * 0.65) * 0.06;
        const px = cx + Math.cos(a) * r * wob;
        const py = cy + Math.sin(a) * r * wob;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
    };

    const drawAmbientMicroscopy = (zoom: number, time: number, dark: boolean) => {
      const mix = stainRef.current;
      const temp = mix.scannerTemp * 22;
      const oxRGB = mixRGB([74, 24, 38], [116, 40, 56], mix.hematoxylin); // Rich oxblood/burgundy
      const eoRGB = mixRGB([212, 196, 174], [198, 98, 64], mix.eosin);   // Warm terracotta eosin
      const olRGB = [104, 114, 72];                                      // Botanical olive

      const hema = `rgb(${Math.min(255, Math.max(0, oxRGB[0] + temp))}, ${Math.min(255, Math.max(0, oxRGB[1] + temp * 0.3))}, ${Math.min(255, Math.max(0, oxRGB[2] - temp * 0.25))})`;
      const eosin = `rgb(${Math.min(255, Math.max(0, eoRGB[0] + temp))}, ${Math.min(255, Math.max(0, eoRGB[1] + temp * 0.18))}, ${Math.min(255, Math.max(0, eoRGB[2] - temp * 0.35))})`;
      const olive = `rgb(${olRGB[0]}, ${olRGB[1]}, ${olRGB[2]})`;

      // Subtle architectural stage micrometer coordinate grid
      const gridStep = 84;
      ctx.save();
      ctx.strokeStyle = dark ? 'rgba(215, 205, 189, 0.055)' : 'rgba(58, 30, 35, 0.065)';
      ctx.lineWidth = 0.7;
      for (let x = 0; x < w; x += gridStep) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
      }
      for (let y = 0; y < h; y += gridStep) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      }

      // Precision stage corner registration brackets & ruler ticks
      ctx.strokeStyle = dark ? 'rgba(184, 147, 74, 0.28)' : 'rgba(92, 22, 40, 0.22)';
      ctx.lineWidth = 1.2;
      const b = 18;
      // Top-left & bottom-right optical framing marks
      ctx.beginPath();
      ctx.moveTo(28, 80 + b); ctx.lineTo(28, 80); ctx.lineTo(28 + b, 80);
      ctx.moveTo(w - 28 - b, h - 86); ctx.lineTo(w - 28, h - 86); ctx.lineTo(w - 28, h - 86 - b);
      ctx.stroke();

      // Slow optical latent-axis cross-rings in right field
      const rx = w * 0.74;
      const ry = h * 0.49;
      ctx.strokeStyle = dark ? 'rgba(194, 108, 72, 0.14)' : 'rgba(92, 22, 40, 0.11)';
      for (const rad of [140, 230, 325]) {
        ctx.beginPath();
        ctx.arc(rx, ry, rad + Math.sin(time * 0.5 + rad * 0.01) * 5, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();

      // Draw organic stained tissue layers
      ctx.save();
      ctx.translate(w / 2, h / 2);
      ctx.scale(zoom, zoom);
      ctx.translate(-w / 2, -h / 2);

      // Subtle neural-embedding filaments linking high-attention tumour nests
      const nests = cells.filter((c) => c.kind === 'tumor_nest');
      ctx.lineWidth = 0.9;
      for (let i = 0; i < nests.length; i++) {
        for (let j = i + 1; j < nests.length; j++) {
          const ax = nests[i].x * w;
          const ay = nests[i].y * h;
          const bx = nests[j].x * w;
          const by = nests[j].y * h;
          const d = Math.hypot(ax - bx, ay - by);
          if (d < 230) {
            ctx.strokeStyle = dark ? `rgba(201, 129, 102, ${(1 - d / 230) * 0.28})` : `rgba(92, 22, 40, ${(1 - d / 230) * 0.2})`;
            ctx.setLineDash([4, 5]);
            ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
          }
        }
      }
      ctx.setLineDash([]);

      for (const c of cells) {
        const px = c.x * w + Math.sin(time * 0.25 + c.phase) * 5;
        const py = c.y * h + Math.cos(time * 0.22 + c.phase) * 4;
        const rr = c.r * (0.94 + Math.sin(c.phase) * 0.06);

        if (c.kind === 'stroma') {
          drawBlob(px, py, rr, c.lobes, c.phase);
          ctx.fillStyle = eosin;
          ctx.globalAlpha = dark ? 0.14 : 0.18;
          ctx.fill();
          ctx.strokeStyle = hema;
          ctx.globalAlpha = dark ? 0.26 : 0.24;
          ctx.lineWidth = 1.1;
          ctx.stroke();
        } else if (c.kind === 'tumor_nest') {
          drawBlob(px, py, rr, c.lobes, c.phase);
          ctx.fillStyle = hema;
          ctx.globalAlpha = dark ? 0.26 : 0.22;
          ctx.fill();
          ctx.strokeStyle = eosin;
          ctx.globalAlpha = dark ? 0.42 : 0.34;
          ctx.lineWidth = 1.25;
          ctx.stroke();
          // Distinct hyperchromatic inner nucleolus
          ctx.beginPath();
          ctx.arc(px + Math.sin(c.phase) * 3, py + Math.cos(c.phase) * 3, rr * 0.28, 0, Math.PI * 2);
          ctx.fillStyle = dark ? '#faf8f2' : '#3a1520';
          ctx.globalAlpha = dark ? 0.22 : 0.28;
          ctx.fill();
        } else if (c.kind === 'lymphocyte') {
          ctx.beginPath();
          ctx.arc(px, py, rr, 0, Math.PI * 2);
          ctx.fillStyle = hema;
          ctx.globalAlpha = dark ? 0.36 : 0.32;
          ctx.fill();
        } else {
          ctx.beginPath();
          ctx.arc(px, py, rr, 0, Math.PI * 2);
          ctx.fillStyle = olive;
          ctx.globalAlpha = dark ? 0.18 : 0.16;
          ctx.fill();
          ctx.strokeStyle = olive;
          ctx.globalAlpha = dark ? 0.35 : 0.26;
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      }
      ctx.restore();
      ctx.globalAlpha = 1;
    };

    const drawMLLoupe = (lx: number, ly: number, lr: number, time: number, dark: boolean) => {
      ctx.save();
      ctx.beginPath();
      ctx.arc(lx, ly, lr, 0, Math.PI * 2);
      ctx.clip();

      // Rich high-contrast dark espresso ML latent inspection lens
      ctx.fillStyle = dark ? '#16130f' : '#1f1916';
      ctx.fillRect(lx - lr, ly - lr, lr * 2, lr * 2);

      // Vision Transformer 32x32 patch tokenization grid inside the lens!
      const tokenSize = 34;
      const startX = Math.floor((lx - lr) / tokenSize) * tokenSize;
      const startY = Math.floor((ly - lr) / tokenSize) * tokenSize;

      for (let gx = startX; gx < lx + lr; gx += tokenSize) {
        for (let gy = startY; gy < ly + lr; gy += tokenSize) {
          // Pseudo-attention intensity driven by proximity to nearest tumour nest!
          let peak = 0.05;
          for (const c of cells) {
            if (c.kind !== 'tumor_nest' && c.kind !== 'stroma') continue;
            const d = Math.hypot(c.x * w - (gx + tokenSize / 2), c.y * h - (gy + tokenSize / 2));
            if (d < 85) peak = Math.max(peak, c.attn * (1 - d / 85));
          }
          const pulse = 0.92 + 0.08 * Math.sin(time * 2.2 + gx * 0.05 + gy * 0.05);
          const alpha = Math.min(0.72, peak * pulse);

          ctx.fillStyle =
            peak > 0.42
              ? `rgba(194, 94, 62, ${alpha})` // High-attention terracotta heat token
              : peak > 0.22
              ? `rgba(168, 130, 59, ${alpha * 0.72})` // Brass moderate token
              : `rgba(119, 121, 87, ${alpha * 0.45})`; // Olive background token
          ctx.fillRect(gx + 1.5, gy + 1.5, tokenSize - 3, tokenSize - 3);

          ctx.strokeStyle = 'rgba(250, 248, 242, 0.20)';
          ctx.lineWidth = 0.7;
          ctx.strokeRect(gx + 0.5, gy + 0.5, tokenSize - 1, tokenSize - 1);

          // Tiny numeric attention score on hot tokens
          if (peak > 0.45) {
            ctx.font = '700 8px Consolas, monospace';
            ctx.fillStyle = 'rgba(250, 248, 242, 0.88)';
            ctx.fillText(peak.toFixed(2), gx + 5, gy + 13);
          }
        }
      }

      // Crisp live scanning sweep line across the ViT tokens
      const scanY = ly - lr + (((time * 42) % (lr * 2)));
      ctx.strokeStyle = 'rgba(230, 192, 119, 0.75)';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(lx - lr, scanY); ctx.lineTo(lx + lr, scanY); ctx.stroke();

      // Tiny inner crosshair
      ctx.strokeStyle = 'rgba(250, 248, 242, 0.72)';
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.moveTo(lx - 12, ly); ctx.lineTo(lx + 12, ly);
      ctx.moveTo(lx, ly - 12); ctx.lineTo(lx, ly + 12);
      ctx.stroke();

      ctx.restore();

      // Outer polished brass & oxblood precision bezel
      ctx.save();
      ctx.beginPath();
      ctx.arc(lx, ly, lr, 0, Math.PI * 2);
      ctx.strokeStyle = '#a8823b';
      ctx.lineWidth = 2.6;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(lx, ly, lr + 8, 0, Math.PI * 2);
      ctx.strokeStyle = dark ? 'rgba(250,248,242,0.34)' : 'rgba(92,22,40,0.42)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 6]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Tiny machined brass label tag attached cleanly to the bezel rim
      const tagX = lx + lr * 0.68;
      const tagY = ly - lr * 0.78;
      ctx.fillStyle = '#5c1628';
      ctx.fillRect(tagX, tagY - 12, 106, 18);
      ctx.strokeStyle = '#a8823b';
      ctx.lineWidth = 1;
      ctx.strokeRect(tagX, tagY - 12, 106, 18);
      ctx.font = '700 8.5px Aptos, Arial, sans-serif';
      ctx.fillStyle = '#faf8f2';
      ctx.fillText('ViT TOKEN · ATTN αₖ', tagX + 7, tagY);

      ctx.restore();
    };

    let t = 0;
    const TARGET_ZOOMS = [0.98, 1.15, 1.32, 1.48, 1.72, 1.04];

    const frame = () => {
      t += 0.016;
      const dark = darkRef.current;
      const targetZoom = TARGET_ZOOMS[stageRef.current] ?? 1;
      smoothZoom += (targetZoom - smoothZoom) * 0.055;
      smoothX += (mouse.x - smoothX) * 0.11;
      smoothY += (mouse.y - smoothY) * 0.11;

      for (const c of cells) {
        c.phase += c.speed;
        c.x += c.vx;
        c.y += c.vy;
        if (c.x < -0.1) c.x = 1.1;
        if (c.x > 1.1) c.x = -0.1;
        if (c.y < -0.1) c.y = 1.1;
        if (c.y > 1.1) c.y = -0.1;
      }

      // Base surface fill
      ctx.fillStyle = dark ? '#1f1a17' : '#f4efe4';
      ctx.fillRect(0, 0, w, h);

      // Ambient Pathology Tissue World
      drawAmbientMicroscopy(smoothZoom, t, dark);

      // Interactive Pathology -> ML X-Ray Scanner Loupe
      if (loupeRef.current && w >= 640) {
        drawMLLoupe(smoothX * w, smoothY * h, 118, t, dark);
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
      style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', display: 'block', pointerEvents: 'none' }}
    />
  );
}
