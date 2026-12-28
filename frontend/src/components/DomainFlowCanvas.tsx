import { useEffect, useRef } from 'react';

interface DomainFlowCanvasProps {
  activeCenter?: number | null;
  onSelectCenter?: (center: number) => void;
}

const STATIONS = [
  { id: 0, label: 'C0 · RUMC (Ref)', x: 0.12, y: 0.30, darkColor: '#9aa86b', lightColor: '#55663f' },
  { id: 1, label: 'C1 · CWZ (Val)', x: 0.33, y: 0.72, darkColor: '#d4af6a', lightColor: '#9a742d' },
  { id: 2, label: 'C2 · UMCU (Test)', x: 0.56, y: 0.28, darkColor: '#e07a52', lightColor: '#b85636' },
  { id: 3, label: 'C3 · RH', x: 0.74, y: 0.70, darkColor: '#c83e58', lightColor: '#6b1d2e' },
  { id: 4, label: 'C4 · LabPON', x: 0.87, y: 0.28, darkColor: '#d95d74', lightColor: '#8c243a' },
];

/**
 * Energetic 60fps HTML5 vector flow field inspired by earth.nullschool.net.
 * Radiates pulsing domain-shift waves from Centre 0 to Centres 1-4 and warps
 * streamlines smoothly around the user's cursor.
 */
export function DomainFlowCanvas({ activeCenter = null, onSelectCenter }: DomainFlowCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const activeRef = useRef<number | null>(activeCenter);
  const mouseRef = useRef<{ x: number; y: number; active: boolean }>({ x: 0.5, y: 0.5, active: false });

  useEffect(() => {
    activeRef.current = activeCenter;
  }, [activeCenter]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let width = 0;
    let height = 0;
    let raf = 0;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener('resize', resize);

    const onMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      mouseRef.current = {
        x: (e.clientX - rect.left) / Math.max(rect.width, 1),
        y: (e.clientY - rect.top) / Math.max(rect.height, 1),
        active: true,
      };
    };
    const onLeave = () => {
      mouseRef.current.active = false;
    };
    const onClick = (e: MouseEvent) => {
      if (!onSelectCenter) return;
      const rect = canvas.getBoundingClientRect();
      const cx = (e.clientX - rect.left) / Math.max(rect.width, 1);
      const cy = (e.clientY - rect.top) / Math.max(rect.height, 1);
      let nearest = -1;
      let bestD = 0.1;
      for (const s of STATIONS) {
        const d = Math.hypot(cx - s.x, cy - s.y);
        if (d < bestD) {
          bestD = d;
          nearest = s.id;
        }
      }
      if (nearest >= 0) onSelectCenter(nearest);
    };

    canvas.addEventListener('mousemove', onMove, { passive: true });
    canvas.addEventListener('mouseleave', onLeave);
    canvas.addEventListener('click', onClick);

    const PALETTE_DARK = ['#e07a52', '#9aa86b', '#c83e58', '#d4af6a', '#d95d74'];
    const PALETTE_LIGHT = ['#b85636', '#55663f', '#6b1d2e', '#9a742d', '#8c243a'];
    const COUNT = 170;
    const particles = Array.from({ length: COUNT }, (_, i) => ({
      x: Math.random(),
      y: Math.random(),
      age: Math.random() * 140,
      maxAge: 90 + Math.random() * 110,
      speed: 0.0018 + Math.random() * 0.0022,
      colorIdx: i % 5,
      width: 1.35 + (i % 3) * 0.5,
    }));

    // Traveling data packets along arcs from C0 to C1..C4
    const packets = [1, 2, 3, 4].map((targetId, idx) => ({
      targetId,
      t: idx * 0.23,
      speed: 0.0055 + idx * 0.0009,
    }));

    const fieldAngle = (nx: number, ny: number, t: number) => {
      let angle =
        Math.sin(nx * 4.8 + t * 0.7) * 1.05 +
        Math.cos(ny * 4.2 - t * 0.52) * 0.85 +
        Math.sin((nx + ny) * 2.9 + t * 0.35) * 0.45;

      const ac = activeRef.current;
      if (ac !== null && STATIONS[ac]) {
        const st = STATIONS[ac];
        const dx = st.x - nx;
        const dy = st.y - ny;
        const dist = Math.hypot(dx, dy);
        if (dist < 0.48) {
          const pull = Math.atan2(dy, dx);
          angle = angle * 0.3 + pull * 0.7;
        }
      }

      if (mouseRef.current.active) {
        const dx = nx - mouseRef.current.x;
        const dy = ny - mouseRef.current.y;
        const d = Math.hypot(dx, dy);
        if (d < 0.28 && d > 0.004) {
          angle += (Math.atan2(dy, dx) + Math.PI * 0.5 - angle) * (1 - d / 0.28) * 0.85;
        }
      }
      return angle;
    };

    const drawStationsAndPackets = (time: number, dark: boolean) => {
      ctx.save();
      const c0 = STATIONS[0];

      // Curved hospital transfer arcs + animated traveling signal pulses
      for (const pk of packets) {
        const s = STATIONS[pk.targetId];
        const col = dark ? s.darkColor : s.lightColor;
        const x0 = c0.x * width;
        const y0 = c0.y * height;
        const x2 = s.x * width;
        const y2 = s.y * height;
        const cx = (x0 + x2) / 2;
        const cy = (y0 + y2) / 2 - 42;

        ctx.beginPath();
        ctx.strokeStyle = activeRef.current === s.id ? col : dark ? 'rgba(246,239,228,0.18)' : 'rgba(28,23,20,0.20)';
        ctx.lineWidth = activeRef.current === s.id ? 2 : 1.05;
        ctx.setLineDash([5, 5]);
        ctx.moveTo(x0, y0);
        ctx.quadraticCurveTo(cx, cy, x2, y2);
        ctx.stroke();
        ctx.setLineDash([]);

        // Bezier point at pk.t
        pk.t = (pk.t + pk.speed) % 1;
        const u = 1 - pk.t;
        const px = u * u * x0 + 2 * u * pk.t * cx + pk.t * pk.t * x2;
        const py = u * u * y0 + 2 * u * pk.t * cy + pk.t * pk.t * y2;
        ctx.beginPath();
        ctx.arc(px, py, 4.2, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.beginPath();
        ctx.arc(px, py, 10, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.globalAlpha = dark ? 0.28 : 0.2;
        ctx.fill();
        ctx.globalAlpha = 1;
      }

      // Station beacon ripples
      for (const s of STATIONS) {
        const col = dark ? s.darkColor : s.lightColor;
        const sx = s.x * width;
        const sy = s.y * height;
        const isAct = activeRef.current === s.id;
        const pulse = (time * 0.9 + s.id * 0.27) % 1;

        ctx.beginPath();
        ctx.arc(sx, sy, 8 + pulse * (isAct ? 32 : 20), 0, Math.PI * 2);
        ctx.strokeStyle = col;
        ctx.globalAlpha = (1 - pulse) * (isAct ? 0.88 : 0.45);
        ctx.lineWidth = isAct ? 2 : 1.1;
        ctx.stroke();
        ctx.globalAlpha = 1;

        ctx.beginPath();
        ctx.arc(sx, sy, isAct ? 12 : 8.5, 0, Math.PI * 2);
        ctx.fillStyle = dark ? '#15110f' : '#fbf8f1';
        ctx.fill();
        ctx.strokeStyle = col;
        ctx.lineWidth = isAct ? 2.6 : 1.8;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(sx, sy, isAct ? 4.8 : 3.4, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();

        ctx.font = '700 11px Aptos, Arial, sans-serif';
        ctx.fillStyle = dark ? '#f6efe4' : '#1c1714';
        const alignRight = sx > width * 0.72;
        ctx.textAlign = alignRight ? 'right' : 'left';
        ctx.fillText(s.label, alignRight ? sx - 16 : sx + 16, sy + 4);
      }
      ctx.textAlign = 'left';
      ctx.restore();
    };

    let t = 0;
    let lastDark: boolean | null = null;
    const step = () => {
      const dark = document.documentElement.getAttribute('data-theme') !== 'light';
      if (lastDark !== dark) {
        ctx.fillStyle = dark ? '#0c0908' : '#f3ede2';
        ctx.fillRect(0, 0, width, height);
        lastDark = dark;
      } else {
        ctx.fillStyle = dark ? 'rgba(12, 9, 8, 0.16)' : 'rgba(243, 237, 226, 0.16)';
        ctx.fillRect(0, 0, width, height);
      }

      const pal = dark ? PALETTE_DARK : PALETTE_LIGHT;
      t += 0.018;
      for (const p of particles) {
        const px = p.x * width;
        const py = p.y * height;
        const ang = fieldAngle(p.x, p.y, t);
        p.x += Math.cos(ang) * p.speed;
        p.y += Math.sin(ang) * p.speed;
        p.age += 1;

        if (p.age > p.maxAge || p.x < 0 || p.x > 1 || p.y < 0 || p.y > 1) {
          p.x = Math.random();
          p.y = Math.random();
          p.age = 0;
          continue;
        }
        ctx.beginPath();
        ctx.strokeStyle = pal[p.colorIdx];
        ctx.lineWidth = p.width;
        ctx.globalAlpha = dark ? 0.58 : 0.48;
        ctx.moveTo(px, py);
        ctx.lineTo(p.x * width, p.y * height);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      drawStationsAndPackets(t, dark);
      raf = requestAnimationFrame(step);
    };

    step();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
      canvas.removeEventListener('mousemove', onMove);
      canvas.removeEventListener('mouseleave', onLeave);
      canvas.removeEventListener('click', onClick);
    };
  }, [onSelectCenter]);

  return (
    <canvas
      ref={canvasRef}
      aria-label="Live animated domain-shift vector flow field across five hospitals"
      style={{ width: '100%', height: '100%', display: 'block', cursor: 'crosshair' }}
    />
  );
}
