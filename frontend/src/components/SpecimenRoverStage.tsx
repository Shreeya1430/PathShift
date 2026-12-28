import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, Compass, RotateCcw } from 'lucide-react';
import { api, fmtPct, LocoRow, PatchItem, StainStatsResponse } from '../lib/api';

interface SpecimenRoverStageProps {
  stainStats: StainStatsResponse | null;
  locoRow: LocoRow | undefined;
  onSelectCenter?: (c: number) => void;
}

const WELLS = [
  { id: 0, code: 'C0', name: 'RUMC', role: 'Ref Train', x: 0.16, y: 0.36, color: '#a4b876' },
  { id: 1, code: 'C1', name: 'CWZ', role: 'OOD Val', x: 0.35, y: 0.72, color: '#dfbe78' },
  { id: 2, code: 'C2', name: 'UMCU', role: 'OOD Test', x: 0.56, y: 0.30, color: '#e4794f' },
  { id: 3, code: 'C3', name: 'RH', role: 'Src Train', x: 0.73, y: 0.70, color: '#d14964' },
  { id: 4, code: 'C4', name: 'LabPON', role: 'Src Train', x: 0.87, y: 0.34, color: '#e36a81' },
];

/**
 * Interactive motorized darkroom microscope stage (Bruno Simon spirit × real WILDS data).
 * Steer the glowing Brass Objective Probe with WASD / Arrow keys (once focused/clicked)
 * OR click/drag anywhere to physically glide and dock onto Hospital Centres C0–C4.
 * Docking live-streams real CIE76 ΔE, RGB, Phikon LOCO accuracy & real PNG patches!
 */
export function SpecimenRoverStage({ stainStats, locoRow, onSelectCenter }: SpecimenRoverStageProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [docked, setDocked] = useState<number>(2);
  const [driveActive, setDriveActive] = useState(false);
  const [centrePatches, setCentrePatches] = useState<Record<number, PatchItem[]>>({});
  const targetWellRef = useRef<{ x: number; y: number } | null>(null);
  const dockedRef = useRef<number>(2);
  const keysRef = useRef<Record<string, boolean>>({});
  const driveRef = useRef(false);
  const onSelectRef = useRef(onSelectCenter);

  useEffect(() => { onSelectRef.current = onSelectCenter; }, [onSelectCenter]);
  useEffect(() => { driveRef.current = driveActive; }, [driveActive]);

  // Fetch 2 genuine patches per centre lazily on demand (cached in state)
  useEffect(() => {
    if (centrePatches[docked]) return;
    api
      .patches({ center: docked, limit: 2 })
      .then((res) => {
        setCentrePatches((prev) => ({ ...prev, [docked]: res.items }));
      })
      .catch(() => {});
  }, [docked, centrePatches]);

  const steerToWell = (id: number) => {
    const w = WELLS.find((item) => item.id === id);
    if (!w) return;
    targetWellRef.current = { x: w.x, y: w.y };
    setDocked(id);
    dockedRef.current = id;
    onSelectRef.current?.(id);
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let width = 0;
    let height = 0;
    let raf = 0;

    // Probe rigid-body physics state
    const probe = { x: WELLS[2].x, y: WELLS[2].y, vx: 0, vy: 0, angle: -0.4 };
    const trail: Array<{ x: number; y: number }> = [];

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

    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const k = e.key.toLowerCase();
      if (driveRef.current && ['w', 'a', 's', 'd', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(k)) {
        e.preventDefault();
        keysRef.current[k] = true;
        targetWellRef.current = null;
      } else if (['w', 'a', 's', 'd'].includes(k)) {
        keysRef.current[k] = true;
        targetWellRef.current = null;
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      keysRef.current[e.key.toLowerCase()] = false;
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);

    const steerFromPointer = (clientX: number, clientY: number) => {
      const rect = canvas.getBoundingClientRect();
      const nx = Math.max(0.05, Math.min(0.95, (clientX - rect.left) / Math.max(rect.width, 1)));
      const ny = Math.max(0.08, Math.min(0.92, (clientY - rect.top) / Math.max(rect.height, 1)));
      targetWellRef.current = { x: nx, y: ny };
      setDriveActive(true);
    };

    let dragging = false;
    const onDown = (e: MouseEvent) => {
      dragging = true;
      steerFromPointer(e.clientX, e.clientY);
    };
    const onMove = (e: MouseEvent) => {
      if (dragging) steerFromPointer(e.clientX, e.clientY);
    };
    const onUp = () => { dragging = false; };
    canvas.addEventListener('mousedown', onDown);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);

    let t = 0;
    const step = () => {
      t += 0.02;
      const dark = document.documentElement.getAttribute('data-theme') !== 'unused';
      const deeper = document.documentElement.getAttribute('data-theme') === 'dark';

      // Physics update (WASD / Arrow keys / click autopilot)
      const accel = 0.0014;
      let ax = 0;
      let ay = 0;
      const ks = keysRef.current;
      if (ks['w'] || ks['arrowup']) ay -= accel;
      if (ks['s'] || ks['arrowdown']) ay += accel;
      if (ks['a'] || ks['arrowleft']) ax -= accel;
      if (ks['d'] || ks['arrowright']) ax += accel;

      if (ax === 0 && ay === 0 && targetWellRef.current) {
        const dx = targetWellRef.current.x - probe.x;
        const dy = targetWellRef.current.y - probe.y;
        const dist = Math.hypot(dx, dy);
        if (dist > 0.012) {
          ax = (dx / dist) * Math.min(accel * 1.4, dist * 0.022);
          ay = (dy / dist) * Math.min(accel * 1.4, dist * 0.022);
        } else {
          targetWellRef.current = null;
        }
      }

      probe.vx = (probe.vx + ax) * 0.88;
      probe.vy = (probe.vy + ay) * 0.88;
      const speed = Math.hypot(probe.vx, probe.vy);
      if (speed > 0.018) {
        probe.vx = (probe.vx / speed) * 0.018;
        probe.vy = (probe.vy / speed) * 0.018;
      }

      probe.x = Math.max(0.05, Math.min(0.95, probe.x + probe.vx));
      probe.y = Math.max(0.08, Math.min(0.92, probe.y + probe.vy));
      if (speed > 0.0005) {
        const want = Math.atan2(probe.vy, probe.vx);
        let diff = want - probe.angle;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        probe.angle += diff * 0.18;
      }

      // Check well proximity docking
      for (const w of WELLS) {
        const d = Math.hypot(probe.x - w.x, probe.y - w.y);
        if (d < 0.075 && dockedRef.current !== w.id) {
          dockedRef.current = w.id;
          setDocked(w.id);
          onSelectRef.current?.(w.id);
        }
      }

      trail.push({ x: probe.x, y: probe.y });
      if (trail.length > 48) trail.shift();

      // Frosted mid-tone mineral drafting stage matching the fog vault
      ctx.fillStyle = deeper ? '#1a1614' : '#332d28';
      ctx.fillRect(0, 0, width, height);

      ctx.strokeStyle = 'rgba(247,241,232,0.09)';
      ctx.lineWidth = 1;
      const gStep = 44;
      for (let gx = 0; gx < width; gx += gStep) {
        ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, height); ctx.stroke();
      }
      for (let gy = 0; gy < height; gy += gStep) {
        ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(width, gy); ctx.stroke();
      }

      // Transfer shift arcs from C0 to C1–C4
      const c0 = WELLS[0];
      for (let i = 1; i < WELLS.length; i++) {
        const w = WELLS[i];
        const x0 = c0.x * width;
        const y0 = c0.y * height;
        const x2 = w.x * width;
        const y2 = w.y * height;
        const cx = (x0 + x2) / 2;
        const cy = (y0 + y2) / 2 - 48;
        ctx.beginPath();
        ctx.setLineDash([4, 6]);
        ctx.strokeStyle = dockedRef.current === w.id ? w.color : dark ? 'rgba(216,180,110,0.22)' : 'rgba(28,23,20,0.22)';
        ctx.lineWidth = dockedRef.current === w.id ? 1.8 : 1;
        ctx.moveTo(x0, y0);
        ctx.quadraticCurveTo(cx, cy, x2, y2);
        ctx.stroke();
        ctx.setLineDash([]);

        // Animated drift pulse travelling along arc
        const u = (t * 0.25 + i * 0.22) % 1;
        const iu = 1 - u;
        const px = iu * iu * x0 + 2 * iu * u * cx + u * u * x2;
        const py = iu * iu * y0 + 2 * iu * u * cy + u * u * y2;
        ctx.fillStyle = w.color;
        ctx.beginPath();
        ctx.arc(px, py, 3, 0, Math.PI * 2);
        ctx.fill();
      }

      // Probe tire/condenser trail
      if (trail.length > 2) {
        for (let i = 1; i < trail.length; i++) {
          ctx.beginPath();
          ctx.strokeStyle = `rgba(196, 77, 45, ${(i / trail.length) * (dark ? 0.52 : 0.45)})`;
          ctx.lineWidth = (i / trail.length) * 3.2;
          ctx.moveTo(trail[i - 1].x * width, trail[i - 1].y * height);
          ctx.lineTo(trail[i].x * width, trail[i].y * height);
          ctx.stroke();
        }
      }

      const rx = probe.x * width;
      const ry = probe.y * height;

      // Hospital specimen wells
      for (const w of WELLS) {
        const sx = w.x * width;
        const sy = w.y * height;
        const isD = dockedRef.current === w.id;
        const pulse = (t * 0.55 + w.id * 0.21) % 1;

        // Expanding radar pulse ring
        ctx.beginPath();
        ctx.arc(sx, sy, 18 + pulse * (isD ? 36 : 22), 0, Math.PI * 2);
        ctx.strokeStyle = w.color;
        ctx.globalAlpha = (1 - pulse) * (isD ? 0.72 : 0.34);
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.globalAlpha = 1;

        // Specimen pad disc
        ctx.beginPath();
        ctx.arc(sx, sy, isD ? 24 : 18, 0, Math.PI * 2);
        ctx.fillStyle = dark ? 'rgba(18,14,13,0.9)' : 'rgba(251,248,241,0.92)';
        ctx.fill();
        ctx.strokeStyle = w.color;
        ctx.lineWidth = isD ? 2.4 : 1.4;
        ctx.stroke();

        // Inner stained well droplet
        ctx.beginPath();
        ctx.arc(sx, sy, isD ? 7 : 5, 0, Math.PI * 2);
        ctx.fillStyle = w.color;
        ctx.fill();

        // Label
        ctx.font = '700 11px Aptos, Arial, sans-serif';
        ctx.fillStyle = dark ? '#f5efe5' : '#1c1714';
        const right = sx > width * 0.74;
        ctx.textAlign = right ? 'right' : 'left';
        ctx.fillText(`${w.code} · ${w.name}`, right ? sx - 30 : sx + 30, sy - 2);
        ctx.font = '600 9.5px Consolas, monospace';
        ctx.fillStyle = w.color;
        ctx.fillText(w.role.toUpperCase(), right ? sx - 30 : sx + 30, sy + 12);
      }
      ctx.textAlign = 'left';

      // Target waypoint ring when click-steering
      if (targetWellRef.current) {
        const tx = targetWellRef.current.x * width;
        const ty = targetWellRef.current.y * height;
        ctx.beginPath();
        ctx.arc(tx, ty, 12 + Math.sin(t * 6) * 2.5, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(216,180,110,0.65)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // Soft contact shadow under rover chassis (Bruno Simon tactile polish!)
      ctx.save();
      ctx.translate(rx + 4, ry + 6);
      ctx.rotate(probe.angle);
      ctx.fillStyle = dark ? 'rgba(0,0,0,0.45)' : 'rgba(23,19,17,0.16)';
      ctx.beginPath();
      ctx.moveTo(15, 0);
      ctx.lineTo(-10, -10);
      ctx.lineTo(-6, 0);
      ctx.lineTo(-10, 10);
      ctx.closePath();
      ctx.fill();
      ctx.restore();

      // Steerable Brass Optical Probe (Bruno Simon tribute!)
      ctx.save();
      ctx.translate(rx, ry);
      ctx.rotate(probe.angle);

      // Condenser spotlight cone
      const cone = ctx.createRadialGradient(22, 0, 2, 46, 0, 74);
      cone.addColorStop(0, dark ? 'rgba(224,123,80,0.28)' : 'rgba(196,77,45,0.22)');
      cone.addColorStop(1, 'rgba(196,77,45,0)');
      ctx.fillStyle = cone;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(78, -32);
      ctx.lineTo(78, 32);
      ctx.closePath();
      ctx.fill();

      // Chassis chevron + copper lens
      ctx.fillStyle = dark ? '#f4eee4' : '#171311';
      ctx.strokeStyle = '#c44d2d';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(15, 0);
      ctx.lineTo(-10, -10);
      ctx.lineTo(-6, 0);
      ctx.lineTo(-10, 10);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#e07b50';
      ctx.beginPath();
      ctx.arc(2, 0, 3.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      raf = requestAnimationFrame(step);
    };
    step();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      canvas.removeEventListener('mousedown', onDown);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, []);

  const currentStat = stainStats?.centres.find((c) => c.center === docked);
  const currentPatches = centrePatches[docked] || [];
  const wellMeta = WELLS[docked];

  return (
    <div className="df-split" style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.45fr) minmax(0, 0.85fr)', gap: '1.8rem', alignItems: 'stretch' }}>
      {/* Interactive Stage Canvas */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem', minWidth: 0 }}>
        <div
          style={{
            position: 'relative',
            height: '390px',
            border: '1px solid var(--line-strong)',
            overflow: 'hidden',
            cursor: 'crosshair',
          }}
        >
          <canvas
            ref={canvasRef}
            onClick={() => setDriveActive(true)}
            aria-label="Interactive motorized microscope stage — drive with WASD, arrow keys, or click any hospital well"
            style={{ width: '100%', height: '100%', display: 'block' }}
          />
          <div
            style={{
              position: 'absolute',
              top: '12px',
              left: '14px',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.45rem',
              padding: '0.32rem 0.68rem',
              background: 'rgba(8,6,6,0.78)',
              border: '1px solid var(--line-hairline)',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.62rem',
              letterSpacing: '0.1em',
              color: driveActive ? '#e27b4f' : '#a89b8a',
            }}
          >
            <Compass size={11} />
            {driveActive ? 'DRIVE ACTIVE · WASD / ARROWS / CLICK' : 'CLICK STAGE TO DRIVE · WASD / ARROWS'}
          </div>
          <button
            type="button"
            onClick={() => steerToWell(0)}
            title="Return probe to Reference Centre 0"
            style={{
              position: 'absolute',
              bottom: '12px',
              right: '14px',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.35rem',
              padding: '0.32rem 0.65rem',
              background: 'rgba(8,6,6,0.78)',
              border: '1px solid var(--line-strong)',
              color: '#f5efe5',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.6rem',
              cursor: 'pointer',
            }}
          >
            <RotateCcw size={11} /> C0 HOME
          </button>
        </div>

        {/* Auto-Drive Quick Dock Pills */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem' }}>
          {WELLS.map((w) => {
            const act = docked === w.id;
            return (
              <button
                key={w.id}
                type="button"
                onClick={() => steerToWell(w.id)}
                style={{
                  padding: '0.42rem 0.85rem',
                  borderRadius: '999px',
                  border: `1px solid ${act ? w.color : 'var(--line-hairline)'}`,
                  background: act ? w.color : 'transparent',
                  color: act ? '#1c1714' : 'var(--ink-muted)',
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  cursor: 'pointer',
                  transition: 'all 0.2s ease',
                }}
              >
                {w.code} &middot; {w.name}
              </button>
            );
          })}
        </div>
      </div>

      {/* Live Docked Hospital Readout + Real PNG Patches */}
      <div
        style={{
          minWidth: 0,
          padding: '1.6rem',
          background: 'var(--bg-graphite)',
          borderTop: `2px solid ${wellMeta.color}`,
          borderBottom: '1px solid var(--line-hairline)',
          boxShadow: 'var(--shadow-subtle)',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          gap: '1.2rem',
        }}
      >
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.65rem', letterSpacing: '0.16em', color: wellMeta.color }}>
              LOCKED &middot; {wellMeta.code} // {wellMeta.role.toUpperCase()}
            </span>
            {currentStat && (
              <span style={{ width: '24px', height: '10px', background: currentStat.hex_swatch, border: '1px solid var(--line-strong)' }} title={`Mean tissue colour ${currentStat.hex_swatch}`} />
            )}
          </div>

          <h3 style={{ fontFamily: 'var(--font-heading)', fontSize: '2.45rem', fontWeight: 400, lineHeight: 1, color: 'var(--ink-primary)', margin: '0 0 1.1rem' }}>
            {currentStat?.name || `${wellMeta.code} · ${wellMeta.name}`}
          </h3>

          <div style={{ display: 'grid', gap: '0.6rem', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--line-hairline)', paddingBottom: '0.4rem' }}>
              <span>CIE76 &Delta;E vs. C0</span>
              <strong style={{ color: 'var(--ink-primary)', fontFamily: 'var(--font-mono)' }}>
                {currentStat ? currentStat.delta_e_from_c0.toFixed(2) : '—'}
              </strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--line-hairline)', paddingBottom: '0.4rem' }}>
              <span>Phikon LOCO Acc</span>
              <strong style={{ color: wellMeta.color, fontFamily: 'var(--font-mono)' }}>
                {fmtPct(locoRow?.per_centre[String(docked)]?.accuracy.mean)}
              </strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--line-hairline)', paddingBottom: '0.4rem' }}>
              <span>Mean RGB</span>
              <strong style={{ color: 'var(--ink-primary)', fontFamily: 'var(--font-mono)' }}>
                {currentStat ? currentStat.rgb_mean.map((v) => v.toFixed(0)).join(' / ') : '—'}
              </strong>
            </div>
          </div>

          {/* Real Tissue Patches from this exact hospital centre */}
          <div style={{ marginTop: '1.15rem' }}>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.62rem', letterSpacing: '0.12em', color: 'var(--ink-dim)', marginBottom: '0.5rem' }}>
              REAL WILDS PATCHES ({wellMeta.code})
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '0.65rem' }}>
              {currentPatches.length > 0 ? (
                currentPatches.map((p) => (
                  <div key={p.image_id} style={{ border: '1px solid var(--line-hairline)', background: 'var(--bg-deep)' }}>
                    <img
                      src={api.patchImageUrl(p.image_id, 'raw')}
                      alt={`Real patch #${p.image_id} from centre ${p.center}`}
                      style={{ width: '100%', aspectRatio: '1 / 1', objectFit: 'cover', display: 'block' }}
                    />
                    <div style={{ padding: '0.3rem 0.45rem', fontFamily: 'var(--font-mono)', fontSize: '0.58rem', color: 'var(--ink-muted)', display: 'flex', justifyContent: 'space-between' }}>
                      <span>#{p.image_id}</span>
                      <span style={{ color: p.label === 1 ? '#e27b4f' : '#97a668' }}>{p.label === 1 ? 'TUMOUR' : 'NORMAL'}</span>
                    </div>
                  </div>
                ))
              ) : (
                <div style={{ gridColumn: 'span 2', fontSize: '0.78rem', color: 'var(--ink-dim)', paddingBlock: '1rem' }}>
                  Loading centre patches&hellip;
                </div>
              )}
            </div>
          </div>
        </div>

        <Link
          to="/cross-centre"
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            paddingTop: '0.85rem',
            borderTop: '1px solid var(--line-hairline)',
            color: 'var(--accent-gold)',
            fontSize: '0.78rem',
            fontWeight: 700,
            letterSpacing: '0.08em',
            textTransform: 'uppercase',
          }}
        >
          Open Full 5-Centre Matrix <ArrowRight size={14} />
        </Link>
      </div>
    </div>
  );
}
