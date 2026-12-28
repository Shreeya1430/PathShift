import { useEffect, useRef, useState } from 'react';

interface GraphNode {
  id: string;
  label: string;
  group: 'CENTRE' | 'MODEL' | 'STRATEGY' | 'HEAD';
  stat: string;
  x: number;
  y: number;
  z: number;
  color: string;
}

const NODES: GraphNode[] = [
  { id: 'c0', label: 'C0 · RUMC', group: 'CENTRE', stat: 'Reference · Train Split', x: -1.45, y: 0.75, z: -0.4, color: '#a4b876' },
  { id: 'c1', label: 'C1 · CWZ', group: 'CENTRE', stat: 'OOD Validation · 10 Slides', x: -0.8, y: -0.9, z: 0.8, color: '#dfbe78' },
  { id: 'c2', label: 'C2 · UMCU', group: 'CENTRE', stat: 'OOD Test · 10 Slides', x: 0.9, y: -0.8, z: 0.9, color: '#e4794f' },
  { id: 'c3', label: 'C3 · RH', group: 'CENTRE', stat: 'Source · Train Split', x: 1.5, y: 0.55, z: -0.5, color: '#d14964' },
  { id: 'c4', label: 'C4 · LabPON', group: 'CENTRE', stat: 'Source · Train Split', x: 0.15, y: 1.25, z: -0.8, color: '#e36a81' },
  { id: 'phikon', label: 'Phikon ViT-B/16', group: 'MODEL', stat: '768-D', x: 0, y: 0.1, z: 0.1, color: '#e4794f' },
  { id: 'resnet', label: 'ResNet-50', group: 'MODEL', stat: '2048-D', x: -0.95, y: 0.15, z: -0.95, color: '#a4b876' },
  { id: 'dense', label: 'DenseNet-121', group: 'MODEL', stat: '1024-D', x: 0.95, y: 0.2, z: -0.9, color: '#dfbe78' },
  { id: 'macenko', label: 'Macenko Norm', group: 'STRATEGY', stat: 'Pilot protocol', x: -0.45, y: 0.85, z: 1.1, color: '#d14964' },
  { id: 'aug', label: 'Stain Aug', group: 'STRATEGY', stat: 'Pilot protocol', x: 0.55, y: 0.8, z: 1.05, color: '#dfbe78' },
  { id: 'adapt', label: 'Residual Adapter', group: 'HEAD', stat: 'Pilot protocol', x: 0, y: -1.15, z: -0.25, color: '#f7f1e8' },
  { id: 'mil', label: 'Attention-MIL', group: 'HEAD', stat: 'Pilot protocol', x: 0, y: -0.45, z: -1.35, color: '#e4794f' },
];

const EDGES: Array<[string, string]> = [
  ['c0', 'phikon'], ['c1', 'phikon'], ['c2', 'phikon'], ['c3', 'phikon'], ['c4', 'phikon'],
  ['c0', 'resnet'], ['c2', 'resnet'], ['c3', 'dense'], ['c4', 'dense'],
  ['phikon', 'macenko'], ['phikon', 'aug'], ['phikon', 'adapt'], ['phikon', 'mil'],
  ['resnet', 'aug'], ['resnet', 'adapt'], ['dense', 'mil'], ['c2', 'adapt'], ['c1', 'macenko'],
];

/**
 * Active Theory-inspired drag-to-orbit 3D spatial knowledge constellation.
 * Maps the real relationships across 5 hospitals, 3 models, stain strategies, and heads.
 */
export function ActiveTheoryMesh() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [selected, setSelected] = useState<GraphNode>(NODES[5]); // Phikon centrepiece
  const rotRef = useRef({ rx: 0.2, ry: 0.35, vx: 0, vy: 0.0028, dragging: false, lx: 0, ly: 0 });
  const selRef = useRef(selected.id);
  useEffect(() => { selRef.current = selected.id; }, [selected.id]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let w = 0;
    let h = 0;
    let raf = 0;
    const projected: Array<{ node: GraphNode; sx: number; sy: number; pz: number; scale: number }> = [];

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

    const onDown = (e: MouseEvent) => {
      rotRef.current.dragging = true;
      rotRef.current.lx = e.clientX;
      rotRef.current.ly = e.clientY;
      // Hit-test nodes
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      for (const p of projected) {
        if (Math.hypot(mx - p.sx, my - p.sy) < 22) {
          setSelected(p.node);
          break;
        }
      }
    };
    const onMove = (e: MouseEvent) => {
      if (!rotRef.current.dragging) return;
      const dx = e.clientX - rotRef.current.lx;
      const dy = e.clientY - rotRef.current.ly;
      rotRef.current.lx = e.clientX;
      rotRef.current.ly = e.clientY;
      rotRef.current.vy = dx * 0.006;
      rotRef.current.vx = dy * 0.006;
      rotRef.current.ry += rotRef.current.vy;
      rotRef.current.rx = Math.max(-1.1, Math.min(1.1, rotRef.current.rx + rotRef.current.vx));
    };
    const onUp = () => { rotRef.current.dragging = false; };
    canvas.addEventListener('mousedown', onDown);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);

    const step = () => {
      const r = rotRef.current;
      if (!r.dragging) {
        r.ry += r.vy * 0.92 + 0.0022;
        r.vy *= 0.94;
        r.vx *= 0.94;
      }

      ctx.fillStyle = '#221d1a';
      ctx.fillRect(0, 0, w, h);

      const cosY = Math.cos(r.ry);
      const sinY = Math.sin(r.ry);
      const cosX = Math.cos(r.rx);
      const sinX = Math.sin(r.rx);
      const radius = Math.min(w, h) * 0.3;

      projected.length = 0;
      const map: Record<string, { sx: number; sy: number; pz: number; scale: number; node: GraphNode }> = {};
      for (const n of NODES) {
        const x1 = n.x * cosY - n.z * sinY;
        const z1 = n.x * sinY + n.z * cosY;
        const y2 = n.y * cosX - z1 * sinX;
        const z2 = n.y * sinX + z1 * cosX;
        const scale = 3.2 / (3.2 + z2);
        const sx = w / 2 + x1 * radius * scale;
        const sy = h / 2 - y2 * radius * scale;
        const rec = { node: n, sx, sy, pz: z2, scale };
        projected.push(rec);
        map[n.id] = rec;
      }

      // Edges
      for (const [aId, bId] of EDGES) {
        const a = map[aId];
        const b = map[bId];
        if (!a || !b) continue;
        const activeEdge = aId === selRef.current || bId === selRef.current;
        ctx.beginPath();
        ctx.strokeStyle = activeEdge ? 'rgba(228,121,79,0.72)' : 'rgba(247,241,232,0.14)';
        ctx.lineWidth = activeEdge ? 1.8 : 0.9;
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.stroke();
      }

      // Depth-sorted nodes
      projected.sort((p, q) => q.pz - p.pz);
      for (const p of projected) {
        const isSel = p.node.id === selRef.current;
        const rad = (isSel ? 9 : 6) * p.scale;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, rad * 2.2, 0, Math.PI * 2);
        ctx.fillStyle = p.node.color;
        ctx.globalAlpha = isSel ? 0.28 : 0.1;
        ctx.fill();
        ctx.globalAlpha = Math.max(0.45, Math.min(1, p.scale * 0.85));

        ctx.beginPath();
        ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2);
        ctx.fillStyle = p.node.color;
        ctx.fill();
        if (isSel) {
          ctx.strokeStyle = '#f7f1e8';
          ctx.lineWidth = 2;
          ctx.stroke();
        }

        ctx.font = `${isSel ? '700' : '600'} ${Math.round(10.5 * Math.max(0.82, p.scale))}px Consolas, monospace`;
        ctx.fillStyle = '#f7f1e8';
        ctx.fillText(p.node.label, p.sx + rad + 6, p.sy + 3.5);
        ctx.globalAlpha = 1;
      }

      raf = requestAnimationFrame(step);
    };
    step();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
      canvas.removeEventListener('mousedown', onDown);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, []);

  return (
    <div style={{ display: 'grid', gap: '0.9rem' }}>
      <div style={{ position: 'relative', height: '330px', border: '1px solid rgba(247,241,232,0.2)', overflow: 'hidden', cursor: 'grab' }}>
        <canvas ref={canvasRef} data-cursor="ORBIT" aria-label="Drag to orbit 3D research constellation graph" style={{ width: '100%', height: '100%', display: 'block' }} />
        <div style={{ position: 'absolute', top: '12px', left: '14px', fontFamily: 'var(--font-mono)', fontSize: '0.6rem', letterSpacing: '0.14em', color: '#c9beb0', background: 'rgba(18,14,12,0.75)', padding: '0.3rem 0.65rem' }}>
          DRAG TO ORBIT &middot; CLICK ANY NODE
        </div>
        <div style={{ position: 'absolute', bottom: '12px', right: '14px', background: 'rgba(18,14,12,0.86)', borderLeft: `2px solid ${selected.color}`, padding: '0.55rem 0.9rem', textAlign: 'right' }}>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.56rem', letterSpacing: '0.12em', color: selected.color }}>{selected.group}</div>
          <div style={{ fontFamily: 'var(--font-heading)', fontSize: '1.25rem', color: '#f7f1e8', lineHeight: 1.1 }}>{selected.label}</div>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.62rem', color: '#c9beb0', marginTop: '2px' }}>{selected.stat}</div>
        </div>
      </div>
    </div>
  );
}
