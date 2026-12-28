/**
 * Publication-grade responsive SVG charts styled for PathShift
 * (Times New Roman / Aptos · Oxblood / Sage / Ochre / Charcoal · Zero Blue).
 * Includes linked hover highlighting and exact custom floating tooltips.
 */
import { useState } from 'react';

export interface SeriesLine {
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  points: Array<{ x: number; y: number | null; std?: number | null; label?: string }>;
}

export function LearningCurveChart({
  series,
  xTicks,
  xLabel,
  yLabel,
  yMin = 0.4,
  yMax = 1.0,
  height = 310,
}: {
  series: SeriesLine[];
  xTicks: number[];
  xLabel: string;
  yLabel: string;
  yMin?: number;
  yMax?: number;
  height?: number;
}) {
  const [hovered, setHovered] = useState<{
    seriesId: string;
    label: string;
    x: number;
    y: number;
    std?: number | null;
    px: number;
    py: number;
    color: string;
  } | null>(null);

  const W = 720;
  const H = height;
  const pad = { top: 24, right: 26, bottom: 52, left: 56 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const logX = (k: number) => {
    const minL = Math.log2(Math.min(...xTicks));
    const maxL = Math.log2(Math.max(...xTicks));
    return pad.left + ((Math.log2(k) - minL) / Math.max(maxL - minL, 1)) * plotW;
  };

  const scaleY = (v: number) => pad.top + (1 - (Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * plotH;
  const yTicks = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].filter((t) => t >= yMin - 1e-6 && t <= yMax + 1e-6);

  return (
    <div className="ps-chart-wrap" onMouseLeave={() => setHovered(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} className="ps-chart-svg" role="img" aria-label={yLabel}>
        {yTicks.map((t) => {
          const y = scaleY(t);
          return (
            <g key={t}>
              <line x1={pad.left} x2={W - pad.right} y1={y} y2={y} stroke="var(--line-hairline)" strokeWidth="1" />
              <text x={pad.left - 10} y={y + 4} textAnchor="end" fill="var(--ink-muted)" fontFamily="var(--font-body)" fontSize="11">
                {(t * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        <line x1={pad.left} x2={W - pad.right} y1={H - pad.bottom} y2={H - pad.bottom} stroke="var(--line-strong)" strokeWidth="1.2" />

        {xTicks.map((k) => {
          const x = logX(k);
          return (
            <g key={k}>
              <line x1={x} x2={x} y1={pad.top} y2={H - pad.bottom} stroke="var(--line-hairline)" strokeDasharray="3 3" strokeWidth="1" />
              <text x={x} y={H - pad.bottom + 18} textAnchor="middle" fill="var(--ink-bone)" fontFamily="var(--font-body)" fontSize="11" fontWeight="600">
                {k}
              </text>
            </g>
          );
        })}

        <text x={pad.left + plotW / 2} y={H - 10} textAnchor="middle" fill="var(--ink-muted)" fontFamily="var(--font-body)" fontSize="10" fontWeight="600" letterSpacing="0.08em">
          {xLabel}
        </text>
        <text transform={`translate(14, ${pad.top + plotH / 2}) rotate(-90)`} textAnchor="middle" fill="var(--ink-muted)" fontFamily="var(--font-body)" fontSize="10" fontWeight="600" letterSpacing="0.08em">
          {yLabel}
        </text>

        {series.map((s) => {
          const valid = s.points.filter((p): p is { x: number; y: number; std?: number | null } => p.y !== null);
          if (valid.length === 0) return null;
          const d = valid.map((p, i) => `${i === 0 ? 'M' : 'L'} ${logX(p.x).toFixed(1)} ${scaleY(p.y).toFixed(1)}`).join(' ');
          const bandTop = valid.map((p) => `${logX(p.x).toFixed(1)},${scaleY(p.y + (p.std || 0)).toFixed(1)}`);
          const bandBot = [...valid].reverse().map((p) => `${logX(p.x).toFixed(1)},${scaleY(p.y - (p.std || 0)).toFixed(1)}`);
          const hasStd = valid.some((p) => (p.std || 0) > 0);
          const dimmed = hovered !== null && hovered.seriesId !== s.id;

          return (
            <g key={s.id} style={{ opacity: dimmed ? 0.25 : 1, transition: 'opacity 0.22s ease' }}>
              {hasStd && valid.length > 1 && <polygon points={`${bandTop.join(' ')} ${bandBot.join(' ')}`} fill={s.color} fillOpacity="0.11" />}
              <path d={d} fill="none" stroke={s.color} strokeWidth={hovered?.seriesId === s.id ? 3 : 2.3} strokeDasharray={s.dashed ? '6 4' : undefined} strokeLinejoin="round" />
              {valid.map((p) => {
                const px = logX(p.x);
                const py = scaleY(p.y);
                const isHot = hovered?.seriesId === s.id && hovered.x === p.x;
                return (
                  <g
                    key={p.x}
                    style={{ cursor: 'pointer' }}
                    onMouseEnter={() => setHovered({ seriesId: s.id, label: s.label, x: p.x, y: p.y, std: p.std, px, py, color: s.color })}
                  >
                    {p.std ? (
                      <line x1={px} x2={px} y1={scaleY(p.y - p.std)} y2={scaleY(p.y + p.std)} stroke={s.color} strokeOpacity="0.6" strokeWidth="1.2" />
                    ) : null}
                    <circle cx={px} cy={py} r={isHot ? 11 : 8} fill={s.color} fillOpacity={isHot ? 0.26 : 0.12} />
                    <circle cx={px} cy={py} r={isHot ? 5.2 : 4.2} fill="var(--bg-graphite)" stroke={s.color} strokeWidth="2.2" />
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>

      {hovered && (
        <div
          className="ps-chart-tooltip"
          style={{
            left: `${(hovered.px / W) * 100}%`,
            top: `${Math.max(6, (hovered.py / H) * 100 - 4)}%`,
          }}
        >
          <span className="ps-ct-swatch" style={{ background: hovered.color }} />
          <div>
            <small>{hovered.label} · K = {hovered.x}</small>
            <strong>
              {(hovered.y * 100).toFixed(1)}%
              {hovered.std ? <em> ± {(hovered.std * 100).toFixed(1)} pp</em> : null}
            </strong>
          </div>
        </div>
      )}
    </div>
  );
}

export function BarComparisonChart({
  groups,
  yMin = 0.4,
  yMax = 1.0,
  height = 290,
}: {
  groups: Array<{
    label: string;
    sublabel?: string;
    bars: Array<{ label: string; value: number | null; std?: number | null; color: string }>;
  }>;
  yMin?: number;
  yMax?: number;
  height?: number;
}) {
  const [hovered, setHovered] = useState<{
    group: string;
    label: string;
    value: number;
    std?: number | null;
    color: string;
    px: number;
    py: number;
  } | null>(null);

  const W = 720;
  const H = height;
  const pad = { top: 24, right: 20, bottom: 56, left: 52 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const scaleY = (v: number) => pad.top + (1 - (Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * plotH;
  const yTicks = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].filter((t) => t >= yMin - 1e-6 && t <= yMax + 1e-6);
  const gW = plotW / Math.max(groups.length, 1);

  return (
    <div className="ps-chart-wrap" onMouseLeave={() => setHovered(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} className="ps-chart-svg" role="img" aria-label="Comparison chart">
        {yTicks.map((t) => {
          const y = scaleY(t);
          return (
            <g key={t}>
              <line x1={pad.left} x2={W - pad.right} y1={y} y2={y} stroke="var(--line-hairline)" strokeWidth="1" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="var(--ink-muted)" fontFamily="var(--font-body)" fontSize="11">
                {(t * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        <line x1={pad.left} x2={W - pad.right} y1={H - pad.bottom} y2={H - pad.bottom} stroke="var(--line-strong)" strokeWidth="1.2" />

        {groups.map((g, gi) => {
          const gx = pad.left + gi * gW;
          const innerW = gW * 0.72;
          const startX = gx + (gW - innerW) / 2;
          const bW = innerW / Math.max(g.bars.length, 1);
          return (
            <g key={g.label}>
              {g.bars.map((b, bi) => {
                if (b.value === null) return null;
                const top = scaleY(b.value);
                const bh = Math.max(2, H - pad.bottom - top);
                const bx = startX + bi * bW + 2;
                const bw = Math.max(5, bW - 4);
                const isSameSeries = hovered?.label === b.label;
                const dimmed = hovered !== null && !isSameSeries;
                return (
                  <g
                    key={b.label}
                    style={{ opacity: dimmed ? 0.32 : 1, transition: 'opacity 0.2s ease', cursor: 'pointer' }}
                    onMouseEnter={() =>
                      setHovered({
                        group: g.label,
                        label: b.label,
                        value: b.value!,
                        std: b.std,
                        color: b.color,
                        px: bx + bw / 2,
                        py: top,
                      })
                    }
                  >
                    <rect x={bx} y={top} width={bw} height={bh} fill={b.color} fillOpacity={isSameSeries ? 1 : 0.9} rx="1" />
                    {b.std ? (
                      <line
                        x1={bx + bw / 2}
                        x2={bx + bw / 2}
                        y1={scaleY(b.value - b.std)}
                        y2={scaleY(b.value + b.std)}
                        stroke="var(--ink-primary)"
                        strokeOpacity="0.7"
                        strokeWidth="1.2"
                      />
                    ) : null}
                  </g>
                );
              })}
              <text x={gx + gW / 2} y={H - pad.bottom + 20} textAnchor="middle" fill="var(--ink-primary)" fontFamily="var(--font-heading)" fontWeight="700" fontSize="13">
                {g.label}
              </text>
              {g.sublabel && (
                <text x={gx + gW / 2} y={H - pad.bottom + 36} textAnchor="middle" fill="var(--ink-dim)" fontFamily="var(--font-body)" fontSize="10">
                  {g.sublabel}
                </text>
              )}
            </g>
          );
        })}
      </svg>

      {hovered && (
        <div
          className="ps-chart-tooltip"
          style={{
            left: `${(hovered.px / W) * 100}%`,
            top: `${Math.max(4, (hovered.py / H) * 100 - 4)}%`,
          }}
        >
          <span className="ps-ct-swatch" style={{ background: hovered.color }} />
          <div>
            <small>{hovered.group} · {hovered.label}</small>
            <strong>
              {(hovered.value * 100).toFixed(1)}%
              {hovered.std ? <em> ± {(hovered.std * 100).toFixed(1)} pp</em> : null}
            </strong>
          </div>
        </div>
      )}
    </div>
  );
}
