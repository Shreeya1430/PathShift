/**
 * Publication-grade responsive SVG charts styled for PathShift (Times New Roman / Aptos,
 * Histological Crimson / Antique Brass / Warm Charcoal — zero blue).
 */
import React from 'react';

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
  const W = 720;
  const H = height;
  const pad = { top: 24, right: 26, bottom: 50, left: 56 };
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
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label={yLabel}>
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

      <text x={pad.left + plotW / 2} y={H - 8} textAnchor="middle" fill="var(--ink-muted)" fontFamily="var(--font-body)" fontSize="10" fontWeight="700" letterSpacing="0.08em">
        {xLabel}
      </text>
      <text transform={`translate(14, ${pad.top + plotH / 2}) rotate(-90)`} textAnchor="middle" fill="var(--ink-muted)" fontFamily="var(--font-body)" fontSize="10" fontWeight="700" letterSpacing="0.08em">
        {yLabel}
      </text>

      {series.map((s) => {
        const valid = s.points.filter((p): p is { x: number; y: number; std?: number | null } => p.y !== null);
        if (valid.length === 0) return null;
        const d = valid.map((p, i) => `${i === 0 ? 'M' : 'L'} ${logX(p.x).toFixed(1)} ${scaleY(p.y).toFixed(1)}`).join(' ');
        const bandTop = valid.map((p) => `${logX(p.x).toFixed(1)},${scaleY(p.y + (p.std || 0)).toFixed(1)}`);
        const bandBot = [...valid].reverse().map((p) => `${logX(p.x).toFixed(1)},${scaleY(p.y - (p.std || 0)).toFixed(1)}`);
        const hasStd = valid.some((p) => (p.std || 0) > 0);

        return (
          <g key={s.id}>
            {hasStd && valid.length > 1 && <polygon points={`${bandTop.join(' ')} ${bandBot.join(' ')}`} fill={s.color} fillOpacity="0.11" />}
            <path d={d} fill="none" stroke={s.color} strokeWidth="2.4" strokeDasharray={s.dashed ? '6 4' : undefined} strokeLinejoin="round" />
            {valid.map((p) => (
              <g key={p.x}>
                {p.std ? (
                  <line x1={logX(p.x)} x2={logX(p.x)} y1={scaleY(p.y - p.std)} y2={scaleY(p.y + p.std)} stroke={s.color} strokeOpacity="0.6" strokeWidth="1.2" />
                ) : null}
                <circle cx={logX(p.x)} cy={scaleY(p.y)} r="8" fill={s.color} fillOpacity="0.16" />
                <circle cx={logX(p.x)} cy={scaleY(p.y)} r="4.5" fill="var(--bg-graphite)" stroke={s.color} strokeWidth="2.2">
                  <title>
                    {s.label} · K={p.x}: {(p.y * 100).toFixed(1)}%{p.std ? ` ± ${(p.std * 100).toFixed(1)}%` : ''}
                  </title>
                </circle>
              </g>
            ))}
          </g>
        );
      })}
    </svg>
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
  const W = 720;
  const H = height;
  const pad = { top: 24, right: 20, bottom: 56, left: 52 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const scaleY = (v: number) => pad.top + (1 - (Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * plotH;
  const yTicks = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].filter((t) => t >= yMin - 1e-6 && t <= yMax + 1e-6);

  const gW = plotW / Math.max(groups.length, 1);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="Comparison chart">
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
              return (
                <g key={b.label}>
                  <rect x={bx} y={top} width={bw} height={bh} fill={b.color} fillOpacity="0.92" rx="1">
                    <title>
                      {g.label} · {b.label}: {(b.value * 100).toFixed(1)}%{b.std ? ` ± ${(b.std * 100).toFixed(1)}%` : ''}
                    </title>
                  </rect>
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
  );
}
