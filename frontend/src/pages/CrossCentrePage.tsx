import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Orbit } from '../components/Observatory';
import { ContextBridge } from '../components/ContextBridge';
import { saveExploreState } from '../lib/navigation';
import { names, useStudy } from '../lib/study';
import { BarComparisonChart } from '../components/Charts';
import { api, BACKBONE_COLORS, fmtNum, fmtPct, LocoRow, STRATEGY_LABELS } from '../lib/api';

export function CrossCentrePage() {
  const { study, waiting } = useStudy();
  const [params, setParams] = useSearchParams();
  const initialCenter = (() => {
    const raw = Number(params.get('center'));
    return Number.isInteger(raw) && raw >= 0 && raw <= 4 ? raw : 2;
  })();
  const [bb, pick] = useState(0);
  const [c, centre] = useState(initialCenter);
  const [rows, setRows] = useState<LocoRow[]>([]);
  const [strategy, setStrategy] = useState<string>('raw_linear');
  const [metric, setMetric] = useState<'accuracy' | 'auroc'>('accuracy');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const selectCentre = (next: number) => {
    centre(next);
    saveExploreState({ center: next });
    const nextParams = new URLSearchParams(params);
    nextParams.set('center', String(next));
    setParams(nextParams, { replace: true });
  };

  useEffect(() => {
    api
      .loco()
      .then((res) => setRows(res.results))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  const strategies = Array.from(new Set(rows.map((r) => r.strategy_id)));
  const filtered = rows.filter((r) => r.strategy_id === strategy);

  const chartGroups = [0, 1, 2, 3, 4].map((ci) => ({
    label: `Centre ${ci}`,
    sublabel: 'Held out',
    bars: filtered.map((r) => ({
      label: r.backbone_name,
      value: r.per_centre[String(ci)]?.[metric]?.mean ?? null,
      std: r.per_centre[String(ci)]?.[metric]?.std ?? null,
      color: BACKBONE_COLORS[r.backbone] || '#642538',
    })),
  }));

  return (
    <div className="container sheet">
      <span className="kicker">Leave-one-centre-out · Five hospitals × three seeds</span>
      <h1 className="page-title">
        Cross-centre <em>analysis.</em>
      </h1>
      <p className="page-lead">
        Select any hospital below to pull it into the held-out evaluation position while the remaining four centres
        reorganise into training. Stain, scanner, and case mix can all vary by site.
      </p>

      <div className="pill-row" style={{ marginTop: '1.6rem' }}>
        {names.map((n, i) => (
          <button key={n} type="button" aria-pressed={i === bb} onClick={() => pick(i)}>
            {n}
          </button>
        ))}
      </div>

      {study ? (
        <Orbit
          d={study}
          bb={bb}
          c={c}
          select={selectCentre}
          method={study.runs.some((x) => x.protocol === 'LOCO' && x.strategy === strategy) ? strategy : 'raw_linear'}
        />
      ) : (
        waiting
      )}

      {loading && <div className="loading-bar" />}
      {error && <p className="callout-gated">{error}</p>}

      {!loading && rows.length > 0 && (
        <section style={{ marginTop: '3rem' }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1rem', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.6rem' }}>
            <div className="pill-row">
              {strategies.map((sid) => (
                <button key={sid} type="button" aria-pressed={strategy === sid} onClick={() => setStrategy(sid)}>
                  {STRATEGY_LABELS[sid] || sid}
                </button>
              ))}
            </div>
            <div className="pill-row">
              {(['accuracy', 'auroc'] as const).map((m) => (
                <button key={m} type="button" aria-pressed={metric === m} onClick={() => setMetric(m)}>
                  {m.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <div style={{ padding: '1.4rem', background: '#fffaf2', border: '1px solid var(--rule)', marginBottom: '2.2rem' }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1.1rem', marginBottom: '0.85rem', fontSize: '0.78rem' }}>
              {filtered.map((r) => (
                <span key={r.backbone} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
                  <i style={{ width: '10px', height: '10px', background: BACKBONE_COLORS[r.backbone] || '#642538', display: 'inline-block' }} />
                  {r.backbone_name}
                </span>
              ))}
            </div>
            <BarComparisonChart groups={chartGroups} yMin={0.4} yMax={1.0} height={310} />
          </div>

          <h2 style={{ fontSize: 'clamp(1.8rem, 3vw, 2.5rem)', fontWeight: 400, margin: '0 0 1rem' }}>
            Five-centre LOCO matrix ({STRATEGY_LABELS[strategy] || strategy})
          </h2>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Backbone</th>
                  <th>C0</th><th>C1</th><th>C2</th><th>C3</th><th>C4</th>
                  <th>Mean</th><th>Worst centre</th><th>Gap</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((r) => (
                  <tr key={r.backbone}>
                    <td style={{ fontWeight: 700 }}>{r.backbone_name}</td>
                    {[0, 1, 2, 3, 4].map((ci) => {
                      const cell = r.per_centre[String(ci)]?.[metric];
                      const isWorst = r.worst_centre_id === ci;
                      return (
                        <td key={ci} style={{ color: isWorst ? '#8e2239' : 'inherit', fontWeight: isWorst ? 700 : 400 }}>
                          {metric === 'accuracy' ? fmtPct(cell?.mean) : fmtNum(cell?.mean)}
                        </td>
                      );
                    })}
                    <td style={{ fontWeight: 700 }}>{metric === 'accuracy' ? fmtPct(r.mean_accuracy) : fmtNum(r.mean_auroc)}</td>
                    <td style={{ color: '#8e2239' }}>{fmtPct(r.worst_centre_accuracy.mean)} (C{r.worst_centre_id})</td>
                    <td>{fmtPct(r.centre_gap)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <ContextBridge
        eyebrow={`Held-out hospital C${c}`}
        title={`Inspect tissue specimens and failure patterns for Centre ${c}`}
        description="See what images from this hospital actually look like or continue straight into the pilot discoveries and few-shot curves."
        actions={[
          { to: `/dataset?center=${c}`, label: `Browse Centre ${c} specimens`, primary: true },
          { to: '/insights', label: 'Open Findings' },
          { to: '/few-shot', label: 'Explore Few-shot Learning' },
        ]}
      />
    </div>
  );
}
