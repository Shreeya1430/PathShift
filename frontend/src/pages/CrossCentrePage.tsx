import {Orbit} from '../components/Observatory'
import {useStudy,names} from '../lib/study'
import { useEffect, useState } from 'react';
import { BarComparisonChart } from '../components/Charts';
import { api, BACKBONE_COLORS, fmtNum, fmtPct, LocoRow, STRATEGY_LABELS } from '../lib/api';

export function CrossCentrePage() {
  const {study,waiting}=useStudy(),[bb,pick]=useState(0),[c,centre]=useState(2)
  const [rows, setRows] = useState<LocoRow[]>([]);
  const [strategy, setStrategy] = useState<string>('raw_linear');
  const [metric, setMetric] = useState<'accuracy' | 'auroc'>('accuracy');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .loco()
      .then((res) => setRows(res.results))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  const strategies = Array.from(new Set(rows.map((r) => r.strategy_id)));
  const filtered = rows.filter((r) => r.strategy_id === strategy);

  const chartGroups = [0, 1, 2, 3, 4].map((c) => ({
    label: `Centre ${c}`,
    sublabel: 'Held out',
    bars: filtered.map((r) => ({
      label: r.backbone_name,
      value: r.per_centre[String(c)]?.[metric]?.mean ?? null,
      std: r.per_centre[String(c)]?.[metric]?.std ?? null,
      color: BACKBONE_COLORS[r.backbone] || '#d5c8b8',
    })),
  }));

  return (
    <div className="page-shell">
      <div className="page-header">
        <div className="container">
          <div className="eyebrow">Leave-One-Centre-Out · 5 Hospitals × 3 Seeds</div>
          <h1 className="page-title">Cross-Centre Analysis</h1>
          <p className="page-lead">
            Each medical centre is held out completely during training and normalisation. Inspect per-centre Accuracy,
            AUROC, worst-centre floor, and cross-centre gaps.
          </p>
        </div>
      </div>

      <div className="container"><div className="choices">{names.map((n,i)=><button key={n} aria-pressed={i===bb} onClick={()=>pick(i)}>{n}</button>)}</div>{study?<Orbit d={study} bb={bb} c={c} select={centre} method={study.runs.some(x=>x.protocol==='LOCO'&&x.strategy===strategy)?strategy:'raw_linear'}/>:waiting}</div>
      {loading && <div className="loading-bar" />}
      {error && (
        <div className="container" style={{ paddingBlock: '2rem' }}>
          <div className="callout-gated">{error}</div>
        </div>
      )}

      {!loading && rows.length > 0 && (
        <section className="section-block">
          <div className="container">
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1rem', justifyContent: 'space-between', alignItems: 'center', marginBottom: '2rem' }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem' }}>
                {strategies.map((sid) => (
                  <button
                    key={sid}
                    type="button"
                    className={`btn ${strategy === sid ? 'btn-active' : ''}`}
                    style={{ padding: '0.52rem 0.8rem', fontSize: '0.64rem' }}
                    onClick={() => setStrategy(sid)}
                  >
                    {STRATEGY_LABELS[sid] || sid}
                  </button>
                ))}
              </div>
              <div style={{ display: 'flex', gap: '0.4rem' }}>
                {(['accuracy', 'auroc'] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`btn ${metric === m ? 'btn-active' : ''}`}
                    style={{ padding: '0.52rem 0.8rem', fontSize: '0.64rem' }}
                    onClick={() => setMetric(m)}
                  >
                    {m.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>

            <div className="panel" style={{ marginBottom: '2rem' }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1.2rem', marginBottom: '1rem' }}>
                {filtered.map((r) => (
                  <div key={r.backbone} className="mono" style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem', fontSize: '0.68rem', color: 'var(--ink-bone)' }}>
                    <span style={{ width: '10px', height: '10px', background: BACKBONE_COLORS[r.backbone] || '#d5c8b8', display: 'inline-block' }} />
                    {r.backbone_name}
                  </div>
                ))}
              </div>
              <BarComparisonChart groups={chartGroups} yMin={0.4} yMax={1.0} height={310} />
            </div>

            <h2 className="serif" style={{ fontSize: '2rem', margin: '0 0 1rem' }}>
              Complete 5-Centre LOCO Performance Matrix ({STRATEGY_LABELS[strategy] || strategy})
            </h2>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Backbone</th>
                    <th className="num">C0</th>
                    <th className="num">C1</th>
                    <th className="num">C2</th>
                    <th className="num">C3</th>
                    <th className="num">C4</th>
                    <th className="num">Mean</th>
                    <th className="num">Worst-Centre</th>
                    <th className="num">Gap</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((r) => (
                    <tr key={r.backbone}>
                      <td style={{ color: 'var(--ink-primary)', fontWeight: 500 }}>{r.backbone_name}</td>
                      {[0, 1, 2, 3, 4].map((c) => {
                        const cell = r.per_centre[String(c)]?.[metric];
                        const isWorst = r.worst_centre_id === c;
                        return (
                          <td
                            key={c}
                            className="num"
                            style={{
                              color: isWorst ? 'var(--accent-rose)' : 'var(--ink-bone)',
                              fontWeight: isWorst ? 600 : 400,
                            }}
                          >
                            {metric === 'accuracy' ? fmtPct(cell?.mean) : fmtNum(cell?.mean)}
                          </td>
                        );
                      })}
                      <td className="num" style={{ color: 'var(--accent-gold)' }}>
                        {metric === 'accuracy' ? fmtPct(r.mean_accuracy) : fmtNum(r.mean_auroc)}
                      </td>
                      <td className="num" style={{ color: 'var(--accent-coral)' }}>
                        {fmtPct(r.worst_centre_accuracy.mean)} <span style={{ color: 'var(--ink-dim)', fontSize: '0.68rem' }}>(C{r.worst_centre_id})</span>
                      </td>
                      <td className="num">{fmtPct(r.centre_gap)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
