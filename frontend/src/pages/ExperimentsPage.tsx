import {Ledger} from '../components/Ledger'
import { useEffect, useState } from 'react';
import { BarComparisonChart } from '../components/Charts';
import { AblationRow, api, fmtNum, fmtPct, ModelInfo, STRATEGY_LABELS } from '../lib/api';

const STRATEGY_COLORS: Record<string, string> = {
  raw_linear: '#a69887',
  macenko_linear: '#c83e58',
  reinhard_linear: '#d4af6a',
  stain_aug_linear: '#e07a52',
  raw_adapter: '#d95d74',
  stain_aug_adapter: '#9aa86b',
};

export function ExperimentsPage() {
  const [rows, setRows] = useState<AblationRow[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [metric, setMetric] = useState<'test_accuracy' | 'test_auroc'>('test_accuracy');
  const [bbFilter, setBbFilter] = useState<string>('all');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([api.ablations(), api.models().catch(()=>({models:[]}))])
      .then(([ab, md]) => {
        setRows(ab.results);
        setModels(md.models);
      })
      .catch(()=>setRows([]))
      .finally(() => setLoading(false));
  }, []);

  const backbones = Array.from(new Set(rows.map((r) => r.backbone)));
  const shown = bbFilter === 'all' ? rows : rows.filter((r) => r.backbone === bbFilter);

  const groups = backbones
    .filter((bb) => bbFilter === 'all' || bb === bbFilter)
    .map((bb) => {
      const bbRows = rows.filter((r) => r.backbone === bb);
      return {
        label: bbRows[0]?.backbone_name || bb,
        sublabel: 'OOD Test Centre 2',
        bars: bbRows.map((r) => ({
          label: STRATEGY_LABELS[r.strategy_id] || r.strategy_id,
          value: r[metric].mean,
          std: r[metric].std,
          color: STRATEGY_COLORS[r.strategy_id] || '#d5c8b8',
        })),
      };
    });

  const gatedModels = models.filter((m) => m.gated);

  return (
    <div className="page-shell">
      <div className="page-header">
        <div className="container">
          <div className="eyebrow">Systematic Strategy Comparison</div>
          <h1 className="page-title">Experiment Comparison</h1>
          <p className="page-lead">
            Inspect saved pilot runs. Match a test centre, protocol, seed and budget before comparing models or strategies.
          </p>
        </div>
      </div>

      <div className="container"><Ledger/></div>{loading && <div className="loading-bar" />}

      <section className="section-block">
        <div className="container">
          {gatedModels.length > 0 && (
            <div className="callout-gated" style={{ marginBottom: '1.8rem' }}>
              <strong>Target Gated Models Awaiting Institutional HF_TOKEN:</strong>{' '}
              {gatedModels.map((m) => `${m.name} (${m.hf_repo})`).join(' · ')}. Official loaders are implemented and
              ready; see <span className="mono">/docs</span> for exact setup commands.
            </div>
          )}

          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: '1rem', marginBottom: '1.6rem' }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem' }}>
              <button type="button" className={`btn ${bbFilter === 'all' ? 'btn-active' : ''}`} style={{ padding: '0.5rem 0.78rem', fontSize: '0.63rem' }} onClick={() => setBbFilter('all')}>
                All Executed Backbones
              </button>
              {backbones.map((bb) => (
                <button key={bb} type="button" className={`btn ${bbFilter === bb ? 'btn-active' : ''}`} style={{ padding: '0.5rem 0.78rem', fontSize: '0.63rem' }} onClick={() => setBbFilter(bb)}>
                  {rows.find((r) => r.backbone === bb)?.backbone_name}
                </button>
              ))}
            </div>
            <div style={{ display: 'flex', gap: '0.4rem' }}>
              <button type="button" className={`btn ${metric === 'test_accuracy' ? 'btn-active' : ''}`} style={{ padding: '0.5rem 0.78rem', fontSize: '0.63rem' }} onClick={() => setMetric('test_accuracy')}>
                Accuracy
              </button>
              <button type="button" className={`btn ${metric === 'test_auroc' ? 'btn-active' : ''}`} style={{ padding: '0.5rem 0.78rem', fontSize: '0.63rem' }} onClick={() => setMetric('test_auroc')}>
                AUROC
              </button>
            </div>
          </div>

          <div className="panel" style={{ marginBottom: '2rem' }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1rem', marginBottom: '1rem' }}>
              {Object.entries(STRATEGY_COLORS).map(([sid, col]) => (
                <div key={sid} className="mono" style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.65rem', color: 'var(--ink-bone)' }}>
                  <span style={{ width: '10px', height: '10px', background: col, display: 'inline-block' }} />
                  {STRATEGY_LABELS[sid] || sid}
                </div>
              ))}
            </div>
            <BarComparisonChart groups={groups} yMin={0.4} yMax={1.0} height={320} />
          </div>

          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Backbone</th>
                  <th>Strategy</th>
                  <th className="num">Params</th>
                  <th className="num">Val C1 Acc</th>
                  <th className="num">Test C2 Acc</th>
                  <th className="num">Test C2 AUROC</th>
                  <th className="num">F1</th>
                  <th className="num">ECE</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((r) => (
                  <tr key={`${r.backbone}-${r.strategy_id}`}>
                    <td style={{ color: 'var(--ink-primary)' }}>{r.backbone_name}</td>
                    <td>
                      <span className="mono" style={{ fontSize: '0.72rem' }}>{STRATEGY_LABELS[r.strategy_id] || r.strategy_id}</span>
                    </td>
                    <td className="num" style={{ color: 'var(--ink-dim)' }}>{r.trainable_params.toLocaleString()}</td>
                    <td className="num">{fmtPct(r.val_accuracy.mean)}</td>
                    <td className="num" style={{ color: 'var(--accent-gold)' }}>
                      {fmtPct(r.test_accuracy.mean)} ± {fmtPct(r.test_accuracy.std)}
                    </td>
                    <td className="num" style={{ color: 'var(--accent-coral)' }}>
                      {fmtNum(r.test_auroc.mean)} ± {fmtNum(r.test_auroc.std)}
                    </td>
                    <td className="num">{fmtNum(r.test_f1.mean)}</td>
                    <td className="num">{fmtNum(r.test_ece.mean)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
