import {Ledger} from '../components/Ledger'
import {ContextBridge} from '../components/ContextBridge'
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
    <div className="container sheet">
      <span className="kicker">Systematic strategy comparison · Matched runs</span>
      <h1 className="page-title">
        Experiment <em>comparison.</em>
      </h1>
      <p className="page-lead">
        Match protocol, held-out centre, seed, and budget before comparing encoders or stain strategies.
      </p>

      <Ledger />
      {loading && <div className="loading-bar" />}

      <section style={{ marginTop: '2.8rem' }}>
        {gatedModels.length > 0 && (
          <p className="callout-honest" style={{ marginBottom: '1.8rem' }}>
            <strong>Local gated checkpoints verified:</strong> CONCH (512-d) raw pilot evaluation is completed under{' '}
            <code>artifacts/protocol_v2/runs/20261228_052429_0892c606/results</code> (92.9% OOD C2 raw linear, 92.7% LOCO mean with adapter).
            UNI (1024-d) weights are verified locally in <code>.gated/UNI</code> and pending full extraction.
          </p>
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
      </section>

      <ContextBridge
        eyebrow="After comparing runs"
        title="Inspect ROC curves, failure modes, and interpreted pilot findings"
        description="Jump straight into per-patch confusion matrices or configure a new reproducible run."
        actions={[
          { to: '/results', label: 'Open Results Observatory', primary: true },
          { to: '/studio', label: 'Configure a run in Studio' },
          { to: '/insights', label: 'Read Findings' },
        ]}
      />
    </div>
  );
}
