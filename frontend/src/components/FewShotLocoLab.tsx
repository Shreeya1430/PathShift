import { useEffect, useMemo, useState } from 'react';
import { BarComparisonChart, LearningCurveChart } from './Charts';

interface LocoAggRow {
  backbone: string;
  backbone_name: string;
  k: number;
  n_train_per_run: number;
  macro_accuracy_mean: number;
  accuracy_std_across_centres: number;
  mean_within_centre_seed_sd: number;
  macro_balanced_accuracy_mean: number;
  macro_auroc_mean: number;
  macro_f1_mean: number | null;
  worst_centre_id: number;
  worst_centre_accuracy: number;
  best_centre_id: number;
  best_centre_accuracy: number;
  centre_gap: number;
  full_loco_mean_accuracy: number | null;
  full_loco_worst_centre_accuracy: number | null;
  gap_to_full_mean_accuracy: number | null;
}

interface LocoCentreRow {
  backbone: string;
  held_out_center: number;
  k: number;
  accuracy_mean: number;
  accuracy_std_seeds: number;
  auroc_mean: number;
  f1_mean: number | null;
  full_loco_accuracy: number | null;
}

interface LocoRun {
  run_id: string;
  backbone: string;
  held_out_center: number;
  k: number;
  seed: number;
  n_train: number;
  n_test: number;
  n_support_patients: number;
  n_support_slides: number;
  n_support_centres: number;
  accuracy: number;
  balanced_accuracy: number;
  auroc: number;
  precision: number | null;
  recall: number;
  specificity: number;
  f1: number | null;
  tp: number;
  tn: number;
  fp: number;
  fn: number;
}

interface LocoStudy {
  protocol: string;
  protocol_label: string;
  verified_runs: number;
  verified_predictions: number;
  all_checks_passed: boolean;
  encoders: string[];
  centres: number[];
  k_values: number[];
  seeds: number[];
  aggregate_summary: LocoAggRow[];
  centre_summary: LocoCentreRow[];
  runs: LocoRun[];
}

const ENC_COLORS: Record<string, string> = {
  phikon: '#722D43',
  densenet121_imagenet: '#496B5D',
  resnet50_imagenet: '#A87943',
};
const ENC_SHORT: Record<string, string> = {
  phikon: 'Phikon',
  densenet121_imagenet: 'DenseNet-121',
  resnet50_imagenet: 'ResNet-50',
};
const KS = [1, 2, 4, 8, 16, 32];
const pct = (v: number | null | undefined) => (v == null || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(1)}%`);

export function FewShotLocoLab({ initialK = 8, initialModel = 0 }: { initialK?: number; initialModel?: number }) {
  const [data, setData] = useState<LocoStudy | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [centreFilter, setCentreFilter] = useState<number>(-1); // -1 = All centres
  const [encoder, setEncoder] = useState<string>(['phikon', 'resnet50_imagenet', 'densenet121_imagenet'][initialModel] || 'phikon');
  const [k, setK] = useState<number>(KS.includes(initialK) ? initialK : 8);
  const [seed, setSeed] = useState<number>(42);

  useEffect(() => {
    fetch('/study/few_shot_loco.json')
      .then((r) => {
        if (!r.ok) throw new Error('Unable to load verified Protocol B study data.');
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  const learningSeries = useMemo(() => {
    if (!data) return [];
    return data.encoders.map((enc) => ({
      id: enc,
      label: ENC_SHORT[enc] || enc,
      color: ENC_COLORS[enc] || '#722D43',
      points: KS.map((kv) => {
        if (centreFilter === -1) {
          const r = data.aggregate_summary.find((x) => x.backbone === enc && x.k === kv);
          return { x: kv, y: r?.macro_accuracy_mean ?? null, std: r?.accuracy_std_across_centres ?? null };
        }
        const c = data.centre_summary.find((x) => x.backbone === enc && x.held_out_center === centreFilter && x.k === kv);
        return { x: kv, y: c?.accuracy_mean ?? null, std: c?.accuracy_std_seeds ?? null };
      }),
    }));
  }, [data, centreFilter]);

  const worstSeries = useMemo(() => {
    if (!data) return [];
    return data.encoders.map((enc) => ({
      id: enc,
      label: ENC_SHORT[enc] || enc,
      color: ENC_COLORS[enc] || '#722D43',
      points: KS.map((kv) => {
        const r = data.aggregate_summary.find((x) => x.backbone === enc && x.k === kv);
        return { x: kv, y: r?.worst_centre_accuracy ?? null };
      }),
    }));
  }, [data]);

  const seedSeries = useMemo(() => {
    if (!data) return [];
    const cols: Record<number, string> = { 42: '#722D43', 123: '#496B5D', 2024: '#A87943' };
    return data.seeds.map((s) => ({
      id: `seed-${s}`,
      label: `Seed ${s}`,
      color: cols[s] || '#722D43',
      dashed: s === 123,
      points: KS.map((kv) => {
        const pool = data.runs.filter(
          (r) => r.backbone === encoder && r.k === kv && r.seed === s && (centreFilter === -1 || r.held_out_center === centreFilter)
        );
        const mean = pool.length ? pool.reduce((a, b) => a + b.accuracy, 0) / pool.length : null;
        return { x: kv, y: mean };
      }),
    }));
  }, [data, encoder, centreFilter]);

  const gapGroups = useMemo(() => {
    if (!data) return [];
    return KS.map((kv) => ({
      label: `K=${kv}`,
      sublabel: `${2 * kv} patches`,
      bars: data.encoders.map((enc) => {
        const r = data.aggregate_summary.find((x) => x.backbone === enc && x.k === kv);
        return { label: ENC_SHORT[enc] || enc, value: r?.centre_gap ?? null, color: ENC_COLORS[enc] || '#722D43' };
      }),
    }));
  }, [data]);

  const effGroups = useMemo(() => {
    if (!data) return [];
    return data.encoders.map((enc) => {
      const k8 = data.aggregate_summary.find((x) => x.backbone === enc && x.k === 8);
      const k32 = data.aggregate_summary.find((x) => x.backbone === enc && x.k === 32);
      return {
        label: ENC_SHORT[enc] || enc,
        sublabel: 'Raw linear LOCO',
        bars: [
          { label: 'K=8 (16 patches)', value: k8?.macro_accuracy_mean ?? null, color: '#E6B7C4' },
          { label: 'K=32 (64 patches)', value: k32?.macro_accuracy_mean ?? null, color: '#93435C' },
          { label: 'Full train (960)', value: k32?.full_loco_mean_accuracy ?? null, color: '#496B5D' },
        ],
      };
    });
  }, [data]);

  if (error) return <p className="callout-gated">{error}</p>;
  if (!data) return <p>Loading verified five-centre LOCO few-shot results…</p>;

  const cmCentre = centreFilter === -1 ? 1 : centreFilter;
  const cmRun = data.runs.find((r) => r.backbone === encoder && r.held_out_center === cmCentre && r.k === k && r.seed === seed);
  const activeAgg = data.aggregate_summary.find((x) => x.backbone === encoder && x.k === k);

  return (
    <div className="fsl-wrap">
      <div className="fsl-provenance">
        <strong>Verified Protocol B</strong> · {data.verified_runs} runs · {data.verified_predictions.toLocaleString()} held-out predictions · Zero leakage · Scaler fitted on 2K support only · Patch level (not slide level)
      </div>

      {/* Shared interactive filters */}
      <div className="fsl-controls">
        <div>
          <span className="fsl-ctrl-label">Held-out hospital</span>
          <div className="pill-row">
            <button type="button" aria-pressed={centreFilter === -1} onClick={() => setCentreFilter(-1)}>All centres</button>
            {data.centres.map((c) => (
              <button key={c} type="button" aria-pressed={centreFilter === c} onClick={() => setCentreFilter(c)}>C{c}</button>
            ))}
          </div>
        </div>
        <div>
          <span className="fsl-ctrl-label">Encoder</span>
          <div className="pill-row">
            {data.encoders.map((enc) => (
              <button key={enc} type="button" aria-pressed={encoder === enc} onClick={() => setEncoder(enc)}>{ENC_SHORT[enc] || enc}</button>
            ))}
          </div>
        </div>
        <div>
          <span className="fsl-ctrl-label">Budget K / class</span>
          <div className="pill-row">
            {KS.map((kv) => (
              <button key={kv} type="button" aria-pressed={k === kv} onClick={() => setK(kv)}>{kv}</button>
            ))}
          </div>
        </div>
      </div>

      {/* Headline readout strip */}
      {activeAgg && (
        <div className="fsl-kpis">
          <div><small>{ENC_SHORT[encoder]} · K={k} ({2 * k} total)</small><strong>{pct(activeAgg.macro_accuracy_mean)}</strong><span>Macro acc across 5 centres</span></div>
          <div><small>Continuous ranking</small><strong>{activeAgg.macro_auroc_mean.toFixed(3)}</strong><span>Macro AUROC</span></div>
          <div><small>Hardest hospital</small><strong>{pct(activeAgg.worst_centre_accuracy)}</strong><span>Centre {activeAgg.worst_centre_id}</span></div>
          <div><small>Best-to-worst gap</small><strong>{(activeAgg.centre_gap * 100).toFixed(1)} pp</strong><span>Seed SD: {(activeAgg.mean_within_centre_seed_sd * 100).toFixed(1)} pp</span></div>
        </div>
      )}

      {/* A. Five-centre learning curve */}
      <section className="fsl-card">
        <div className="fsl-card-head">
          <div>
            <small>A / Learning curves</small>
            <h3>{centreFilter === -1 ? 'Macro accuracy across all five held-out centres' : `Held-out Centre ${centreFilter} learning curve`}</h3>
          </div>
          <div className="fsl-legend">
            {data.encoders.map((enc) => (
              <span key={enc}><i style={{ background: ENC_COLORS[enc] }} />{ENC_SHORT[enc]}</span>
            ))}
          </div>
        </div>
        <LearningCurveChart
          series={learningSeries}
          xTicks={KS}
          xLabel="LABELLED PATCHES PER CLASS (K)"
          yLabel={centreFilter === -1 ? 'MACRO ACCURACY (±1 SD CENTRES)' : `CENTRE ${centreFilter} ACCURACY (±1 SD SEEDS)`}
          yMin={0.4}
          yMax={1.0}
          height={310}
        />
      </section>

      {/* B. Hospital performance heatmap */}
      <section className="fsl-card">
        <div className="fsl-card-head">
          <div>
            <small>B / Hospital × budget matrix</small>
            <h3>{ENC_SHORT[encoder]} held-out accuracy across 5 centres</h3>
          </div>
          <small>Click any cell to inspect its confusion matrix below</small>
        </div>
        <div className="fsl-heatmap">
          <div className="fsl-hm-head">
            <span />
            {KS.map((kv) => <span key={kv}>K={kv}</span>)}
          </div>
          {data.centres.map((c) => (
            <div className="fsl-hm-row" key={c}>
              <strong>Centre {c}</strong>
              {KS.map((kv) => {
                const cell = data.centre_summary.find((x) => x.backbone === encoder && x.held_out_center === c && x.k === kv);
                const val = cell?.accuracy_mean ?? 0;
                const norm = Math.max(0, Math.min(1, (val - 0.4) / 0.6));
                const active = cmCentre === c && k === kv;
                return (
                  <button
                    key={kv}
                    type="button"
                    className={active ? 'is-selected' : ''}
                    style={{
                      background: `rgba(114, 45, 67, ${(0.08 + norm * 0.84).toFixed(2)})`,
                      color: norm >= 0.58 ? '#F8F5EF' : '#1B1718',
                    }}
                    title={`Centre ${c} · K=${kv}: ${pct(val)} (AUROC ${cell?.auroc_mean.toFixed(3)})`}
                    onClick={() => { setCentreFilter(c); setK(kv); }}
                  >
                    {(val * 100).toFixed(1)}%
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      </section>

      {/* C + D side by side */}
      <div className="fsl-grid-2">
        <section className="fsl-card">
          <small>C / Robustness</small>
          <h3>Worst-centre accuracy</h3>
          <LearningCurveChart series={worstSeries} xTicks={KS} xLabel="K / CLASS" yLabel="WORST-CENTRE ACC" yMin={0.35} yMax={1.0} height={260} />
        </section>

        <section className="fsl-card">
          <small>D / Sampling sensitivity</small>
          <h3>{ENC_SHORT[encoder]} across 3 random seeds</h3>
          <LearningCurveChart series={seedSeries} xTicks={KS} xLabel="K / CLASS" yLabel="ACCURACY" yMin={0.35} yMax={1.0} height={260} />
        </section>
      </div>

      {/* E + F side by side */}
      <div className="fsl-grid-2">
        <section className="fsl-card">
          <small>E / Data efficiency</small>
          <h3>Few-shot vs full training (960 patches)</h3>
          <BarComparisonChart groups={effGroups} yMin={0.5} yMax={1.0} height={260} />
          <div className="fsl-legend" style={{ marginTop: '0.6rem' }}>
            <span><i style={{ background: '#E6B7C4' }} />K=8</span>
            <span><i style={{ background: '#93435C' }} />K=32</span>
            <span><i style={{ background: '#496B5D' }} />Full LOCO</span>
          </div>
        </section>

        <section className="fsl-card">
          <small>F / Domain generalisation gap</small>
          <h3>Best minus worst hospital (lower = more uniform)</h3>
          <BarComparisonChart groups={gapGroups} yMin={0.0} yMax={0.25} height={260} />
        </section>
      </div>

      {/* G. Interactive Confusion Matrix Explorer */}
      {cmRun && (
        <section className="fsl-card">
          <div className="fsl-card-head">
            <div>
              <small>G / Exact prediction audit</small>
              <h3>Confusion matrix — {ENC_SHORT[encoder]} · Centre {cmCentre} · K={k} · Seed {seed}</h3>
            </div>
            <div className="pill-row">
              {data.seeds.map((s) => (
                <button key={s} type="button" aria-pressed={seed === s} onClick={() => setSeed(s)}>Seed {s}</button>
              ))}
            </div>
          </div>
          <div className="fsl-cm-layout">
            <div className="confusion">
              <div>{cmRun.tn}<small>True negative</small></div>
              <div>{cmRun.fp}<small>False positive</small></div>
              <div>{cmRun.fn}<small>False negative</small></div>
              <div>{cmRun.tp}<small>True positive</small></div>
            </div>
            <div className="fsl-cm-meta">
              <p><strong>Run ID:</strong> <code>{cmRun.run_id}</code></p>
              <p><strong>Accuracy:</strong> {pct(cmRun.accuracy)} · <strong>Balanced:</strong> {pct(cmRun.balanced_accuracy)} · <strong>AUROC:</strong> {cmRun.auroc.toFixed(4)}</p>
              <p><strong>Precision:</strong> {pct(cmRun.precision)} · <strong>Recall:</strong> {pct(cmRun.recall)} · <strong>Specificity:</strong> {pct(cmRun.specificity)} · <strong>F1:</strong> {pct(cmRun.f1)}</p>
              <p><strong>Support coverage:</strong> {cmRun.n_train} patches from {cmRun.n_support_patients} patients, {cmRun.n_support_slides} slides, {cmRun.n_support_centres}/4 source centres.</p>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
