import {Preview} from '../components/Workbench'
import {ContextBridge} from '../components/ContextBridge'
import {AmbientField} from '../components/AmbientField'
import {useEffect, useState } from 'react';
import { Play, Terminal } from 'lucide-react';
import { api, fmtNum, fmtPct, ModelInfo } from '../lib/api';

export function StudioPage() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [configs, setConfigs] = useState<any[]>([]);
  const [jobs, setJobs] = useState<any[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<any>(null);

  const [backbone, setBackbone] = useState('phikon');
  const [head, setHead] = useState<'linear_probe' | 'adapter'>('linear_probe');
  const [stain, setStain] = useState<'raw' | 'macenko_norm' | 'reinhard_norm'>('raw');
  const [useAug, setUseAug] = useState(false);
  const [splitMode, setSplitMode] = useState<'official' | 'loco'>('official');
  const [targetCenter, setTargetCenter] = useState(2);
  const [fewShotK, setFewShotK] = useState<string>('');
  const [seed, setSeed] = useState(42);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshJobs = () => {
    api.experimentJobs().then((res) => {
      setJobs(res.jobs);
      if (!activeJobId && res.jobs.length > 0) setActiveJobId(res.jobs[0].exp_id);
    }).catch(()=>setError('Local experiment API unavailable.'));
  };

  useEffect(() => {
    api.models().then((r) => setModels(r.models)).catch(()=>setError('Connect the local API to train.'));
    api.experimentConfigs().then((r) => setConfigs(r.configs)).catch(()=>setConfigs([]));
    refreshJobs();
  }, []);

  // Poll active job until completed/failed
  useEffect(() => {
    if (!activeJobId) return;
    let cancelled = false;
    const poll = () => {
      api
        .experimentJob(activeJobId)
        .then((j) => {
          if (cancelled) return;
          setActiveJob(j);
          if (j.status === 'queued' || j.status === 'running') {
            setTimeout(poll, 1100);
          } else {
            refreshJobs();
          }
        })
        .catch(() => {});
    };
    poll();
    return () => {
      cancelled = true;
    };
  }, [activeJobId]);

  const applyPreset = (cfg: any) => {
    setBackbone(cfg.backbone || 'phikon');
    setHead(cfg.head === 'adapter' ? 'adapter' : 'linear_probe');
    setStain(cfg.stain_strategy || 'raw');
    setUseAug(Boolean(cfg.use_stain_aug));
    setSplitMode(cfg.split_mode === 'loco' ? 'loco' : 'official');
    setTargetCenter(Number(cfg.target_center ?? 2));
    setFewShotK(cfg.few_shot_k ? String(cfg.few_shot_k) : '');
    setSeed(Number(cfg.seed ?? 42));
  };

  const launch = async () => {
    setError(null);
    setSubmitting(true);
    try {
      const res = await api.runExperiment({
        backbone,
        head,
        stain_strategy: stain,
        use_stain_aug: useAug,
        split_mode: splitMode,
        target_center: targetCenter,
        few_shot_k: fewShotK ? Number(fewShotK) : null,
        seed,
      });
      setActiveJobId(res.exp_id);
      refreshJobs();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="page-shell">
      <div className="page-header ps-shader-section">
        <AmbientField intensity={0.58} />
        <div className="container ps-shader-content">
          <div className="eyebrow">Real Async Experiment Runner &amp; Registry</div>
          <h1 className="page-title">Experiment Studio</h1>
          <p className="page-lead">
            Configure and execute genuine leak-verified PyTorch/scikit-learn experiments against cached WILDS-Camelyon17
            embeddings. Every run saves its JSON record, logs, confusion matrix, and exact reproducible CLI command.
          </p>
        </div>
      </div>

      <section className="section-block">
        <div className="container">
          {/* YAML Config Presets */}
          {configs.length > 0 && (
            <div style={{ marginBottom: '1.5rem' }}>
              <div className="mono" style={{ fontSize: '0.63rem', letterSpacing: '0.14em', color: 'var(--ink-muted)', marginBottom: '0.6rem' }}>
                LOAD PRESET FROM /configs/*.yaml
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
                {configs.map((c) => (
                  <button
                    key={c.file}
                    type="button"
                    className="btn"
                    style={{ padding: '0.45rem 0.78rem', fontSize: '0.64rem' }}
                    onClick={() => applyPreset(c)}
                  >
                    {c.file}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="grid-2" style={{ gap: '1.75rem', alignItems: 'start' }}>
            {/* Config Form */}
            <div className="panel">
              <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--accent-teal)', marginBottom: '1rem' }}>
                01 · EXPERIMENT CONFIGURATION
              </div>

              <div style={{ display: 'grid', gap: '0.95rem' }}>
                <div>
                  <label className="field-label" htmlFor="st-bb">Encoder Backbone</label>
                  <select id="st-bb" className="field-select" value={backbone} onChange={(e) => setBackbone(e.target.value)}>
                    {models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} {m.gated ? '[GATED — HF_TOKEN required]' : `(${m.embedding_dim}-d)`}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="grid-2" style={{ gap: '0.75rem' }}>
                  <div>
                    <label className="field-label" htmlFor="st-head">Classifier / Adaptation Head</label>
                    <select id="st-head" className="field-select" value={head} onChange={(e) => setHead(e.target.value as any)}>
                      <option value="linear_probe">L2 Linear Probe</option>
                      <option value="adapter">Residual Bottleneck Adapter</option>
                    </select>
                  </div>
                  <div>
                    <label className="field-label" htmlFor="st-stain">Stain Normalisation</label>
                    <select id="st-stain" className="field-select" value={stain} onChange={(e) => setStain(e.target.value as any)}>
                      <option value="raw">Raw (Unadapted)</option>
                      <option value="macenko_norm">Macenko Normalisation</option>
                      <option value="reinhard_norm">Reinhard Normalisation</option>
                    </select>
                  </div>
                </div>

                <div className="grid-3" style={{ gap: '0.75rem' }}>
                  <div>
                    <label className="field-label" htmlFor="st-split">Protocol</label>
                    <select id="st-split" className="field-select" value={splitMode} onChange={(e) => {setSplitMode(e.target.value as any);setTargetCenter(2)}}>
                      <option value="official">Mirror split</option>
                      <option value="loco">LOCO (5-centre)</option>
                    </select>
                  </div>
                  <div>
                    <label className="field-label" htmlFor="st-c">Target Centre</label>
                    <select id="st-c" className="field-select" value={targetCenter} onChange={(e) => setTargetCenter(Number(e.target.value))}>
                      {(splitMode === 'official' ? [1, 2] : [0, 1, 2, 3, 4]).map((c) => (
                        <option key={c} value={c}>Centre {c}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="field-label" htmlFor="st-k">Few-Shot K</label>
                    <select id="st-k" className="field-select" value={fewShotK} onChange={(e) => setFewShotK(e.target.value)}>
                      <option value="">Full split</option>
                      {[1, 2, 4, 8, 16, 32].map((k) => (
                        <option key={k} value={k}>K={k} slides/cls</option>
                      ))}
                    </select>
                  </div>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '1rem' }}>
                  <label className="mono" style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.72rem', cursor: 'pointer' }}>
                    <input type="checkbox" checked={useAug} onChange={(e) => setUseAug(e.target.checked)} />
                    Include H&amp;E Stain Augmentation
                  </label>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <span className="mono" style={{ fontSize: '0.65rem', color: 'var(--ink-muted)' }}>SEED</span>
                    <input type="number" className="field-input" style={{ width: '90px' }} value={seed} onChange={(e) => setSeed(Number(e.target.value) || 42)} />
                  </div>
                </div>

                {error && <div className="callout-gated" style={{ fontSize: '0.78rem' }}>{error}</div>}

                <div className="preview"><Preview bb={backbone} head={head} stain={stain} aug={useAug} mode={splitMode} center={targetCenter} seed={seed} k={fewShotK}/>
                <strong>{splitMode==='official'?'C0, C3, C4 training rows':[0,1,2,3,4].filter(i=>i!==targetCenter).map(i=>'C'+i).join(', ')} → C{targetCenter}</strong>
                {fewShotK&&<p>No negative training slides. Missing {fewShotK} negatives. See Learning with less for patch budgets.</p>}
                {!models.find(m=>m.id===backbone)?.extracted_stain_modes.includes(stain)&&<p>Matching embeddings missing. Check encoder access and extract this stain mode for the selected fold.</p>}
                {activeJob&&<a download="experiment.json" href={'data:application/json,'+encodeURIComponent(JSON.stringify(activeJob,null,2))}>Export selected job ↓</a>}</div>
                <button type="button" className="btn btn-primary" disabled={submitting||!!fewShotK||!models.find(m=>m.id===backbone)?.extracted_stain_modes.includes(stain)} onClick={launch}>
                  <Play size={13} /> {submitting ? 'Launching...' : 'Run Real Experiment'}
                </button>
              </div>
            </div>

            {/* Live Job Status & Logs */}
            <div className="panel">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.9rem' }}>
                <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--accent-gold)', display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                  <Terminal size={13} /> 02 · EXECUTION LOG &amp; METRICS
                </div>
                {activeJob && (
                  <span className={`tag ${activeJob.status === 'completed' ? 'tag-sage' : activeJob.status === 'failed' ? 'tag-rose' : 'tag-gold'}`}>
                    {activeJob.status}
                  </span>
                )}
              </div>

              {!activeJob ? (
                <div style={{ paddingBlock: '2.5rem', textAlign: 'center', color: 'var(--ink-dim)', fontSize: '0.88rem' }}>
                  Configure an experiment and press <span className="mono">Run Real Experiment</span> to execute on real cached embeddings.
                </div>
              ) : (
                <>
                  {activeJob.status === 'running' && <div className="loading-bar" style={{ marginBottom: '0.9rem' }} />}

                  {activeJob.metrics && (
                    <div className="grid-4" style={{ marginBottom: '1rem', gap: '0.6rem' }}>
                      <div className="panel-subtle" style={{ padding: '0.65rem' }}>
                        <div className="metric-label">Acc</div>
                        <div className="serif" style={{ fontSize: '1.6rem', color: 'var(--accent-teal)' }}>{fmtPct(activeJob.metrics.accuracy)}</div>
                      </div>
                      <div className="panel-subtle" style={{ padding: '0.65rem' }}>
                        <div className="metric-label">AUROC</div>
                        <div className="serif" style={{ fontSize: '1.6rem', color: 'var(--accent-gold)' }}>{fmtNum(activeJob.metrics.auroc)}</div>
                      </div>
                      <div className="panel-subtle" style={{ padding: '0.65rem' }}>
                        <div className="metric-label">F1</div>
                        <div className="serif" style={{ fontSize: '1.6rem' }}>{fmtNum(activeJob.metrics.f1)}</div>
                      </div>
                      <div className="panel-subtle" style={{ padding: '0.65rem' }}>
                        <div className="metric-label">Runtime</div>
                        <div className="serif" style={{ fontSize: '1.6rem' }}>{activeJob.runtime_seconds}s</div>
                      </div>
                    </div>
                  )}

                  {activeJob.confusion_matrix && (
                    <div className="mono" style={{ fontSize: '0.68rem', color: 'var(--ink-muted)', marginBottom: '0.9rem', display: 'flex', gap: '1.2rem', flexWrap: 'wrap' }}>
                      <span>TN: <strong style={{ color: 'var(--accent-sage)' }}>{activeJob.confusion_matrix.tn}</strong></span>
                      <span>FP: <strong style={{ color: 'var(--accent-rose)' }}>{activeJob.confusion_matrix.fp}</strong></span>
                      <span>FN: <strong style={{ color: 'var(--accent-coral)' }}>{activeJob.confusion_matrix.fn}</strong></span>
                      <span>TP: <strong style={{ color: 'var(--accent-sage)' }}>{activeJob.confusion_matrix.tp}</strong></span>
                    </div>
                  )}

                  <pre
                    className="mono"
                    style={{
                      margin: 0,
                      padding: '0.85rem',
                      background: 'var(--bg-obsidian)',
                      border: '1px solid var(--line-hairline)',
                      fontSize: '0.68rem',
                      lineHeight: 1.7,
                      maxHeight: '220px',
                      overflowY: 'auto',
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                      color: 'var(--ink-bone)',
                    }}
                  >
                    {(activeJob.logs || []).join('\n')}
                  </pre>

                  {activeJob.command && (
                    <div className="mono" style={{ marginTop: '0.8rem', fontSize: '0.63rem', color: 'var(--ink-dim)', wordBreak: 'break-word' }}>
                      CLI: {activeJob.command}
                    </div>
                  )}
                </>
              )}
            </div>
          </div>

          {/* Saved Experiment Registry */}
          <div style={{ marginTop: '2.5rem' }}>
            <h2 className="serif" style={{ fontSize: '1.9rem', margin: '0 0 1rem' }}>Experiment Registry ({jobs.length} Runs)</h2>
            {jobs.length === 0 ? (
              <div className="callout-honest">No individual studio runs saved yet. Launch your first experiment above or run <span className="mono">python -m ml.run_experiment --config configs/baseline_resnet50.yaml</span>.</div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Experiment ID</th>
                      <th>Backbone</th>
                      <th>Head / Stain</th>
                      <th>Split</th>
                      <th className="num">Seed</th>
                      <th className="num">Acc</th>
                      <th className="num">AUROC</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.map((j) => (
                      <tr key={j.exp_id} style={{ cursor: 'pointer' }} onClick={() => setActiveJobId(j.exp_id)}>
                        <td className="mono" style={{ fontSize: '0.68rem', color: 'var(--accent-teal)' }}>{j.exp_id}</td>
                        <td>{j.config?.backbone_name || j.config?.backbone}</td>
                        <td className="mono" style={{ fontSize: '0.68rem', color: 'var(--ink-muted)' }}>
                          {j.config?.head} · {j.config?.stain_strategy}{j.config?.use_stain_aug ? '+aug' : ''}
                        </td>
                        <td className="mono" style={{ fontSize: '0.68rem' }}>
                          {j.config?.split_mode} → C{j.config?.target_center}{j.config?.few_shot_k ? ` (K=${j.config.few_shot_k})` : ''}
                        </td>
                        <td className="num">{j.config?.seed}</td>
                        <td className="num">{fmtPct(j.metrics?.accuracy)}</td>
                        <td className="num">{fmtNum(j.metrics?.auroc)}</td>
                        <td>
                          <span className={`tag ${j.status === 'completed' ? 'tag-sage' : j.status === 'failed' ? 'tag-rose' : 'tag-gold'}`}>
                            {j.status}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <ContextBridge
            eyebrow="From configuration to evidence"
            title="Compare completed runs or inspect full evaluation curves"
            description="Every studio launch writes a reproducible JSON record; compare saved metrics across protocols and seeds below."
            actions={[
              { to: '/experiments', label: 'Compare saved experiments', primary: true },
              { to: '/results', label: 'Open Results Observatory' },
              { to: '/docs', label: 'Reproducibility guide' },
            ]}
          />
        </div>
      </section>
    </div>
  );
}
