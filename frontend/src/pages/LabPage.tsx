import {Architecture} from '../components/Workbench'
import {Follow,useSpecimen,follow} from '../components/Specimen'
import {ContextBridge} from '../components/ContextBridge'
import {AmbientField} from '../components/AmbientField'
import {saveExploreState} from '../lib/navigation'
import {useStudy} from '../lib/study'
import {Structure} from '../components/Spatial'
import { useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { Upload, Play, Layers } from 'lucide-react';
import { api, fmtPct, ModelInfo, PatchItem, STRATEGY_LABELS } from '../lib/api';

export function LabPage() {
  const pinned=useSpecimen(),{study}=useStudy()
  const [params]=useSearchParams()
  const urlModel=params.get('model')
  const urlId=params.get('id')
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [patches, setPatches] = useState<PatchItem[]>([]);
  const [selectedPatch, setSelectedPatch] = useState<PatchItem | null>(null);
  const [backbone, setBackbone] = useState<string>(urlModel||'phikon');
  const [strategyId, setStrategyId] = useState<string>('raw_linear');
  const [stainMode, setStainMode] = useState<string>('raw');
  const [result, setResult] = useState<any>(null);
  const [comparison, setComparison] = useState<any>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadPreview, setUploadPreview] = useState<string | null>(null);

  useEffect(() => {
    if (urlId && Number.isFinite(Number(urlId))) {
      follow(Number(urlId));
    }
  }, [urlId]);

  useEffect(() => {
    api.models().then((res) => {
      setModels(res.models);
      const fromUrl = urlModel ? res.models.find((m) => m.id === urlModel) : undefined;
      const trained = fromUrl || res.models.find((m) => m.id === 'phikon' && m.is_trained) || res.models.find((m) => m.is_trained);
      if (trained) {
        setBackbone(trained.id);
        const preferred = ['raw_adapter', 'raw_linear', 'stain_aug_adapter'].find((s) =>
          trained.trained_strategies.includes(s)
        );
        setStrategyId(preferred || trained.trained_strategies[0] || 'raw_linear');
      }
    }).catch(()=>setError('Local model API unavailable — saved architecture reference scores remain visible above.'));
    api.patches({ center: 2, limit: 16 }).then((res) => {
      setPatches(prev=>[...prev.filter(x=>x.image_id===pinned&&!res.items.some(y=>y.image_id===pinned)),...res.items]);
      if (res.items.length > 0 && pinned===null) setSelectedPatch(res.items[0]);
    }).catch(()=>setError('Live inference needs the local API.'));
  }, []);

  useEffect(()=>{setResult(null);setComparison(null)},[selectedPatch,backbone,stainMode,strategyId])
  useEffect(()=>{
    if(pinned===null)return
    const p=study?.patches.find(x=>x.image_id===pinned)
    if(!p){setSelectedPatch(null);return}
    const entry={...p,filename:'',center_name:'C'+p.center,label_name:p.label?'Tumour':'No tumour',wilds_split:p.partition}
    setSelectedPatch(entry)
    setPatches(previous=>[entry,...previous.filter(x=>x.image_id!==pinned)])
    setUploadFile(null);setUploadPreview(null)
  },[pinned,study])
  const currentModel = models.find((m) => m.id === backbone);

  const runSingle = async () => {
    setError(null);
    setRunning(true);
    setComparison(null);
    try {
      if (uploadFile) {
        const res = await api.inferUpload(uploadFile, backbone, strategyId, stainMode);
        setResult(res);
      } else if (selectedPatch) {
        const res = await api.inferPatch({ image_id: selectedPatch.image_id, backbone, strategy_id: strategyId, stain_mode: stainMode });
        setResult(res);
      }
    } catch (e: any) {
      setError(e.message);
      setResult(null);
    } finally {
      setRunning(false);
    }
  };

  const runCompare = async () => {
    if (!selectedPatch || uploadFile) return;
    setError(null);
    setRunning(true);
    try {
      const res = await api.comparePatch({ image_id: selectedPatch.image_id, stain_mode: stainMode });
      setComparison(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setRunning(false);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] || null;
    setUploadFile(f);
    setResult(null);
    setComparison(null);
    if (f) {
      const url = URL.createObjectURL(f);
      setUploadPreview(url);
    } else {
      setUploadPreview(null);
    }
  };

  return (
    <div className="page-shell">
      <div className="page-header ps-shader-section">
        <AmbientField intensity={0.58} />
        <div className="container ps-shader-content">
          <div className="eyebrow">Connected PyTorch Inference Workbench</div>
          <h1 className="page-title">Model Laboratory</h1>{!uploadFile&&selectedPatch&&<div>Patch #{selectedPatch.image_id} · C{selectedPatch.center} <Follow id={selectedPatch.image_id}/></div>}{!uploadFile&&selectedPatch&&<><Architecture id={selectedPatch.image_id} bb={backbone} choose={v=>{setBackbone(v);sessionStorage.setItem("ps-model",String(["phikon","resnet50_imagenet","densenet121_imagenet"].indexOf(v)))}}/><details><summary>Inspect layered model geometry</summary><Structure id={selectedPatch.image_id} model={backbone}/></details></>}
          <p className="page-lead">
            Select any trained backbone, adaptation head, and stain strategy to run genuine tumour probability
            inference on held-out Centre 2 (OOD) patches or your own uploaded H&amp;E image.
          </p>
        </div>
      </div>

      {currentModel&&<div className="container modelStrip"><strong>{currentModel.name} · frozen</strong><span>{currentModel.architecture}</span><span>{currentModel.embedding_dim} features</span><Link viewTransition to="/experiments">Compare heads ↗</Link></div>}
      <section className="section-block">
        <div className="container">
          <div className="grid-2" style={{ gap: '2rem', alignItems: 'start' }}>
            {/* LEFT: Controls + Patch selector */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              <div className="panel">
                <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--accent-coral)', marginBottom: '1rem' }}>
                  01 · MODEL &amp; ADAPTATION CONFIG
                </div>

                <div style={{ display: 'grid', gap: '1rem' }}>
                  <div>
                    <label className="field-label" htmlFor="lab-backbone">Backbone Foundation Model</label>
                    <select
                      id="lab-backbone"
                      className="field-select"
                      value={backbone}
                      onChange={(e) => {
                        const id = e.target.value;
                        setBackbone(id);if(["phikon","resnet50_imagenet","densenet121_imagenet"].includes(id))sessionStorage.setItem("ps-model",String(["phikon","resnet50_imagenet","densenet121_imagenet"].indexOf(id)));
                        const m = models.find((x) => x.id === id);
                        if (m && m.trained_strategies.length > 0 && !m.trained_strategies.includes(strategyId)) {
                          setStrategyId(m.trained_strategies[0]);
                        }
                      }}
                    >
                      {models.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name} {m.gated && !m.is_trained ? '· [GATED — HF_TOKEN REQUIRED]' : m.is_trained ? `· (${m.embedding_dim}-d)` : '· [NOT TRAINED]'}
                        </option>
                      ))}
                    </select>
                  </div>

                  {currentModel?.gated && (
                    <div className="callout-gated" style={{ fontSize: '0.78rem' }}>
                      <strong>{currentModel.name} is gated on Hugging Face.</strong> {currentModel.status_detail}{' '}
                      We never silently substitute another architecture.
                    </div>
                  )}

                  <div className="grid-2" style={{ gap: '0.75rem' }}>
                    <div>
                      <label className="field-label" htmlFor="lab-head">Trained Head / Strategy</label>
                      <select
                        id="lab-head"
                        className="field-select"
                        value={strategyId}
                        onChange={(e) => setStrategyId(e.target.value)}
                      >
                        {(currentModel?.trained_strategies.length ? currentModel.trained_strategies : Object.keys(STRATEGY_LABELS)).map(
                          (sid) => (
                            <option key={sid} value={sid}>
                              {STRATEGY_LABELS[sid] || sid}
                            </option>
                          )
                        )}
                      </select>
                    </div>
                    <div>
                      <label className="field-label" htmlFor="lab-stain">Input Stain Transform</label>
                      <select id="lab-stain" className="field-select" value={stainMode} onChange={(e) => setStainMode(e.target.value)}>
                        <option value="raw">Raw (Unadapted)</option>
                        <option value="macenko_norm">Macenko Normalised</option>
                        <option value="reinhard_norm">Reinhard Normalised</option>
                        <option value="stain_aug">H&amp;E Stain Augmented</option>
                      </select>
                    </div>
                  </div>

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.65rem', paddingTop: '0.35rem' }}>
                    <button type="button" className="btn btn-primary" onClick={runSingle} disabled={running || !currentModel?.is_trained || (!uploadFile && !selectedPatch)}>
                      <Play size={13} /> {running ? 'Running Inference...' : 'Run Live Inference'}
                    </button>
                    <button
                      type="button"
                      className="btn"
                      onClick={runCompare}
                      disabled={running || !selectedPatch || Boolean(uploadFile)}
                    >
                      <Layers size={13} /> Compare All Trained Models
                    </button>
                  </div>
                </div>
              </div>

              <div className="panel">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.85rem' }}>
                  <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--accent-gold)' }}>
                    02 · INPUT SPECIMEN (OOD CENTRE 2 OR UPLOAD)
                  </div>
                  <label className="btn" style={{ padding: '0.38rem 0.72rem', fontSize: '0.62rem' }}>
                    <Upload size={12} /> Upload PNG/JPG
                    <input type="file" accept="image/*" onChange={handleFileChange} style={{ display: 'none' }} />
                  </label>
                </div>

                {uploadFile && uploadPreview ? (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', padding: '0.75rem', background: 'var(--bg-obsidian)', border: '1px solid var(--line-strong)' }}>
                    <img src={uploadPreview} alt="Uploaded specimen" style={{ width: '76px', height: '76px', objectFit: 'cover' }} />
                    <div style={{ flex: 1 }}>
                      <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--ink-primary)' }}>{uploadFile.name}</div>
                      <div className="mono" style={{ fontSize: '0.64rem', color: 'var(--ink-dim)' }}>Live PyTorch CPU forward pass</div>
                    </div>
                    <button type="button" className="btn btn-ghost" onClick={() => { setUploadFile(null); setUploadPreview(null); }}>
                      Clear
                    </button>
                  </div>
                ) : (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '0.5rem' }}>
                    {patches.map((p) => {
                      const active = selectedPatch?.image_id === p.image_id;
                      return (
                        <button
                          key={p.image_id}
                          type="button"
                          onClick={() => { setSelectedPatch(p); setResult(null); setComparison(null); }}
                          style={{
                            padding: '0.28rem',
                            background: 'var(--bg-obsidian)',
                            border: `1px solid ${active ? 'var(--accent-coral)' : 'var(--line-hairline)'}`,
                            borderRadius: '2px',
                            cursor: 'pointer',
                            textAlign: 'left',
                          }}
                        >
                          <img
                            src={api.patchImageUrl(p.image_id, 'raw')}
                            alt={`Patch ${p.image_id}`}
                            style={{ width: '100%', aspectRatio: '1/1', objectFit: 'cover', display: 'block' }}
                          />
                          <div className="mono" style={{ fontSize: '0.58rem', fontWeight: 700, color: p.label === 1 ? 'var(--accent-rose)' : 'var(--accent-sage)', marginTop: '0.25rem', display: 'flex', justifyContent: 'space-between' }}>
                            <span>#{p.image_id}</span>
                            <span>{p.label === 1 ? 'TUM' : 'NOR'}</span>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            {/* RIGHT: Real Prediction Output */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              {error && <div className="callout-gated">{error}</div>}

              {running && <div className="loading-bar" />}

              <div className="panel" style={{ minHeight: '340px' }}>
                <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--ink-muted)', marginBottom: '1.1rem' }}>
                  03 · REAL PREDICTION OUTPUT
                </div>

                {!result && !comparison && !running && (
                  <div style={{ color: 'var(--ink-dim)', fontSize: '0.9rem', paddingBlock: '3rem', textAlign: 'center' }}>
                    Choose a patch or upload an H&amp;E image, then click <span className="mono" style={{ color: 'var(--ink-bone)' }}>Run Live Inference</span>.
                  </div>
                )}

                {result && (
                  <div>
                    <div className="grid-2" style={{ gap: '1rem', marginBottom: '1.4rem' }}>
                      <div>
                        <div className="mono" style={{ fontSize: '0.62rem', color: 'var(--ink-dim)', marginBottom: '0.35rem' }}>
                          ORIGINAL INPUT
                        </div>
                        <img
                          src={result.original_preview || api.patchImageUrl(result.image_id, 'raw')}
                          alt="Original patch"
                          style={{ width: '100%', aspectRatio: '1/1', objectFit: 'cover', border: '1px solid var(--line-strong)' }}
                        />
                      </div>
                      <div>
                        <div className="mono" style={{ fontSize: '0.62rem', color: 'var(--accent-coral)', marginBottom: '0.35rem' }}>
                          PROCESSED ({result.stain_mode.toUpperCase()})
                        </div>
                        <img
                          src={result.processed_preview || api.patchImageUrl(result.image_id, result.stain_mode)}
                          alt="Processed patch"
                          style={{ width: '100%', aspectRatio: '1/1', objectFit: 'cover', border: '1px solid var(--accent-coral)' }}
                        />
                      </div>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: '0.65rem' }}>
                      <div>
                        <div className="mono" style={{ fontSize: '0.62rem', color: 'var(--ink-muted)' }}>PREDICTED P(TUMOUR)</div>
                        <div className="serif" style={{ fontSize: '3.2rem', lineHeight: 1, color: result.tumor_probability >= 0.5 ? 'var(--accent-coral)' : 'var(--accent-hema)' }}>
                          {fmtPct(result.tumor_probability)}
                        </div>
                      </div>
                      <div style={{ textAlign: 'right' }}>
                        <span className={`tag ${result.prediction === 'tumor' ? 'tag-rose' : 'tag-slate'}`} style={{ marginBottom: '0.35rem' }}>
                          Pred: {result.prediction}
                        </span>
                        {result.ground_truth && (
                          <div className="mono" style={{ fontSize: '0.66rem', color: 'var(--ink-muted)', marginTop: '0.3rem' }}>
                            Ground Truth: <strong style={{ color: 'var(--ink-primary)' }}>{result.ground_truth}</strong>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Probability bar */}
                    <div style={{ height: '6px', background: 'var(--bg-obsidian)', border: '1px solid var(--line-hairline)', marginBottom: '1.2rem', overflow: 'hidden' }}>
                      <div
                        style={{
                          width: `${Math.min(100, Math.max(0, result.tumor_probability * 100))}%`,
                          height: '100%',
                          background: result.tumor_probability >= 0.5 ? 'var(--accent-rose)' : 'var(--accent-hema)',
                          transition: 'width 0.35s ease',
                        }}
                      />
                    </div>

                    <div className="mono" style={{ fontSize: '0.69rem', color: 'var(--ink-muted)', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.45rem' }}>
                      <div>Backbone: {result.backbone_name}</div>
                      <div>Dim: {result.embedding_dim}-d (‖h‖₂ = {result.embedding_l2_norm})</div>
                      <div>Source: {result.source}</div>
                      <div>Latency: {result.latency_ms} ms</div>
                    </div>
                  </div>
                )}

                {comparison && (
                  <div style={{ marginTop: result ? '1.8rem' : 0, borderTop: result ? '1px solid var(--line-hairline)' : 'none', paddingTop: result ? '1.4rem' : 0 }}>
                    <div className="mono" style={{ fontSize: '0.66rem', color: 'var(--accent-gold)', marginBottom: '0.8rem' }}>
                      MULTI-MODEL COMPARISON · PATCH #{comparison.image_id} (GT: {comparison.ground_truth.toUpperCase()}) · {comparison.stain_mode}
                    </div>
                    <div className="data-table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Backbone</th>
                            <th>Strategy</th>
                            <th className="num">P(Tumour)</th>
                            <th>Call</th>
                          </tr>
                        </thead>
                        <tbody>
                          {comparison.predictions.map((pr: any) => {
                            const correct = pr.prediction === comparison.ground_truth;
                            return (
                              <tr key={`${pr.backbone}-${pr.strategy_id}`}>
                                <td style={{ fontSize: '0.78rem' }}>{pr.backbone_name}</td>
                                <td className="mono" style={{ fontSize: '0.68rem', color: 'var(--ink-muted)' }}>{pr.strategy_id}</td>
                                <td className="num" style={{ color: pr.tumor_probability >= 0.5 ? 'var(--accent-coral)' : 'var(--accent-hema)' }}>
                                  {fmtPct(pr.tumor_probability)}
                                </td>
                                <td>
                                  <span className={`tag ${correct ? 'tag-sage' : 'tag-rose'}`} style={{ fontSize: '0.58rem' }}>
                                    {correct ? 'MATCH' : 'MISS'}
                                  </span>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>

          <ContextBridge
            eyebrow="Continue from inference"
            title="Inspect related experiments, launch a run, or study failure cases"
            description="Compare how this encoder behaves across all five hospital folds and stain strategies using saved pilot records."
            actions={[
              { to: '/studio', label: 'Configure a run in Experiment Studio', primary: true },
              { to: '/experiments', label: 'Compare saved experiments' },
              { to: `/results?model=${Math.max(0, ['phikon', 'resnet50_imagenet', 'densenet121_imagenet'].indexOf(backbone))}`, label: 'Results Observatory', onClick: () => { const idx = ['phikon', 'resnet50_imagenet', 'densenet121_imagenet'].indexOf(backbone); if (idx >= 0) saveExploreState({ modelIdx: idx }); } },
            ]}
          />
        </div>
      </section>
    </div>
  );
}
