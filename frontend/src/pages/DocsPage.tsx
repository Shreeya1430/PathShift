import {Replicate} from '../components/Ledger'
import { useEffect, useState } from 'react';
import { api } from '../lib/api';

export function DocsPage() {
  const [docs, setDocs] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);

  useEffect(() => {
    Promise.all([api.reproducibility(), api.health()]).then(([d, h]) => {
      setDocs(d);
      setHealth(h);
    }).catch(()=>setDocs(null));
  }, []);

  return (
    <div className="page-shell">
      <div className="page-header">
        <div className="container">
          <div className="eyebrow">Reproducibility · Licensing · Integrity Ledger</div>
          <h1 className="page-title">Rebuild the <em>study.</em></h1>
          <p className="page-lead">
            Commands for the saved pilot, instructions to unlock gated UNI and CONCH
            foundation models, dataset licensing, and explicit limitations of this hardware environment.
          </p>
        </div>
      </div>

      <div className="container sheet"><Replicate/><span className="kicker">Saved pilot / checksum and prediction audit</span><h3>Rebuild the evidence</h3><code>.venv/Scripts/python.exe -m ml.experiments.evidence</code><p>Uses local embeddings, the patch manifest and version 2 predictions. Pilot metadata matches WILDS. Whole-slide evaluation is pending.</p><a href="/study/metrics.csv" download>Download the study table ↓</a></div>
      {docs && (
        <section className="section-block">
          <div className="container" style={{ display: 'grid', gap: '2rem' }}>
            <div className="panel">
              <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--accent-gold)', marginBottom: '0.85rem' }}>
                01 · RESEARCH INTEGRITY GUARANTEES
              </div>
              <ul style={{ margin: 0, paddingLeft: '1.2rem', color: 'var(--ink-bone)', lineHeight: 1.9, fontSize: '0.9rem' }}>
                {docs.integrity_guarantees.map((g: string) => (
                  <li key={g}>{g}</li>
                ))}
              </ul>
            </div>

            <div className="grid-2" style={{ gap: '1.5rem' }}>
              <div className="panel">
                <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--accent-coral)', marginBottom: '0.85rem' }}>
                  02 · EXACT LOCAL REPRODUCTION COMMANDS
                </div>
                <pre
                  className="mono"
                  style={{
                    margin: 0,
                    padding: '1rem',
                    background: 'var(--bg-obsidian)',
                    border: '1px solid var(--line-hairline)',
                    fontSize: '0.73rem',
                    lineHeight: 1.85,
                    color: 'var(--ink-primary)',
                    whiteSpace: 'pre-wrap',
                    wordBreak: 'break-word',
                  }}
                >
                  {docs.commands.join('\n')}
                </pre>
              </div>

              <div className="panel">
                <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--accent-rose)', marginBottom: '0.85rem' }}>
                  03 · FULL-SCALE GPU / UNI &amp; CONCH COMMANDS
                </div>
                <pre
                  className="mono"
                  style={{
                    margin: 0,
                    padding: '1rem',
                    background: 'var(--bg-obsidian)',
                    border: '1px solid var(--line-hairline)',
                    fontSize: '0.73rem',
                    lineHeight: 1.85,
                    color: 'var(--ink-primary)',
                    whiteSpace: 'pre-wrap',
                    wordBreak: 'break-word',
                  }}
                >
                  {docs.full_scale_commands.join('\n')}
                </pre>
                <p style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', marginTop: '0.85rem', marginBottom: 0 }}>
                  A ready-to-run Colab GPU notebook is included at{' '}
                  <span className="mono">ml/notebooks/colab_uni_conch_full_run.ipynb</span>.
                </p>
              </div>
            </div>

            {health && (
              <div className="panel">
                <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--accent-hema)', marginBottom: '0.85rem' }}>
                  04 · LIVE RUNTIME ENVIRONMENT &amp; LICENSING
                </div>
                <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--ink-muted)', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '0.65rem' }}>
                  <div>OS: {health.platform}</div>
                  <div>Python: {health.python}</div>
                  <div>PyTorch: {health.torch}</div>
                  <div>CUDA GPU: {health.cuda_available ? 'Yes' : 'No (CPU-only)'}</div>
                  <div>OpenSlide Binary: {health.openslide_available ? 'Available' : 'Not installed'}</div>
                  <div>Trained Checkpoints: {health.trained_checkpoints}</div>
                  <div>Dataset License: {docs.dataset_license}</div>
                  <div>Latest Seeds: {docs.latest_run_metadata?.seeds?.join(', ') || '—'}</div>
                </div>
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
