import { useEffect, useState } from 'react';
import { Replicate } from '../components/Ledger';
import { api } from '../lib/api';

export function DocsPage() {
  const [docs, setDocs] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);

  useEffect(() => {
    Promise.all([api.reproducibility(), api.health()])
      .then(([d, h]) => {
        setDocs(d);
        setHealth(h);
      })
      .catch(() => setDocs(null));
  }, []);

  return (
    <div className="container sheet">
      <span className="kicker">Reproducibility · Licensing · Integrity ledger</span>
      <h1 className="page-title">
        Rebuild the <em>study.</em>
      </h1>
      <p className="page-lead">
        Choose your operating system and compute target to inspect exact copyable commands, expected outputs, and live
        runtime metadata.
      </p>

      {/* Single interactive replication guide (removes duplicated raw <pre> command dumps) */}
      <Replicate />

      {health && (
        <div className="runtime-strip">
          <div><strong>Platform</strong>{health.platform}</div>
          <div><strong>Python / PyTorch</strong>{health.python} · {health.torch}</div>
          <div><strong>Compute</strong>{health.cuda_available ? 'CUDA GPU available' : 'CPU-only'}</div>
          <div><strong>OpenSlide</strong>{health.openslide_available ? 'Available' : 'Not installed'}</div>
          <div><strong>Saved Checkpoints</strong>{health.trained_checkpoints}</div>
          <div><strong>Dataset License</strong>{docs?.dataset_license || 'CC0 1.0 Universal'}</div>
        </div>
      )}

      {docs?.integrity_guarantees && (
        <details style={{ marginTop: '1.6rem', borderTop: '1px solid var(--rule)', paddingTop: '1rem' }}>
          <summary>Research integrity guarantees</summary>
          <ul style={{ margin: '0.8rem 0 0', paddingLeft: '1.2rem', lineHeight: 1.85, color: 'var(--ink-muted)' }}>
            {docs.integrity_guarantees.map((g: string) => (
              <li key={g}>{g}</li>
            ))}
          </ul>
          <p style={{ marginTop: '0.85rem', fontSize: '0.86rem' }}>
            Full 455,954-patch GPU notebook: <code>ml/notebooks/colab_uni_conch_full_run.ipynb</code>
          </p>
        </details>
      )}
    </div>
  );
}
