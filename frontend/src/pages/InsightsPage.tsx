import {Discover} from '../components/Atlas'
import {useStudy} from '../lib/study'
import { useEffect, useState } from 'react';
import { api } from '../lib/api';

export function InsightsPage() {
  const {study,waiting}=useStudy()
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .insightsSummary()
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="page-shell">
      <div className="page-header">
        <div className="container">
          <div className="eyebrow">Evidence-Backed Interpretation</div>
          <h1 className="page-title">Research Insights</h1>
          <p className="page-lead">
            Every finding below is generated dynamically from verified saved experiment artifacts in{' '}
            <span className="mono">artifacts/protocol_v2/results/</span> — including negative results, failure modes, and explicit
            limitations.
          </p>
        </div>
      </div>

      <div className="container"><div className="editionLead">{study?<Discover d={study}/>:waiting}</div></div>{loading && <div className="loading-bar" />}
      {error && (
        <div className="container" style={{ paddingBlock: '2rem' }}>
          <div className="callout-gated">{error}</div>
        </div>
      )}

      {data && (
        <section className="section-block">
          <div className="container" style={{ display: 'grid', gap: '2rem' }}>
            <div className="grid-2" style={{ gap: '1.25rem' }}>
              {data.findings.map((f: any) => (
                <article key={f.id} className="panel">
                  <div className="mono" style={{ fontSize: '0.63rem', letterSpacing: '0.14em', color: f.category.includes('Failure') ? 'var(--accent-rose)' : 'var(--accent-teal)', textTransform: 'uppercase' }}>
                    {f.category}
                  </div>
                  <h2 className="serif" style={{ fontSize: '1.75rem', lineHeight: 1.15, margin: '0.55rem 0 0.65rem' }}>
                    {f.headline}
                  </h2>
                  <div className="mono" style={{ fontSize: '0.88rem', color: 'var(--accent-gold)', marginBottom: '0.75rem' }}>
                    {f.metric}
                  </div>
                  <p style={{ fontSize: '0.86rem', color: 'var(--ink-muted)', margin: '0 0 0.9rem', lineHeight: 1.62 }}>{f.detail}</p>
                  <div className="mono" style={{ fontSize: '0.6rem', color: 'var(--ink-dim)' }}>Source: {f.source}</div>
                </article>
              ))}
            </div>

            <div className="panel">
              <div className="mono" style={{ fontSize: '0.66rem', letterSpacing: '0.14em', color: 'var(--accent-coral)', marginBottom: '0.85rem' }}>
                LIMITATIONS &amp; CLINICAL RESPONSIBILITY
              </div>
              <ul style={{ margin: 0, paddingLeft: '1.2rem', color: 'var(--ink-bone)', lineHeight: 1.9, fontSize: '0.9rem' }}>
                {data.limitations.map((l: string) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
