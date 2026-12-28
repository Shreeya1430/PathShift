import { useEffect, useState } from 'react';
import { Discover } from '../components/Atlas';
import { useStudy } from '../lib/study';
import { api } from '../lib/api';

export function InsightsPage() {
  const { study, waiting } = useStudy();
  const [limitations, setLimitations] = useState<string[]>([]);

  useEffect(() => {
    api
      .insightsSummary()
      .then((res) => setLimitations(res.limitations || []))
      .catch(() => {});
  }, []);

  return (
    <div className="container sheet">
      <span className="kicker">Interactive exhibition · Pilot discoveries</span>
      <h1 className="page-title">
        Research <em>findings.</em>
      </h1>
      <p className="page-lead">
        Step through five question-led discoveries directly backed by saved experiment records — without repeating the
        same numbers in a separate card grid.
      </p>

      {/* Single interactive exhibition (removes duplicated .panel findings card grid) */}
      <div className="editionLead">{study ? <Discover d={study} /> : waiting}</div>

      {limitations.length > 0 && (
        <section style={{ marginTop: '2.6rem', paddingTop: '1.8rem', borderTop: '1px solid var(--rule)' }}>
          <small style={{ letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--accent-burgundy)' }}>
            Limitations &amp; clinical responsibility
          </small>
          <ul style={{ margin: '0.85rem 0 0', paddingLeft: '1.2rem', lineHeight: 1.85, maxWidth: '72ch', color: 'var(--ink-muted)' }}>
            {limitations.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
