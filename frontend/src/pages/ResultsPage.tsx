import { useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { Threshold } from '../components/Observatory';
import { Mistakes } from '../components/Mistakes';
import { ContextBridge } from '../components/ContextBridge';
import { useSpecimen, follow } from '../components/Specimen';
import { avg, models, names, pct, photo, sd, useStudy } from '../lib/study';
import { readExploreState, saveExploreState } from '../lib/navigation';

const labels = ['Raw · linear', 'Raw · adapter', 'Augmented · linear', 'Augmented · adapter'];
const ids = ['raw_linear', 'raw_adapter', 'stain_aug_linear', 'stain_aug_adapter'];
const colours = ['#642538', '#496044', '#b26733', '#63546c'];

export function ResultsPage({ embedded = false, encoder = 0 }: { embedded?: boolean; encoder?: number } = {}) {
  const [norm, setNorm] = useState<{ seed: number; accuracy: number; auroc: number; preprocessing: string }[]>([]);
  useEffect(() => {
    fetch('/study/stain.json').then((r) => r.json()).then(setNorm).catch(() => {});
  }, []);

  const { study: d, waiting } = useStudy();
  const [params] = useSearchParams();
  const modelFromUrl = params.get('model');
  const [bb, pick] = useState(0);
  const [c, set] = useState(2);
  const [loco, toggle] = useState(false);
  const [seed, random] = useState(42);
  const [s, choose] = useState(0);
  const [hidden, hide] = useState<number[]>([]);
  const [hint, tip] = useState('');
  const [cell, inspect] = useState(-1);
  const svg = useRef<SVGSVGElement>(null);
  const specimen = useSpecimen();

  useEffect(() => {
    if (!embedded && specimen !== null) {
      const entry = d?.patches.find((p) => p.image_id === specimen);
      if (entry) {
        toggle(true);
        set(entry.center);
      }
    }
  }, [specimen, d, embedded]);

  useEffect(() => {
    if (embedded) {
      pick(encoder);
    } else if (modelFromUrl !== null) {
      const idx = Number(modelFromUrl);
      if (Number.isInteger(idx) && idx >= 0 && idx <= 2) {
        pick(idx);
        saveExploreState({ modelIdx: idx });
      }
    } else {
      pick(readExploreState().modelIdx);
    }
  }, [encoder, embedded, modelFromUrl]);
  useEffect(() => {
    inspect(-1);
    tip('');
  }, [bb, c, seed, s, loco]);

  if (!d) return <p className="container">{waiting}</p>;

  const pool = d.runs.filter((r) => r.model === models[bb] && r.protocol === (loco ? 'LOCO' : 'Mirror') && r.center === c);
  const rows = ids.map((id) => pool.find((r) => r.strategy === id && r.seed === seed)!);
  const r = rows[s];
  const selected = d.patches.filter((p) => p.center === c && 2 * p.label + (r.errors.includes(p.image_id) ? 1 - p.label : p.label) === cell);

  function save() {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg.current!)], { type: 'image/svg+xml' }));
    a.download = r.id + '.svg';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  return (
    <div className="container sheet">
      {!embedded && (
        <>
          <span className="kicker">Saved pilot predictions / patch level</span>
          <h1 className="page-title">Results observatory</h1>
        </>
      )}

      {/* Tactile pill controls instead of native dropdown clutter */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1rem', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
        <div className="pill-row" role="group" aria-label="Protocol">
          <button type="button" aria-pressed={!loco} onClick={() => { toggle(false); set(2); }}>Mirror pilot</button>
          <button type="button" aria-pressed={loco} onClick={() => { toggle(true); }}>Leave one centre out</button>
        </div>
        <div className="pill-row" role="group" aria-label="Encoder">
          {names.map((n, i) => (
            <button key={n} type="button" aria-pressed={bb === i} onClick={() => { pick(i); sessionStorage.setItem('ps-model', String(i)); }}>
              {n}
            </button>
          ))}
        </div>
        <div className="pill-row" role="group" aria-label="Seed">
          {[42, 123, 2024].map((n) => (
            <button key={n} type="button" aria-pressed={seed === n} onClick={() => random(n)}>
              Seed {n}
            </button>
          ))}
        </div>
        <a href="/study/metrics.csv" download>All runs CSV ↓</a>
      </div>

      {loco && (
        <div className="pill-row" role="group" aria-label="Held-out centre" style={{ marginBottom: '1rem' }}>
          {[0, 1, 2, 3, 4].map((n) => (
            <button key={n} type="button" aria-pressed={c === n} onClick={() => set(n)}>
              Held out · C{n}
            </button>
          ))}
        </div>
      )}

      <small>
        {r.train} training patches · {r.n} evaluation patches · {r.patients} test patients ·{' '}
        {loco ? 'Held-out centre excluded from training' : 'Pilot matched to official metadata'}
      </small>

      {/* A / ROC + Errors */}
      <div className="evidenceLead">
        <div>
          <small>A / {names[bb]} · {labels[s]}</small>
          <h2>How well does it <em>travel?</em></h2>
        </div>
        <div key={r.id}>
          <strong>{pct(r.accuracy)}</strong>
          accuracy · {r.auroc.toFixed(3)} AUROC
        </div>
      </div>

      <div className="duet">
        <figure className="roc">
          <svg key={r.id} ref={svg} xmlns="http://www.w3.org/2000/svg" viewBox="0 0 450 320" fontFamily="Aptos, Arial" fontSize="12" role="img" aria-label="ROC curves">
            <rect width="450" height="320" fill="#f7f5ef" />
            <text x="54" y="16">{names[bb]} · {r.protocol} · C{c} · seed {seed}</text>
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <g key={t}>
                <path stroke="#d8ccb5" d={`M55 ${260 - 230 * t}H410 M${55 + 355 * t} 30V260`} />
                <text x="45" y={264 - 230 * t} textAnchor="end">{t}</text>
                <text x={55 + 355 * t} y="277" textAnchor="middle">{t}</text>
              </g>
            ))}
            <text x="180" y="301">False positive rate</text>
            <text transform="translate(14 192) rotate(-90)">True positive rate</text>
            <path d="M55 260L410 30" stroke="#827e75" strokeDasharray="3 5" />
            {rows.map((a, i) =>
              hidden.includes(i) ? null : (
                <g key={i}>
                  <polyline strokeWidth="2.2" fill="none" stroke={colours[i]} points={a.roc.map(([x, y]) => `${55 + 355 * x},${260 - 230 * y}`).join(' ')} />
                  <text x="254" y={184 + 16 * i} fill={colours[i]}>{labels[i]} · {a.auroc.toFixed(3)}</text>
                </g>
              )
            )}
          </svg>
          <div className="choices">
            {rows.map((v, i) => (
              <button
                key={i}
                style={{ borderBottom: `3px solid ${colours[i]}` }}
                aria-pressed={!hidden.includes(i)}
                onClick={() => hide(hidden.includes(i) ? hidden.filter((x) => x !== i) : [...hidden, i])}
                onFocus={() => tip(`${labels[i]} AUROC ${v.auroc.toFixed(4)}`)}
                onMouseEnter={() => tip(`${labels[i]} AUROC ${v.auroc.toFixed(4)}`)}
              >
                {labels[i]}
              </button>
            ))}
          </div>
          <small aria-live="polite">{hint || 'Toggle a curve or focus its legend for AUROC.'}</small>
          <div className="actions">
            <button onClick={save}>Save SVG ↓</button>
            <button onClick={(e) => (document.fullscreenElement ? document.exitFullscreen() : e.currentTarget.closest('figure')?.requestFullscreen())}>Full screen</button>
          </div>
        </figure>

        <div>
          <h3>Classification errors</h3>
          <div className="pill-row" style={{ marginBottom: '0.85rem' }}>
            {labels.map((n, i) => (
              <button key={n} type="button" aria-pressed={s === i} onClick={() => choose(i)}>{n}</button>
            ))}
          </div>
          <div key={r.id} className="confusion">
            {r.matrix.map((n, i) => (
              <div key={i} tabIndex={0} role="button" aria-pressed={cell === i} onClick={() => inspect(cell === i ? -1 : i)} onKeyDown={(e) => { if (e.key === 'Enter') inspect(i); }}>
                {n}
                <small>{['True negative', 'False positive', 'False negative', 'True positive'][i]}</small>
              </div>
            ))}
          </div>
          {cell >= 0 && (
            <div className="cases">
              <small>{selected.length} matching patches · select to inspect</small>
              <button onClick={() => inspect(-1)}>Clear cell</button>
              <div>
                {selected.map((p) => (
                  <Link key={p.image_id} viewTransition to={`/dataset?id=${p.image_id}`} onClick={() => follow(p.image_id)}>
                    <img alt={`Patch ${p.image_id}`} src={photo(p.image_id)} />
                  </Link>
                ))}
              </div>
            </div>
          )}
          <p>Accuracy {pct(r.accuracy)} · patient bootstrap 95% interval {r.ci.map(pct).join(' – ')}. Threshold 0.5.</p>
          <small>{r.id}</small>
          <Threshold d={d} r={r} />
        </div>
      </div>

      {/* B / Method Rail */}
      <small>B / Training choices</small>
      <h3>What changes with augmentation?</h3>
      <div className="methodRail">
        {rows.map((x, i) => (
          <button key={x.id} aria-pressed={s === i} onClick={() => choose(i)}>
            {labels[i]}
            <b>{pct(x.accuracy)}</b>
            <i style={{ width: pct(x.accuracy) }} />
          </button>
        ))}
      </div>
      <p>
        At seed {seed}, augmentation changes {s % 2 ? 'adapter' : 'linear probe'} accuracy by{' '}
        {((rows[2 + (s % 2)].accuracy - rows[s % 2].accuracy) * 100).toFixed(1)} percentage points on C{c}.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>{['Method', 'Accuracy', 'Balanced', 'AUROC', 'Precision', 'Recall', 'F1', 'Across seeds ± SD'].map((t) => <th key={t}>{t}</th>)}</tr>
          </thead>
          <tbody>
            {rows.map((a, i) => {
              const vals = pool.filter((x) => x.strategy === a.strategy).map((x) => x.accuracy);
              return (
                <tr key={i}>
                  <td>{labels[i]}</td>
                  <td>{pct(a.accuracy)}</td>
                  <td>{pct(a.balanced_accuracy)}</td>
                  <td>{a.auroc.toFixed(4)}</td>
                  <td>{pct(a.precision)}</td>
                  <td>{pct(a.recall)}</td>
                  <td>{pct(a.f1)}</td>
                  <td>{pct(avg(vals))} ± {(sd(vals) * 100).toFixed(2)} pp</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* C / Error Atlas */}
      <div style={{ marginTop: '2.6rem' }}>
        <small>C / Error atlas</small>
        <Mistakes d={d} run={r} cell={cell} />
      </div>

      {/* Clean non-repeating contextual bridges */}
      <ContextBridge
        eyebrow="Investigate further"
        title="Move from aggregate scores into hospital shifts and label budgets"
        description="Trace which hospital centre drives worst-case error, inspect low-label learning curves, or read the interpreted findings."
        actions={[
          { to: `/cross-centre?center=${c}`, label: 'Cross-centre Analysis', primary: true },
          { to: `/few-shot?model=${bb}`, label: 'Few-shot Learning' },
          { to: '/insights', label: 'Open Findings' },
        ]}
      />

      <details>
        <summary>Study provenance and settings</summary>
        <p>{d.protocol} · {d.date}</p>
        <code>{d.command}</code>
        <p>Frozen encoders. Linear C = 0.5 or residual adapter with 128 bottleneck units, 30 epochs. Bootstrap resamples test patients 1,000 times within one seed. Note: verified local CONCH raw pilot runs are stored separately under artifacts/protocol_v2/runs/20261228_052429_0892c606/results.</p>
      </details>

      {norm.length > 0 && (
        <details>
          <summary>DenseNet-121 · training-only stain reference · C2 pilot</summary>
          <table>
            <thead><tr><th>Transform</th><th>Seed</th><th>Accuracy</th><th>AUROC</th></tr></thead>
            <tbody>{norm.map((nr) => <tr key={nr.preprocessing + nr.seed}><td>{nr.preprocessing}</td><td>{nr.seed}</td><td>{pct(nr.accuracy)}</td><td>{nr.auroc.toFixed(4)}</td></tr>)}</tbody>
          </table>
        </details>
      )}

      <p><small>Whole-slide binary results are withheld because the 1,200-patch pilot contains no negative slides.</small></p>
    </div>
  );
}
