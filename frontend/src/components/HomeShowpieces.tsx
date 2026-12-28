import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight } from 'lucide-react';
import { Study, avg, pct, photo, samples } from '../lib/study';
import { follow } from './Specimen';
import { preloadRoute, saveExploreState } from '../lib/navigation';

/**
 * Full-bleed kinetic five-hospital specimen strip with genuine CIE76 ΔE shift metrics.
 * Bridges the dark 3D dive directly into verified pilot evidence.
 */
export function StainHorizon({ study }: { study: Study }) {
  const [active, setActive] = useState(2);
  const trackRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;
    let raf = 0;
    const update = () => {
      raf = 0;
      const el = trackRef.current;
      if (!el) return;
      const r = el.getBoundingClientRect();
      const progress = Math.max(-1, Math.min(1, (window.innerHeight * 0.5 - (r.top + r.height * 0.5)) / window.innerHeight));
      el.style.setProperty('--drift', String(progress));
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    update();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, []);

  const centres = [0, 1, 2, 3, 4].map((c) => {
    const pool = study.patches.filter((p) => p.center === c);
    const runs = study.runs.filter((r) => r.protocol === 'LOCO' && r.center === c && r.model === 'phikon' && r.strategy === 'raw_linear');
    return {
      c,
      id: samples[c],
      deltaE: study.centres[c]?.delta_e_from_c0 ?? 0,
      count: pool.length,
      tumour: pool.filter((p) => p.label === 1).length,
      acc: runs.length ? avg(runs.map((r) => r.accuracy)) : 0,
    };
  });

  const maxDelta = Math.max(...centres.map((x) => x.deltaE), 1);
  const current = centres[active];

  return (
    <section id="stain-horizon" className="stain-horizon" aria-label="Five hospital centres chromatic comparison">
      <div className="container sh-head">
        <div>
          <small className="sh-eyebrow">Chromatic domain spectrum · Real H&amp;E patches</small>
          <h2>
            Five hospitals.<br />
            <em>One colour drift.</em>
          </h2>
        </div>
        <p className="sh-lead">
          Each glass specimen below comes from a separate hospital centre in the pilot. Hover or select any site to
          compare its measured colour distance (CIE76 ΔE) from Centre 0 and held-out accuracy.
        </p>
      </div>

      <div className="sh-track" ref={trackRef}>
        {centres.map((item, i) => {
          const isHot = active === i;
          return (
            <button
              key={item.c}
              type="button"
              className={`sh-slide ${isHot ? 'is-hot' : ''}`}
              style={{ '--idx': i - 2 } as React.CSSProperties}
              aria-pressed={isHot}
              onMouseEnter={() => setActive(i)}
              onFocus={() => setActive(i)}
              onClick={() => {
                setActive(i);
                follow(item.id);
                saveExploreState({ center: item.c });
              }}
            >
              <div className="sh-glass">
                <img src={photo(item.id)} alt={`Real tissue sample from Centre ${item.c}`} />
                <span className="sh-tag">C{item.c}</span>
              </div>
              <div className="sh-meta">
                <strong>ΔE {item.deltaE.toFixed(1)}</strong>
                <div className="sh-bar">
                  <i style={{ width: `${Math.max(8, (item.deltaE / maxDelta) * 100)}%` }} />
                </div>
                <small>{pct(item.acc)} held-out</small>
              </div>
            </button>
          );
        })}
      </div>

      <div className="container sh-readout">
        <div>
          <span className="sh-readout-label">Selected domain · Centre {current.c}</span>
          <strong>
            #{current.id} — {current.count} sampled patches ({current.tumour} tumour) · ΔE vs C0:{' '}
            {current.deltaE.toFixed(1)}
          </strong>
        </div>
        <div className="sh-actions">
          <Link
            viewTransition
            to={`/preprocessing?id=${current.id}`}
            onMouseEnter={() => preloadRoute('/preprocessing')}
            onClick={() => follow(current.id)}
          >
            <span>Compare stains</span>
            <ArrowUpRight size={14} />
          </Link>
          <Link
            viewTransition
            to={`/cross-centre?center=${current.c}`}
            onMouseEnter={() => preloadRoute('/cross-centre')}
            onClick={() => saveExploreState({ center: current.c })}
          >
            <span>Hold out C{current.c}</span>
            <ArrowUpRight size={14} />
          </Link>
        </div>
      </div>
    </section>
  );
}

/**
 * Dramatic Warm Ivory editorial inhale with scroll-linked kinetic display lines
 * separating the dark Results Reveal from the dark 3D-tilt Flagship Gateway.
 */
export function ManifestoBand({ study }: { study?: Study }) {
  const ref = useRef<HTMLElement>(null);

  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;
    let raf = 0;
    const update = () => {
      raf = 0;
      const el = ref.current;
      if (!el) return;
      const r = el.getBoundingClientRect();
      const p = Math.max(-1, Math.min(1, (window.innerHeight * 0.5 - (r.top + r.height * 0.5)) / window.innerHeight));
      el.style.setProperty('--shift', String(p));
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    update();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, []);

  const totalPatches = study?.patches.length ?? 1200;
  const peakAuroc = study
    ? Math.max(
        ...study.runs
          .filter((r) => r.protocol === 'LOCO' && r.center === 2 && r.model === 'phikon')
          .map((r) => r.auroc)
      )
    : null;

  return (
    <section ref={ref} className="manifesto-band" aria-label="Research thesis">
      <div className="manifesto-lines" aria-hidden="true">
        <span className="mf-line mf-a">One tissue.</span>
        <span className="mf-line mf-b">
          <em>Five hospitals.</em>
        </span>
        <span className="mf-line mf-c">One question.</span>
      </div>

      <div className="container manifesto-bottom">
        <p className="manifesto-statement">
          When the staining chemistry, optics, and hospital workflow shift beneath a frozen pathology model, what
          actually survives — and how little labelled tissue does it take to adapt?
        </p>

        <div className="manifesto-ledger">
          <div>
            <strong>{totalPatches.toLocaleString()}</strong>
            <span>Matched pilot patches</span>
          </div>
          <div>
            <strong>5</strong>
            <span>Hospital centres (C0–C4)</span>
          </div>
          <div>
            <strong>3</strong>
            <span>Independent random seeds</span>
          </div>
          <div>
            <strong>{peakAuroc ? peakAuroc.toFixed(3) : '—'}</strong>
            <span>Peak C2 AUROC (Phikon)</span>
          </div>
        </div>
      </div>
    </section>
  );
}
