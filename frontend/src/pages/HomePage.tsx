import { useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, ArrowUpRight } from 'lucide-react';
import { Dive } from '../components/Dive';
import { AmbientField } from '../components/AmbientField';
import { AnimatedMetric } from '../components/AnimatedMetric';
import { StainHorizon, ManifestoBand } from '../components/HomeShowpieces';
import { avg, models, names, pct, photo, samples, sd, useStudy } from '../lib/study';
import { preloadRoute, readExploreState } from '../lib/navigation';

export function HomePage() {
  const initial = readExploreState();
  const { study } = useStudy();
  const [model, setModel] = useState(initial.modelIdx);
  const [budget, setBudget] = useState(initial.budget);
  const [revealIdx, setRevealIdx] = useState(0);
  const [gateIdx, setGateIdx] = useState(0);
  const tiltRef = useRef<HTMLDivElement>(null);

  const handleTiltMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = tiltRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const nx = (e.clientX - r.left) / r.width;
    const ny = (e.clientY - r.top) / r.height;
    el.style.setProperty('--rx', `${(0.5 - ny) * 10}deg`);
    el.style.setProperty('--ry', `${(nx - 0.5) * 12}deg`);
    el.style.setProperty('--gx', `${nx * 100}%`);
    el.style.setProperty('--gy', `${ny * 100}%`);
  };

  const handleTiltLeave = () => {
    const el = tiltRef.current;
    if (!el) return;
    el.style.setProperty('--rx', '0deg');
    el.style.setProperty('--ry', '0deg');
    el.style.setProperty('--gx', '50%');
    el.style.setProperty('--gy', '50%');
  };

  const openIndex = () => {
    const dlg = document.querySelector('dialog.index') as HTMLDialogElement | null;
    dlg?.showModal();
  };

  // Compute three genuinely verified editorial reveals from saved pilot data
  const reveals = useMemo(() => {
    if (!study) return [];
    const centres = [0, 1, 2, 3, 4];
    const locoLin = centres.map((c) =>
      avg(study.runs.filter((r) => r.protocol === 'LOCO' && r.model === 'phikon' && r.strategy === 'raw_linear' && r.center === c).map((r) => r.accuracy))
    );
    const locoAdp = centres.map((c) =>
      avg(study.runs.filter((r) => r.protocol === 'LOCO' && r.model === 'phikon' && r.strategy === 'raw_adapter' && r.center === c).map((r) => r.accuracy))
    );
    const worstLin = Math.min(...locoLin);
    const worstAdp = Math.min(...locoAdp);
    const worstIdx = locoLin.indexOf(worstLin);

    const oodMeans = models.map((m) =>
      avg(study.runs.filter((r) => r.protocol === 'LOCO' && r.model === m && r.strategy === 'raw_linear' && r.center === 2).map((r) => r.accuracy))
    );
    const oodAuroc = models.map((m) =>
      avg(study.runs.filter((r) => r.protocol === 'LOCO' && r.model === m && r.strategy === 'raw_linear' && r.center === 2).map((r) => r.auroc))
    );

    const ks = [1, 2, 4, 8, 16, 32];
    const kCurve = ks.map((k) => avg(study.few.filter((r) => r.model === 'phikon' && r.k === k).map((r) => r.accuracy)));
    const kSd = ks.map((k) => sd(study.few.filter((r) => r.model === 'phikon' && r.k === k).map((r) => r.accuracy)));

    return [
      {
        id: 'worst-centre',
        kicker: 'Finding 01 · Five-centre worst-case shift',
        figure: `+${((worstAdp - worstLin) * 100).toFixed(1)} pp`,
        metric: <AnimatedMetric value={(worstAdp - worstLin) * 100} decimals={1} prefix="+" suffix=" pp" />,
        headline: 'Lightweight adaptation lifts the hardest hospital.',
        detail: `Across leave-one-centre-out folds (3 seeds, raw Phikon), worst-centre mean accuracy rose from ${pct(worstLin)} (C${worstIdx}) with a linear probe to ${pct(worstAdp)} with a residual adapter.`,
        cta: { to: `/cross-centre?center=${worstIdx}`, label: 'Inspect five-centre analysis' },
        chart: 'centres' as const,
        data: { centres, locoLin, locoAdp },
      },
      {
        id: 'ood-c2',
        kicker: 'Finding 02 · Held-out Centre 2 transfer',
        figure: oodAuroc[0].toFixed(3),
        metric: <AnimatedMetric value={oodAuroc[0]} decimals={3} />,
        headline: 'Pathology pretraining separates unseen tumour patches.',
        detail: `On held-out Centre 2 (3 seeds, raw linear probe), Phikon reaches ${pct(oodMeans[0])} accuracy and ${oodAuroc[0].toFixed(3)} AUROC compared with ${pct(oodMeans[1])} (ResNet-50) and ${pct(oodMeans[2])} (DenseNet-121).`,
        cta: { to: `/results?model=${model}`, label: 'Explore ROC & confusion matrix' },
        chart: 'models' as const,
        data: { oodMeans, oodAuroc },
      },
      {
        id: 'few-shot',
        kicker: 'Finding 03 · Protocol A fixed-split C2 patch budget',
        figure: `${pct(kCurve[0])} → ${pct(kCurve[5])}`,
        metric: (
          <>
            <AnimatedMetric value={kCurve[0] * 100} decimals={1} suffix="%" /> →{' '}
            <AnimatedMetric value={kCurve[5] * 100} decimals={1} suffix="%" />
          </>
        ),
        headline: 'Performance climbs sharply from one to thirty-two patches per class.',
        detail: `Protocol A fixed split (Centre 2 only, seeds 42/123/2024, Phikon raw linear). See Few-shot Learning for the full 5-centre LOCO Protocol B benchmark (270 runs, 64,800 predictions). Slide-level evaluation remains withheld.`,
        cta: { to: `/few-shot?k=${budget}&model=${model}`, label: 'Open five-centre LOCO few-shot' },
        chart: 'curve' as const,
        data: { ks, kCurve, kSd },
      },
    ];
  }, [study, model, budget]);

  const activeReveal = reveals[revealIdx];

  const destinations = [
    {
      num: '01',
      label: 'Explore tissue',
      to: '/dataset',
      title: 'Dataset Explorer',
      desc: 'Browse real H&E patches from five hospital centres in contact-sheet, spatial, and comparison modes.',
      img: photo(samples[0]),
    },
    {
      num: '02',
      label: 'Compare staining',
      to: '/preprocessing',
      title: 'Stain Laboratory',
      desc: 'Examine Macenko, Reinhard, and seeded stain augmentation with linked loupes and RGB histograms.',
      img: photo(samples[1]),
    },
    {
      num: '03',
      label: 'Examine models',
      to: `/lab?model=${models[model]}`,
      title: 'Model Laboratory',
      desc: `Inspect frozen ${names[model]} features and run real PyTorch tumour inference on held-out or uploaded images.`,
      img: photo(samples[3]),
    },
    {
      num: '04',
      label: 'Investigate experiments',
      to: `/cross-centre?center=${initial.center}`,
      title: 'Cross-centre & Few-shot',
      desc: 'Move any hospital into the held-out position and vary labelled budgets across matched seeds.',
      img: photo(samples[2]),
    },
    {
      num: '05',
      label: 'Discover results',
      to: `/results?model=${model}`,
      title: 'Results Observatory',
      desc: 'Inspect ROC curves, interactive confusion matrices, decision thresholds, and error cases.',
      img: photo(samples[4]),
    },
    {
      num: '06',
      label: 'Read the research',
      to: '/research',
      title: 'Brief, Methodology & Docs',
      desc: 'Follow the central research question, interactive pipeline trace, and copyable replication commands.',
      img: photo(samples[0]),
    },
  ];

  const activeDest = destinations[gateIdx] || destinations[0];

  return (
    <div className="story">
      {/* Preserved opening 3D glass slide → microscope → cells → optics → 5 centres → grid → PCA → K-shot */}
      <Dive onModel={setModel} onBudget={setBudget} />

      {/* Kinetic Five-Hospital Chromatic Film Strip (genuine ΔE shift vs C0) */}
      {study && <StainHorizon study={study} />}

      {/* SCENE H — Cinematic Verified Results Reveal with live GLSL phase-contrast caustics */}
      {activeReveal && (
        <section className="results-reveal ps-shader-section" aria-label="Key verified findings">
          <AmbientField intensity={0.95} />
          <div className="container ps-shader-content">
            <div className="reveal-head">
              <div>
                <small className="reveal-eyebrow">Verified pilot evidence · Three-seed averages</small>
                <h2>
                  What the data <em>actually shows.</em>
                </h2>
              </div>
              <div className="reveal-tabs" role="tablist" aria-label="Select research finding">
                {['Worst centre', 'OOD transfer', 'Label budget'].map((label, i) => (
                  <button
                    key={label}
                    type="button"
                    role="tab"
                    aria-selected={revealIdx === i}
                    onClick={() => setRevealIdx(i)}
                  >
                    0{i + 1} · {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="reveal-stage" key={activeReveal.id}>
              <div className="reveal-copy">
                <small>{activeReveal.kicker}</small>
                <strong className="reveal-figure">{activeReveal.metric}</strong>
                <h3>{activeReveal.headline}</h3>
                <p>{activeReveal.detail}</p>
                <Link
                  viewTransition
                  to={activeReveal.cta.to}
                  className="reveal-cta"
                  onMouseEnter={() => preloadRoute(activeReveal.cta.to)}
                >
                  <span>{activeReveal.cta.label}</span>
                  <ArrowUpRight size={16} />
                </Link>
              </div>

              <div className="reveal-visual">
                {activeReveal.chart === 'centres' && activeReveal.data.centres && (
                  <svg viewBox="0 0 460 270" className="reveal-chart" role="img" aria-label="Linear probe vs adapter accuracy across five centres">
                    {[0.6, 0.7, 0.8, 0.9, 1.0].map((v) => {
                      const y = 225 - ((v - 0.6) / 0.4) * 185;
                      return (
                        <g key={v}>
                          <line x1="48" x2="438" y1={y} y2={y} stroke="rgba(248,245,239,0.14)" strokeWidth="1" />
                          <text x="40" y={y + 4} textAnchor="end" fill="#c9b8ae" fontSize="11" fontFamily="Aptos, Arial">
                            {(v * 100).toFixed(0)}%
                          </text>
                        </g>
                      );
                    })}
                    {activeReveal.data.centres.map((c, i) => {
                      const gx = 78 + i * 74;
                      const hLin = Math.max(4, ((activeReveal.data.locoLin[i] - 0.6) / 0.4) * 185);
                      const hAdp = Math.max(4, ((activeReveal.data.locoAdp[i] - 0.6) / 0.4) * 185);
                      return (
                        <g key={c}>
                          <rect x={gx - 18} y={225 - hLin} width="16" height={hLin} fill="rgba(230,183,196,0.42)" />
                          <rect x={gx + 2} y={225 - hAdp} width="16" height={hAdp} fill="#D98274" />
                          <text x={gx + 10} y={225 - hAdp - 6} textAnchor="middle" fill="#F8F5EF" fontSize="9.5" fontFamily="Aptos, Arial">
                            {(activeReveal.data.locoAdp[i] * 100).toFixed(0)}%
                          </text>
                          <text x={gx} y="248" textAnchor="middle" fill="#f8f5ef" fontSize="12" fontFamily="Aptos, Arial">
                            C{c}
                          </text>
                        </g>
                      );
                    })}
                    <g transform="translate(260,18)" fontSize="11" fontFamily="Aptos, Arial" fill="#e6d6c8">
                      <rect x="0" y="-8" width="10" height="10" fill="rgba(230,183,196,0.42)" />
                      <text x="16" y="1">Linear</text>
                      <rect x="74" y="-8" width="10" height="10" fill="#D98274" />
                      <text x="90" y="1">Adapter</text>
                    </g>
                  </svg>
                )}

                {activeReveal.chart === 'models' && activeReveal.data.oodMeans && (
                  <svg viewBox="0 0 460 270" className="reveal-chart" role="img" aria-label="Centre 2 held-out accuracy by encoder">
                    {names.map((n, i) => {
                      const y = 66 + i * 64;
                      const w = Math.max(8, activeReveal.data.oodMeans[i] * 290);
                      const col = i === 0 ? '#D98274' : i === 1 ? '#C9AE80' : '#87927B';
                      return (
                        <g key={n}>
                          <text x="14" y={y + 18} fill="#f8f5ef" fontSize="13" fontFamily="Times New Roman, serif">
                            {n}
                          </text>
                          <rect x="115" y={y} width="290" height="24" fill="rgba(248,245,239,0.08)" />
                          <rect x="115" y={y} width={w} height="24" fill={col} />
                          <text x="415" y={y + 17} fill="#f8f5ef" fontSize="12" fontFamily="Aptos, Arial">
                            {pct(activeReveal.data.oodMeans[i])}
                          </text>
                          <text x="115" y={y + 40} fill="#ccb9ae" fontSize="10" fontFamily="Aptos, Arial">
                            AUROC {activeReveal.data.oodAuroc[i].toFixed(3)} · raw linear · C2
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                )}

                {activeReveal.chart === 'curve' && activeReveal.data.ks && (
                  <svg viewBox="0 0 460 270" className="reveal-chart" role="img" aria-label="Phikon few-shot patch accuracy curve">
                    {[0.4, 0.6, 0.8, 1.0].map((v) => {
                      const y = 225 - ((v - 0.4) / 0.6) * 185;
                      return (
                        <g key={v}>
                          <line x1="50" x2="432" y1={y} y2={y} stroke="rgba(248,245,239,0.14)" strokeWidth="1" />
                          <text x="42" y={y + 4} textAnchor="end" fill="#c9b8ae" fontSize="11" fontFamily="Aptos, Arial">
                            {(v * 100).toFixed(0)}%
                          </text>
                        </g>
                      );
                    })}
                    <polyline
                      fill="none"
                      stroke="#D98274"
                      strokeWidth="2.8"
                      points={activeReveal.data.ks
                        .map((_, i) => `${68 + i * 68},${225 - ((activeReveal.data.kCurve[i] - 0.4) / 0.6) * 185}`)
                        .join(' ')}
                    />
                    {activeReveal.data.ks.map((k, i) => {
                      const cx = 68 + i * 68;
                      const cy = 225 - ((activeReveal.data.kCurve[i] - 0.4) / 0.6) * 185;
                      return (
                        <g key={k}>
                          <circle cx={cx} cy={cy} r="9" fill="#D98274" fillOpacity="0.22" />
                          <circle cx={cx} cy={cy} r="4.8" fill="#F8F5EF" stroke="#722D43" strokeWidth="2" />
                          <text x={cx} y={cy - 12} textAnchor="middle" fill="#E6B7C4" fontSize="10" fontFamily="Aptos, Arial">
                            {(activeReveal.data.kCurve[i] * 100).toFixed(0)}%
                          </text>
                          <text x={cx} y="248" textAnchor="middle" fill="#f8f5ef" fontSize="11" fontFamily="Aptos, Arial">
                            K={k}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                )}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Dramatic Warm Ivory Editorial Inhale separating dark Results Reveal from dark Gateway */}
      <ManifestoBand study={study} />

      {/* SCENE I — Final Editorial Interactive Gateway with 3D tilt specimen preview */}
      <section className="flagship-gateway ps-shader-section" id="next-chapter" data-model={model} data-budget={budget}>
        <AmbientField intensity={0.65} />
        <div className="container ps-shader-content">
          <div className="fg-header">
            <div>
              <small className="gate-kicker">Continue exploring · 13 interactive chapters</small>
              <h2>
                Where would you like to <em>go next?</em>
              </h2>
            </div>
            <button type="button" className="fg-atlas-trigger" onClick={openIndex}>
              <span>Open full atlas</span>
              <ArrowUpRight size={15} />
            </button>
          </div>

          <div className="fg-layout">
            <nav className="fg-list" aria-label="Platform destinations">
              {destinations.map((dest, i) => (
                <Link
                  key={dest.to}
                  viewTransition
                  to={dest.to}
                  className={`fg-row ${gateIdx === i ? 'is-active' : ''}`}
                  onMouseEnter={() => {
                    setGateIdx(i);
                    preloadRoute(dest.to);
                  }}
                  onFocus={() => {
                    setGateIdx(i);
                    preloadRoute(dest.to);
                  }}
                >
                  <span className="fg-num">{dest.num}</span>
                  <span className="fg-label">{dest.label}</span>
                  <ArrowRight className="fg-arrow" size={18} aria-hidden />
                </Link>
              ))}
            </nav>

            <div className="fg-preview" key={activeDest.num}>
              <div
                ref={tiltRef}
                className="fg-preview-frame fg-tilt-card"
                onPointerMove={handleTiltMove}
                onPointerLeave={handleTiltLeave}
              >
                <img src={activeDest.img} alt={activeDest.title} />
                <div className="fg-tilt-sheen" aria-hidden="true" />
                <div className="fg-preview-overlay" />
                <span className="fg-preview-index">{activeDest.num} / 06</span>
              </div>
              <div className="fg-preview-copy">
                <small>{activeDest.label}</small>
                <h3>{activeDest.title}</h3>
                <p>{activeDest.desc}</p>
                <Link
                  viewTransition
                  to={activeDest.to}
                  onMouseEnter={() => preloadRoute(activeDest.to)}
                  className="fg-enter"
                >
                  <span>Enter {activeDest.title}</span>
                  <ArrowUpRight size={15} />
                </Link>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
