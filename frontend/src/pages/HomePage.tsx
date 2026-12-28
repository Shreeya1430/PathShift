import { useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight } from 'lucide-react';
import { Dive } from '../components/Dive';
import { photo, samples } from '../lib/study';

const JOURNEY_PORTALS = [
  {
    num: '01',
    to: '/dataset',
    title: 'Specimen Archive',
    desc: 'Browse the five-centre pilot as a contact sheet, spatial gallery, or side-by-side comparison.',
    img: photo(samples[0]),
  },
  {
    num: '02',
    to: '/preprocessing',
    title: 'Stain Workstation',
    desc: 'Inspect Macenko, Reinhard, and augmentation side by side with linked loupes and histograms.',
    img: photo(samples[1]),
  },
  {
    num: '03',
    to: '/results',
    title: 'Results Observatory',
    desc: 'Explore ROC curves, interactive confusion matrices, decision thresholds, and error cases.',
    img: photo(samples[2]),
  },
  {
    num: '04',
    to: '/methodology',
    title: 'Interactive Methodology',
    desc: 'Trace a single patch step by step through frozen encoding, adaptation, and held-out testing.',
    img: photo(samples[3]),
  },
];

export function HomePage() {
  const [model, setModel] = useState(0);
  const [budget, setBudget] = useState(4);

  const openIndex = () => {
    const dlg = document.querySelector('dialog.index') as HTMLDialogElement | null;
    dlg?.showModal();
  };

  return (
    <div className="story">
      {/* Preserved opening 3D glass slide → microscope → cells → optics → 5 centres → grid → PCA → K-shot */}
      <Dive onModel={setModel} onBudget={setBudget} />

      {/* Non-repeating Journey Gateway — hands off cleanly to dedicated pages without duplicating Results or Directory */}
      <section className="journey-gate" id="next-chapter" data-model={model} data-budget={budget}>
        <div className="container">
          <small className="gate-kicker">End of opening dive · Choose where to continue</small>
          <h2>
            Follow the <em>next chapter.</em>
          </h2>
          <p className="journey-gate-lead">
            Each destination below owns a single interactive instrument — no repeated tables, no duplicated previews.
            If you followed a specimen above, it stays with you across every route.
          </p>

          <div className="gate-grid">
            {JOURNEY_PORTALS.map((portal) => (
              <Link key={portal.to} viewTransition to={portal.to} className="gate-card">
                <div>
                  <span className="gate-num">CHAPTER {portal.num}</span>
                  <strong>
                    {portal.title} <ArrowUpRight size={19} style={{ verticalAlign: 'middle' }} />
                  </strong>
                  <p>{portal.desc}</p>
                </div>
                <div className="gate-thumb">
                  <img src={portal.img} alt={portal.title} />
                </div>
              </Link>
            ))}
          </div>

          <div className="gate-actions">
            <Link viewTransition to="/few-shot">
              Continue to Learning with less ({budget} / class) →
            </Link>
            <button type="button" onClick={openIndex}>
              Browse all 13 destinations
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
