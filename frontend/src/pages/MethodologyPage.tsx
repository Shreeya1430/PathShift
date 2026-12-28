import { Link } from 'react-router-dom';
import { Trace } from '../components/Atlas';

export function MethodologyPage() {
  return (
    <div className="container sheet">
      <span className="kicker">Interactive research architecture</span>
      <h1 className="page-title">
        From patch to <em>prediction.</em>
      </h1>
      <p className="page-lead">
        Press <strong>Trace a sample</strong> to watch a genuine tissue patch travel through preprocessing, frozen
        encoding, adaptation, and held-out evaluation — or switch to <strong>Overview</strong> to read every leakage
        barrier in order.
      </p>

      {/* Single authoritative interactive pipeline (removes duplicate static 6-box grid) */}
      <Trace />

      <div className="chapter-bridge">
        <div>
          <small>Local model status · Verified offline checkpoints</small>
          <strong>Phikon, ResNet-50, DenseNet-121, CONCH &amp; UNI</strong>
        </div>
        <Link viewTransition to="/lab">Inspect encoders in Model Lab →</Link>
      </div>
    </div>
  );
}
