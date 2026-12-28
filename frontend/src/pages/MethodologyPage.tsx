import { Trace } from '../components/Atlas';
import { ContextBridge } from '../components/ContextBridge';
import { AmbientField } from '../components/AmbientField';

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

      {/* Single authoritative interactive pipeline framed by subtle GLSL caustics */}
      <div className="ps-shader-frame ps-shader-section">
        <AmbientField intensity={0.6} />
        <div className="ps-shader-content">
          <Trace />
        </div>
      </div>

      <ContextBridge
        eyebrow="Put the pipeline to work"
        title="Inspect encoders, configure an experiment, or trace the replication commands"
        description="Every stage above connects directly to its working research tool."
        actions={[
          { to: '/lab', label: 'Open Model Laboratory', primary: true },
          { to: '/studio', label: 'Experiment Studio' },
          { to: '/docs', label: 'Reproducibility guide' },
        ]}
      />
    </div>
  );
}
