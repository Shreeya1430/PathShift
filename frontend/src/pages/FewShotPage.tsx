import { useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Budget } from '../components/StudyFigures';
import { FewShotLocoLab } from '../components/FewShotLocoLab';
import { ContextBridge } from '../components/ContextBridge';
import { useStudy } from '../lib/study';
import { readExploreState } from '../lib/navigation';

export function FewShotPage() {
  const { study, waiting } = useStudy();
  const [params] = useSearchParams();
  const fallback = readExploreState();
  const kParam = Number(params.get('k'));
  const modelParam = Number(params.get('model'));
  const initialK = [1, 2, 4, 8, 16, 32].includes(kParam) ? kParam : fallback.budget;
  const initialModel = Number.isInteger(modelParam) && modelParam >= 0 && modelParam <= 2 ? modelParam : fallback.modelIdx;
  const [protocol, setProtocol] = useState<'loco' | 'fixed'>(params.get('protocol') === 'fixed' ? 'fixed' : 'loco');

  return (
    <div className="container sheet">
      <span className="kicker">Patch-level label budgets · Two distinct protocols</span>
      <h1 className="page-title">
        Learning with <em>less.</em>
      </h1>
      <p className="page-lead">
        {protocol === 'loco'
          ? 'Protocol B evaluates nested few-shot linear probes across all five held-out hospital centres (270 verified runs, 64,800 predictions). Separate from the fixed-split pilot and slide-level MIL.'
          : 'Protocol A preserves the original fixed-split pilot (581 training patches evaluated on Centre 2 only, 54 runs). Do not merge these scores with Protocol B.'}
      </p>

      <div className="pill-row" role="tablist" aria-label="Few-shot evaluation protocol" style={{ margin: '1.5rem 0 2rem' }}>
        <button type="button" role="tab" aria-selected={protocol === 'loco'} aria-pressed={protocol === 'loco'} onClick={() => setProtocol('loco')}>
          Five-centre LOCO (Protocol B · 270 runs)
        </button>
        <button type="button" role="tab" aria-selected={protocol === 'fixed'} aria-pressed={protocol === 'fixed'} onClick={() => setProtocol('fixed')}>
          Fixed split · C2 only (Protocol A · 54 runs)
        </button>
      </div>

      {protocol === 'loco' ? (
        <FewShotLocoLab initialK={initialK} initialModel={initialModel} />
      ) : (
        <>
          <div className="fewshot-questions">
            <div><small>Protocol A</small><span>581 source patches → Centre 2 only (240 test patches)</span></div>
            <div><small>Sampling unit</small><span>Patches per class (nested, seeds 42 / 123 / 2024)</span></div>
            <div><small>Slide-level status</small><span>Blocked — 0 verified negative whole slides in pilot</span></div>
          </div>
          {study ? <Budget d={study} initial={initialModel} budget={initialK} /> : waiting}
        </>
      )}

      <ContextBridge
        eyebrow="Continue exploring label efficiency"
        title="Compare full-budget models or inspect cross-centre failure modes"
        description="Download raw patch-budget support IDs or move directly into hospital-by-hospital transfer analysis."
        actions={[
          { to: '/experiments', label: 'Compare available model results', primary: true },
          { to: '/cross-centre', label: 'Cross-centre Analysis' },
          { to: '/study/metrics.csv', label: 'Export Protocol A CSV', download: true },
        ]}
      />
    </div>
  );
}
