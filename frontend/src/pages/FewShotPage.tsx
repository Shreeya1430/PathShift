import { useSearchParams } from 'react-router-dom';
import { Budget } from '../components/StudyFigures';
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

  return (
    <div className="container sheet">
      <span className="kicker">Label budgets · Saved pilot</span>
      <h1 className="page-title">
        Learning with <em>less.</em>
      </h1>
      <p className="page-lead">
        Each increase in K retains the examples already drawn for that seed, isolating how quickly frozen features
        adapt to unseen Centre 2 when labelled tissue is scarce.
      </p>

      <div className="fewshot-questions">
        <div><small>Question 01</small><span>What happens with a single example per class?</span></div>
        <div><small>Question 02</small><span>How quickly does accuracy stabilise across seeds?</span></div>
        <div><small>Question 03</small><span>Why are slide budgets blocked in this pilot?</span></div>
      </div>

      {study ? <Budget d={study} initial={initialModel} budget={initialK} /> : waiting}

      <ContextBridge
        eyebrow="Continue exploring label efficiency"
        title="Compare full-budget models or inspect cross-centre failure modes"
        description="Download raw patch-budget support IDs or move directly into hospital-by-hospital transfer analysis."
        actions={[
          { to: '/experiments', label: 'Compare available model results', primary: true },
          { to: '/cross-centre', label: 'Cross-centre Analysis' },
          { to: '/study/metrics.csv', label: 'Export CSV', download: true },
        ]}
      />
    </div>
  );
}
