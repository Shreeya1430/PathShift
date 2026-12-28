import { Link } from 'react-router-dom';
import { Budget } from '../components/StudyFigures';
import { useStudy } from '../lib/study';

export function FewShotPage() {
  const { study, waiting } = useStudy();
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

      {study ? <Budget d={study} /> : waiting}

      <div className="chapter-bridge">
        <div>
          <small>Continue exploring</small>
          <strong>Export support IDs or inspect full-budget errors</strong>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem' }}>
          <a href="/study/metrics.csv" download>Export CSV ↓</a>
          <Link viewTransition to="/results">Open Results →</Link>
        </div>
      </div>
    </div>
  );
}
