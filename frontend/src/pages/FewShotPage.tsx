import {Budget} from '../components/StudyFigures'
import {useStudy} from '../lib/study'
export function FewShotPage(){const {study,waiting}=useStudy();return <div className="container sheet"><span className="kicker">Label budgets / saved pilot</span><h1 className="page-title">Learning with less</h1><p>Each increase in K keeps the examples already selected for that seed. Patches from one slide can recur within a training set. Patients in the test centre remain separate.</p>{study?<Budget d={study}/>:waiting}<a href="/study/metrics.csv" download>Export metrics and support IDs ↓</a></div>}
