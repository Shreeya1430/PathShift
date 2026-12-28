import {useState,useEffect} from 'react'
import {Study,Run,models,names,pct,photo} from '../lib/study'
import {Follow,useSpecimen} from './Specimen'
import {Link} from 'react-router-dom'

type Cases=Record<string,Record<number,number>>
let cache:Promise<Cases>|undefined
const outcomes=['All predictions','False positives','False negatives','Correct','Uncertain · 40–60%','Errors · ≥90% confidence']
export function Mistakes({d,run,cell}:{d:Study,run:Run,cell:number}){
 const id=useSpecimen(),[cases,set]=useState<Cases>(),[failed,fail]=useState(false)
 const [outcome,filter]=useState(0),[truth,label]=useState(-1),[chosen,pick]=useState<number|null>(null)
 useEffect(()=>{cache??=fetch('/study/cases.json').then(r=>r.json());cache.then(set).catch(()=>fail(true))},[])
 useEffect(()=>{filter(0);label(-1);pick(null)},[cell,run.id,id])
 const scores=cases?.[run.id]
 if(!scores)return <p>{failed?'Saved prediction file unavailable.':'Opening prediction records…'}</p>
 const peers=models.map(m=>d.runs.find(r=>r.model===m&&r.center===run.center&&r.protocol===run.protocol&&r.strategy===run.strategy&&r.seed===run.seed))
 const pool=d.patches.filter(p=>{
 const v=scores[p.image_id],pred=Number(v>=.5),bad=pred!==p.label
 return Number.isFinite(v)&&(truth===-1||truth===p.label)&&(cell<0||2*p.label+pred===cell)&&
 [true,bad&&pred===1,bad&&pred===0,!bad,v>=.4&&v<=.6,bad&&Math.max(v,1-v)>=.9][outcome]
 })
 const selection=chosen??id
 const item=selection===null?pool[0]:pool.find(p=>p.image_id===selection)
 const score=item?scores[item.image_id]:0
 return <section id="mistakes" className="mistakes"><small>Held-out predictions · {run.protocol} · C{run.center} · {run.model} · {run.strategy} · seed {run.seed}</small>
 <h3>Where does the model <em>struggle?</em></h3>
 <div className="filters"><select aria-label="Prediction outcome" value={outcome} onChange={e=>{filter(+e.target.value);pick(null)}}>{outcomes.map((x,i)=><option key={i} value={i}>{x}</option>)}</select>
 <select aria-label="Ground truth" value={truth} onChange={e=>{label(+e.target.value);pick(null)}}><option value="-1">Both classes</option><option value="0">No tumour</option><option value="1">Tumour</option></select>
 <span>{pool.length} patches {cell>=0?'· restricted to selected matrix cell':''}</span></div>
 <div className="caseBook"><div className="film">{pool.map(p=><button key={p.image_id} title={'Patch '+p.image_id} aria-pressed={p===item} onClick={()=>pick(p.image_id)}><img loading="lazy" src={photo(p.image_id)} alt={'Inspect patch '+p.image_id}/></button>)}</div>
 {item?<div className="caseInfo" key={item.image_id}><img src={photo(item.image_id)} alt="Original patch"/>
 <strong>#{item.image_id} · C{item.center} · slide {item.slide}</strong>
 <p>Truth · {item.label?'Tumour':'No tumour'}<br/>Predicted · {score>=.5?'Tumour':'No tumour'}</p>
 <small>Predicted tumour probability · same fold and seed</small>
 {peers.map((r,i)=><div key={i}>{names[i]} · {r?pct(cases?.[r.id]?.[item.image_id]??NaN):'Unavailable'}</div>)}
 <Follow id={item.image_id}/> <Link viewTransition to={'/dataset?id='+item.image_id}>Inspect ↗</Link>
 </div>:<p>{!pool.length?'No cases match these filters.':selection!==null&&scores[selection]===undefined?'This specimen is outside the selected test fold. Choose its centre under LOCO or inspect another case.':'The selected specimen is outside these filters. Select another patch to inspect.'}</p>}</div>
 <small>Threshold 0.5. Confidence is the probability assigned to the predicted class. These scores do not explain why an error occurred.</small></section>
}
