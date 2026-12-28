import {useEffect,useState} from 'react'
import {Link} from 'react-router-dom'
import {Study,Run,models,names,avg,pct,photo,samples} from '../lib/study'
import {Follow,follow} from './Specimen'
export function Orbit({d,bb,c,select,method='raw_linear',seed}:{d:Study,bb:number,c:number,select:(v:number)=>void,method?:string,seed?:number}){
 const [numbers,table]=useState(false),[peer,compare]=useState(-1)
 const rows=d.runs.filter(x=>x.protocol==='LOCO'&&(!seed||x.seed===seed)&&x.strategy===method)
 const results=(j:number,i:number)=>rows.filter(x=>x.model===models[j]&&x.center===i)
 const score=(j:number,i:number)=>avg(results(j,i).map(x=>x.accuracy))
 const low=Math.min(...samples.map((_,i)=>score(bb,i)))
 const selected=results(bb,c),patches=d.patches.filter(x=>x.center===c)
 const rest=[0,1,2,3,4].filter(i=>i!==c)
 return <section className="foldStage">
 <div className="foldCaption"><small>Leave one centre out · {seed?'Seed '+seed:'Three-seed mean'} · {method.replace(/_/g,' ')}</small><button onClick={()=>table(!numbers)}>{numbers?'Show slides':'Compare numbers'}</button></div>
 <div className="foldScene">
 {numbers?<div className="heat">{models.map((m,j)=><div key={m}><b>{names[j]}</b>{samples.map((_,i)=><button key={i} aria-pressed={i===c} onClick={()=>select(i)} style={{background:'rgba(245,173,151,'+(.08+.5*score(j,i))+')'}}>C{i}<br/>{pct(score(j,i))}</button>)}</div>)}<p>Accuracy by encoder and held-out centre. Lighter cells indicate higher accuracy.</p></div>:
 <div className="orbit"><svg viewBox="0 0 100 60" preserveAspectRatio="none" aria-hidden>{[13,37,61,85].map(x=><path key={x} d={'M'+x+' 12 Q'+x+' 35 50 43'}/>)}</svg>
 {samples.map((id,i)=><button key={id} aria-label={'Hold out centre '+i} aria-pressed={i===c} onClick={()=>select(i)} style={{left:(c===i?50:13+rest.indexOf(i)*24)+'%',top:c===i?'72%':'20%',transform:'translate(-50%,-50%) rotate('+(i===c?-7:(i-2)*6)+'deg) scale('+(i===c?1.34:1)+')'}}><img src={photo(id)} alt=""/>C{i}</button>)}
 <small>Train · four centres</small><small>Test · C{c}</small></div>}
 <div className="foldScore" key={c+'-'+bb+method}><small>{names[bb]} / C{c} {score(bb,c)===low?' · lowest accuracy':''}</small><strong>{pct(score(bb,c))}</strong>
 Accuracy · {avg(selected.map(x=>x.auroc)).toFixed(3)} AUROC
 <p>{selected[0]?.train} training patches · {patches.length} held out · {patches.filter(p=>p.label).length} tumour</p>
 <div className="strip">{[0,1].flatMap(l=>patches.filter(p=>p.label===l).slice(0,3)).map(p=><Link key={p.image_id} viewTransition to={'/dataset?id='+p.image_id} onClick={()=>follow(p.image_id)}><img src={photo(p.image_id)} alt={'Inspect '+p.image_id}/></Link>)}</div>
 <select aria-label="Compare held-out centres" value={peer} onChange={e=>compare(+e.target.value)}><option value="-1">Compare another fold</option>{samples.map((_,i)=><option key={i} value={i}>C{i}</option>)}</select>
 {peer>=0&&<p>C{peer} · {pct(score(bb,peer))} · C{c} minus C{peer} = {((score(bb,c)-score(bb,peer))*100).toFixed(1)} pp</p>}
 <small>Lowest · {samples.map((_,i)=>i).filter(i=>score(bb,i)===low).map(i=>'C'+i).join(', ')} · {pct(low)}</small></div></div></section>
}
export function Threshold({d,r}:{d:Study,r:Run}){
 const [data,load]=useState<Record<string,Record<number,number>>>(),[cut,set]=useState(50),[failed,fail]=useState(false)
 useEffect(()=>{fetch('/study/cases.json').then(x=>x.json()).then(load).catch(()=>fail(true))},[])
 const scores=data?.[r.id]
 if(!scores)return <p>{failed?'Scores unavailable':'Reading saved probabilities…'}</p>
 const bins=[0,0,0,0],group=d.patches.filter(p=>scores[p.image_id]!==undefined)
 group.forEach(p=>bins[p.label*2+Number(scores[p.image_id]>=cut/100)]++)
 const near=group.sort((a,b)=>Math.abs(scores[a.image_id]-cut/100)-Math.abs(scores[b.image_id]-cut/100))[0]
 if(!near)return <p>No predictions for this run.</p>
 return <details className="threshold"><summary>Move the decision threshold · {cut}%</summary>
 <label>Exploratory cut-off <input type="range" value={cut} onChange={e=>set(+e.target.value)}/></label>
 <div className="ribbon">{bins.map((n,i)=><i key={i} style={{width:n/group.length*100+'%'}}/>)}</div>
 <p>{bins[0]} TN · {bins[1]} FP · {bins[2]} FN · {bins[3]} TP · {pct((bins[0]+bins[3])/group.length)} accuracy</p>
 <img width="64" src={photo(near.image_id)} alt="Nearest to threshold"/> Nearest · #{near.image_id} · P(tumour) {pct(scores[near.image_id])} <Follow id={near.image_id}/>
 <p>The published matrix and case filters stay at 50%.</p></details>
}
