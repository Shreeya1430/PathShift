import {useState,useEffect,useRef} from 'react'
import {Link} from 'react-router-dom'
import {Follow,useSpecimen} from './Specimen'
import {models,names,useStudy,photo,pct,avg,Study} from '../lib/study'
import {Orbit} from './Observatory'
import {Budget} from './StudyFigures'
import {Mistakes} from './Mistakes'

export function useScores(){
 const [data,set]=useState<Record<string,{ids:number[],points:number[][],predictions:number[]}>>()
 useEffect(()=>{fetch('/study/projection.json').then(x=>x.json()).then(set).catch(()=>{})},[])
 return (id:number,m=0)=>{const row=data?.[models[m]],i=row?.ids.indexOf(id)??-1
 return row&&i>=0?{p:row.predictions[i],pc:row.points[i]}:null}
}

const steps=[
 ['Dataset','96 × 96 H&E patch','A label records tumour in the central 32 × 32 region.','dataset'],
 ['Preprocessing','RGB → encoder input','The raw branch uses encoder-specific resizing and channel normalisation. Fit stain references on training samples only.','preprocessing'],
 ['Feature extraction','Pixels → frozen vector','Phikon returns a 768-dimensional CLS vector. The plotted projection retains only three axes.','#part7'],
 ['Encoders','One patch, three spaces','Compare the same tissue in independent representations. Their axes cannot be aligned by eye.','lab'],
 ['Linear probe','z → σ(wᵀz + b)','Estimate tumour probability with a logistic classifier fitted to training labels.','lab'],
 ['Adapter','z → z + g(z)','A trainable residual branch adapts frozen features. This is a separate experiment.','experiments'],
 ['Attention MIL','Bag → Σ αᵢzᵢ','Attention pools features within a slide. Both slide classes are required. No validated slide classifier in the pilot.','viewer'],
 ['Few-shot','K → 2K labels','Fit a fresh probe on K training patches per class. The slide budget is assessed independently.','few-shot'],
 ['Evaluation','Four hospitals → one','Hold this centre out and exclude its patients from fitting. Repeat for each site.','cross-centre'],
 ['Results','Prediction → error','A threshold of 0.5 turns the saved probabilities into decisions. Inspect each seed independently.','results']
]
export function Trace(){
 const {study,waiting}=useStudy(),pin=useSpecimen(),id=pin??47644,scores=useScores(),[at,set]=useState(0),[all,expand]=useState(false),[play,run]=useState(false)
 const node=useRef<HTMLDivElement>(null)
 useEffect(()=>{if(play){const timer=setInterval(()=>set(i=>i===9?0:i===4?8:i+1),2100);return()=>clearInterval(timer)}},[play])
 useEffect(()=>{if(!all||!node.current)return
 const io=new IntersectionObserver(list=>{for(const item of list)if(item.isIntersecting)set(Number((item.target as HTMLElement).dataset.step))},{rootMargin:'-30% 0px -45%'})
 node.current.querySelectorAll('[data-step]').forEach(n=>io.observe(n))
 return()=>io.disconnect()},[all])
 const p=study?.patches.find(x=>x.image_id===id)
 if(!p)return <p>{study?'Selected sample unavailable':waiting}</p>
 const score=scores(id),s=steps[at]
 return <div className="edition trace" ref={node}><div className="editionBar"><button aria-pressed={play} onClick={()=>{expand(false);if(!play)set(0);run(!play)}}>{play?'Pause trace':'Trace a sample'}</button><button onClick={()=>{run(false);expand(!all)}}>{all?'Inspect one stage':'Overview'}</button><Follow id={id}/></div>
 <div className="traceRoad">{steps.map(([name],i)=><button key={name} aria-pressed={i===at} onClick={()=>{run(false);set(i)}}><small>{String(i+1).padStart(2,'0')}</small>{name}</button>)}<img alt="Current stage" src={photo(id)} style={{left:(at%5*20+10)+'%',top:at<5?'5%':'55%'}}/></div>
 <div key={at} className="phaseRead"><small>#{id} · C{p.center} · {p.label?'Tumour':'No tumour'} · {at===6?'Awaiting slide evidence':at===5||at===7?'Separate pilot branch':'Saved pilot · raw Phikon'}</small><h2>{s[1]}</h2><p>{s[2]}</p>
 {at===2&&score&&<p>PC1–3 · {score.pc.map(x=>x.toFixed(3)).join(' / ')}</p>}
 {[3,4,8,9].includes(at)&&<p>Mean held-out P(tumour) · {(at===3?names:['Phikon']).map((n,i)=>n+' '+pct(scores(id,i)?.p??NaN)).join(' / ')}</p>}
 <Link viewTransition to={'/'+s[3]}>Open {s[0].toLowerCase()} ↗</Link></div>
 {all&&steps.map(([name,io,desc,to],i)=><section data-step={i} key={name}><h3>{name}</h3><b>{io}</b><p>{desc}</p><Link to={'/'+to}>{to} ↗</Link></section>)}</div>
}

export function Discover({d}:{d:Study}){
 const [chapter,set]=useState(0),[bb,pick]=useState(0),[c,centre]=useState(2)
 const questions=['Which centre is hardest?','Does augmentation help?','Does the encoder matter?','How few labels suffice?','Which decisions fail?']
 const pool=d.runs.filter(r=>r.protocol==='LOCO'&&r.center===c)
 const bars=(chapter===1?['raw_linear','stain_aug_linear']:models).map((m,i)=>{
 const a=pool.filter(r=>chapter===1?r.model===models[bb]&&r.strategy===m:r.model===m&&r.strategy==='raw_linear')
 return {name:chapter===1?['Original','Augmented'][i]:names[i],v:avg(a.map(x=>x.accuracy)),a}})
 const example=pool.find(x=>x.model===models[bb]&&x.seed===42&&x.strategy==='raw_linear')!
 return <section className="discovery"><div className="editionBar">{['Centres','Stains','Encoders','Budget','Errors'].map((n,i)=><button key={n} onClick={()=>set(i)} aria-pressed={chapter===i}>0{i+1} / {n}</button>)}</div>
 <div key={chapter} className="editorFigure"><h2>{questions[chapter]}</h2>
 {chapter!==3&&<div className="filters"><select aria-label="Finding centre" value={c} onChange={e=>centre(+e.target.value)}>{[0,1,2,3,4].map(i=><option key={i} value={i}>C{i}</option>)}</select>{chapter!==2&&<select aria-label="Finding encoder" value={bb} onChange={e=>pick(+e.target.value)}>{names.map((n,i)=><option key={n} value={i}>{n}</option>)}</select>}</div>}
 {chapter===0?<Orbit bb={bb} d={d} c={c} select={centre}/>:chapter===3?<Budget d={d} initial={bb}/>:chapter===4?<Mistakes run={example} cell={-1} d={d}/>:<div className="bookDark">
 <small>C{c} · LOCO · linear probe · mean accuracy</small>
 {bars.map(b=><details key={b.name}><summary><b className="findingValue">{pct(b.v)}</b>{b.name} · Inspect seeds</summary>{b.a.map(r=><p key={r.id}>Seed {r.seed} · {pct(r.accuracy)} · {r.auroc.toFixed(3)} AUROC</p>)}</details>)}
 <p>{chapter===1?'Augmented minus original · '+((bars[1].v-bars[0].v)*100).toFixed(1)+' pp. This contrast is specific to the selected encoder and fold.':'The observed spread is '+((Math.max(...bars.map(x=>x.v))-Math.min(...bars.map(x=>x.v)))*100).toFixed(1)+' pp. Different pretraining and architecture vary together.'}</p></div>}
 <p>These pilot comparisons cannot isolate scanner effects or establish clinical performance.</p><Link viewTransition to={chapter===3?'/few-shot':'/experiments?run='+encodeURIComponent(example.id)}>Explore the evidence ↗</Link></div></section>
}
