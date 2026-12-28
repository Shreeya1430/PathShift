import {Inventory} from './Inventory'
import {Archive} from './Spatial'
import {follow} from './Specimen'
import {Link} from 'react-router-dom'
import {useEffect,useRef,useState} from 'react'
import {Study,avg,sd,pct,photo,models,names} from '../lib/study'
export function Centres({d}:{d:Study}){
 const [c,set]=useState(2)
 const pool=d.patches.filter(p=>p.center===c), acc=d.runs.filter(r=>r.model==='phikon'&&r.strategy==='raw_linear'&&r.protocol==='LOCO'&&r.center===c)
 return <><Archive c={c} set={set}/>
 <input aria-label="Select centre" value={c} type="range" min="0" max="4" onChange={e=>set(+e.target.value)}/>
 <div className="duet" aria-live="polite"><div><h3 key={c} className="countIn">Centre {c}</h3><div className="thumbs">{pool.filter((_,i)=>i%37===0).map(p=><img key={p.image_id} alt={'Patch '+p.image_id} src={photo(p.image_id)}/>)}</div></div>
 <p>{pool.length} sampled patches, {pool.filter(p=>p.label).length} with tumour. Mean colour distance from centre 0 is {d.centres[c].delta_e_from_c0} ΔE (CIE76). Phikon’s raw linear probe classified <strong>{pct(avg(acc.map(r=>r.accuracy)))}</strong> correctly when this centre was held out. Centre differences combine multiple possible causes.</p></div></>
}
const steps=['Input','Preprocessing','Encoder','Embedding','Head','Prediction','Evaluation']
export function Pipeline({d}:{d:Study}){
 const [i,set]=useState(0),[point,select]=useState(47727),box=useRef<HTMLDivElement>(null)
 const row=d.few.find(r=>r.model==='phikon'&&r.k===8&&r.seed===42)!
 const ix=d.test.indexOf(point)
 const notes=['A 96 × 96 RGB patch. The middle 32 × 32 pixels determine the patch label.','This probe uses raw tissue and the encoder’s input transform. No stain reference is fitted.','Frozen Phikon maps each patch to 768 feature values.','Each dot is a real patch. PCA was fitted on the 581 training patches and applied to all 1,200. Select a dot to inspect it.','A standardised logistic probe learns from eight patches per class. Seed 42, C = 0.5.',ix<0?'Select a centre 2 test patch to see a held-out prediction.':'Estimated tumour probability '+pct(row.probabilities[ix])+' · patch label '+(d.patches.find(p=>p.image_id===point)?.label?'tumour':'normal')+'.','Accuracy on '+row.n+' held-out centre 2 patches was '+pct(row.accuracy)+' for this seed.']
 useEffect(()=>{const on=()=>{const r=box.current!.getBoundingClientRect();if(r.top<innerHeight&&r.bottom>0)set(Math.min(6,Math.max(0,Math.floor((innerHeight-r.top)/(innerHeight+r.height)*7))))};window.addEventListener('scroll',on);return()=>window.removeEventListener('scroll',on)},[])
 const xy=[0,1].map(j=>d.pca.map(p=>p[j])),lo=xy.map(v=>Math.min(...v)),hi=xy.map(v=>Math.max(...v))
 return <div ref={box} className="pipeline"><div className="choices">{steps.map((s,j)=><button key={s} onClick={()=>set(j)} aria-pressed={j===i}>{j+1} {s}</button>)}</div>
 <div className="duet"><div><img className="chip" src={photo(point)} alt={'Patch '+point}/><small>Patch {point} · measured pilot features</small><h3 key={i}>{steps[i]}</h3><p>{notes[i]}</p></div>
 <figure><svg viewBox="0 0 400 240" aria-label="Phikon principal components one and two">{d.pca.map(([x,y],j)=><circle key={j} cx={12+376*(x-lo[0])/(hi[0]-lo[0])} cy={228-216*(y-lo[1])/(hi[1]-lo[1])} r={point===d.patches[j].image_id?6:2.5} fill={d.patches[j].label?'#84294b':'#60775a'} opacity=".65" onClick={()=>select(d.patches[j].image_id)}><title>Patch {d.patches[j].image_id}</title></circle>)}</svg>
 <figcaption>PC1 × PC2 · Burgundy indicates tumour, sage indicates normal tissue.</figcaption><select aria-label="Inspect PCA point" value={point} onChange={e=>select(+e.target.value)}>{d.patches.map(p=><option key={p.image_id} value={p.image_id}>C{p.center} · {p.image_id}</option>)}</select></figure></div></div>
}
export function Budget({d,initial=0,budget=4,slides=false}:{d:Study,initial?:number,budget?:number,slides?:boolean}){
 const [k,set]=useState(budget),[bb,pick]=useState(initial),[slide,unit]=useState(slides)
 useEffect(()=>set(budget),[budget])
 useEffect(()=>pick(initial),[initial])
 const ks=[1,2,4,8,16,32],pool=d.few.filter(r=>r.model===models[bb]),values=(n:number)=>pool.filter(r=>r.k===n).map(r=>r.accuracy)
 const [seed,random]=useState(42)
 const r=pool.find(r=>r.k===k&&r.seed===seed)
 return <div className="budgetLab"><div className="choices units" data-slide={slide}><button aria-pressed={!slide} onClick={()=>unit(false)}>Patches per class</button><button aria-pressed={slide} onClick={()=>unit(true)}>Slides per class</button></div>
 <div className="choices amounts">{ks.map(n=><button key={n} aria-pressed={k===n} onClick={()=>set(n)}>K = {n}</button>)}</div>
 {slide?<Inventory k={k} set={set}/>:<div className="patchBench">
 <div className="choices">{names.map((n,i)=><button key={n} aria-pressed={bb===i} onClick={()=>pick(i)}>{n}</button>)}</div>
 <div className="duet"><div>
 <div className="choices">{[42,123,2024].map(n=><button key={n} aria-pressed={seed===n} onClick={()=>random(n)}>Seed {n}</button>)}</div>
   <div className="support">{r?.support.map((id,i)=><Link key={id} viewTransition to={'/dataset?id='+id} onClick={()=>follow(id)} title={'#'+id+(i<k?' · normal':' · tumour')}><img alt={'Support patch '+id} src={photo(id)}/></Link>)}</div>
 <small>{2*k} patches · seed {seed} · {r&&pct(r.accuracy)} accuracy · first {k} normal, then {k} tumour · sampling unit is a patch</small></div>
 <div><h3 key={k+bb*100}>{pct(avg(values(k)))} ± {(100*sd(values(k))).toFixed(1)} pp</h3>
 <svg viewBox="0 0 440 185" aria-label="Accuracy by patches per class with standard deviation">{[0,.5,1].map(t=><g key={t}><text x="0" y={153-130*t}>{t*100}%</text><path d={'M42 '+(148-130*t)+'h380'} stroke="#bdb9ac"/></g>)}
 <polyline key={bb} fill="none" stroke="#642538" strokeWidth="2" points={ks.map((n,i)=>[55+70*i,148-130*avg(values(n))].join(',')).join(' ')}/>
 {ks.map((n,j)=><g key={n} tabIndex={0} role="button" aria-label={n+' patches '+pct(avg(values(n)))} onKeyDown={e=>e.key==='Enter'&&set(n)} onClick={()=>set(n)} transform={'translate('+(55+70*j)+' 0)'}><title>{pct(avg(values(n)))}</title><path stroke="#642538" d={'M0 '+(148-130*(avg(values(n))+sd(values(n))))+'v'+260*sd(values(n))}/><circle cy={148-130*avg(values(n))} r={k===n?7:4} fill="#642538"/><text y="177" textAnchor="middle">{n}</text></g>)}</svg>
 <div className="seedMarks">{models.map((m,i)=><button key={m} onClick={()=>pick(i)}>{names[i]} · {pct(avg(d.few.filter(a=>a.model===m&&a.k===k).map(a=>a.accuracy)))}</button>)}</div><small>Accuracy vs patches per class · mean ± seed SD · 42, 123, 2024 · raw linear probe · 240 C2 test patches. The same test set is used at every budget.</small><p>{k===1?"One example per class gives a fragile estimate.":(100*(avg(values(k))-avg(values(1)))).toFixed(1)+" percentage points versus one patch per class. Patches can share a slide."}</p></div></div></div>}</div>
}
export function Findings({d,model=0,centre=-1}:{d:Study,model?:number,centre?:number}){
 const pool=d.runs.filter(r=>r.protocol==='LOCO'&&r.model===models[model])
 const score=(c:number,s:string)=>avg(pool.filter(r=>r.center===c&&r.strategy===s).map(r=>r.accuracy))
 const centers=[0,1,2,3,4],worst=(s:string)=>Math.min(...centers.map(c=>score(c,s)))
 return <div className="duet"><div><h3>Where does the model struggle?</h3><p>Across five held-out centres, the lowest three-seed mean accuracy changed from {pct(worst('raw_linear'))} with a linear probe to {pct(worst('raw_adapter'))} with an adapter. This comparison uses all available training patches in each fold.</p></div>
 <div><small>{names[model]} · raw patches · linear above, adapter below · 0–100%</small>{centers.map(c=><div key={c} className="bars" data-selected={c===centre}><span>C{c}</span><div>{['raw_linear','raw_adapter'].map(s=><div key={s}><i style={{width:pct(score(c,s))}}/>{pct(score(c,s))}</div>)}</div></div>)}</div></div>
}
