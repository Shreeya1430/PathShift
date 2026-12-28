import {Explorer} from './Explorer'
import {ScenePortalLink} from './ContextBridge'
import {follow} from './Specimen'
import {saveExploreState} from '../lib/navigation'
import {useEffect,useState} from 'react'
import {sd,avg,models,names,pct,samples,photo} from '../lib/study'
import {Optics} from './Optics'
import type {Session} from './Traverse'
export function Chapters({s,phase,update}:{s:Session,phase:number,update:(x:Partial<Session>)=>void}){
 const [collapsed,collapse]=useState(false)
 const other=s.other,compare=(other:number)=>update({other})
 const d=s.study,c=s.c,r=d?.patches[s.index],proj=s.projections?.[models[s.model]]
 const step=phase<1.94?4:phase<3.4?5:phase<5.55?6:phase<6.84?7:8
 const fade=(a:number,b:number)=>Math.min(1,Math.max(0,(phase-a)/(b-a)))
 const opacity=step===4?fade(.22,.75)*(1-fade(1.4,1.93)):step===5?fade(1.94,2.33)*(1-fade(3,3.39)):step===6?fade(3.75,4.42)*(1-fade(5,5.54)):step===7?fade(5.55,5.96)*(1-fade(6.58,6.83)):fade(6.84,7.42)
 useEffect(()=>{const key=(e:KeyboardEvent)=>{
 if(step!==5||phase<2||phase>3.2||e.target instanceof HTMLSelectElement)return
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();s.centre((s.c+(e.key==='ArrowRight'?1:4))%5)}}
 window.addEventListener('keydown',key);return()=>window.removeEventListener('keydown',key)},[s,phase,step])
 function stats(i:number){
 const pool=d!.patches.filter(p=>p.center===i),runs=d!.runs.filter(x=>x.center===i&&x.protocol==='LOCO'&&x.strategy==='raw_linear'&&x.model==='phikon')
 return <div className="readout" key={i}><img src={photo(samples[i])} alt={'Centre '+i}/><div>C{i} · {pool.length} patches · {pool.filter(p=>p.label).length} tumour<br/>{pct(avg(runs.map(x=>x.accuracy)))} Phikon LOCO accuracy<br/>ΔE vs C0 · {d!.centres[i].delta_e_from_c0.toFixed(1)}</div></div>}
 if(!d||phase<=0)return null
 const ks=[1,2,4,8,16,32],curve=ks.map(k=>avg(d.few.filter(a=>a.model===models[s.model]&&a.k===k).map(a=>a.accuracy)))

 const panel=fade(.79,1.02)*(1-fade(1.36,1.59))
 return <div className="after" data-chapter={step}>
 {phase<.93&&<span className="provenance" style={{opacity:fade(.35,.45)*(1-fade(.75,.92))}}>Illustrative nucleus → real patch #{s.id}</span>}
 <div className="instrument" data-collapsed={collapsed} style={{"--sweep":panel,opacity:fade(.68,.79)*(1-fade(1.69,1.8)),visibility:step===4&&phase>.64?'visible':'hidden'} as React.CSSProperties}>
 <button className="foldToggle" onClick={()=>collapse(!collapsed)}>{collapsed?'Show optics':'Hide optics'}</button>
 <div className="legend"><small>04 / Real H&amp;E · optical comparison</small><h2>Same tissue. <em>Different appearance.</em></h2><div className="scene-portal-row"><ScenePortalLink to={'/preprocessing?id='+s.id} label="Compare staining methods" onClick={()=>follow(s.id)}/></div></div>
 <Optics full selected={s.id} sweep={fade(.84,1.12)*(1-fade(1.36,1.56))} onSample={s.centre}/>
 </div>
 {step!==4&&<div className="storycopy" style={{opacity,transform:'translateY('+(1-opacity)*22+'px)'}} key={step}>
 {step===5&&<><small>05 / Hospital archive</small><h2>Five centres.<br/><em>Five perspectives.</em></h2>
 <div className="instruments">{samples.map((id,i)=><button aria-pressed={i===c} key={id} onClick={()=>s.centre(i)}>C{i}</button>)}
 <button onClick={()=>update({zoom:!s.zoom})}>{s.zoom?'Pull back':'Zoom'}</button>
 <select aria-label="Compare centre" value={other} onChange={e=>compare(+e.target.value)}><option value={-1}>Compare</option>{samples.map((_,i)=><option key={i} value={i}>C{i}</option>)}</select></div>
 <div className="galleryData">{stats(c)}{other>=0&&other!==c&&stats(other)}<div className="scene-portal-row"><ScenePortalLink to={'/cross-centre?center='+c} label={'Investigate domain shift (C'+c+')'} onClick={()=>saveExploreState({center:c})}/></div></div></>}
 {step===6&&r&&<><small>06 / Conceptual grid · independent patches</small><h2>From tissue<br/><em>to numbers.</em></h2>
 <div className="probe"><Explorer s={s} update={update}/>{s.inspect&&<button onClick={()=>update({inspect:false})}>Return to specimen</button>}
 <div className="readout"><img src={photo(r.image_id)} alt="Selected tissue"/><div>#{r.image_id} · C{r.center} · slide {r.slide}<br/>{r.label?'Tumour':'No tumour'}</div></div>
 <div className="pathway">{names[s.model]} → {[768,2048,1024][s.model]} features → linear head</div>
 {proj&&<p>{pct(proj.predictions[s.index])} mean LOCO tumour probability</p>}<div className="scene-portal-row"><ScenePortalLink to={'/dataset?id='+r.image_id} label="Inspect patch archive" onClick={()=>follow(r.image_id)}/></div></div></>}
 {step===7&&r&&<><small>07 / Three-dimensional PCA</small><h2>Feature <em>universe.</em></h2>
 <div className="instruments">{names.map((n,i)=><button key={n} aria-pressed={s.model===i} onClick={()=>update({model:i})}>{n}</button>)}<button aria-pressed={s.tone===3} onClick={()=>update({tone:s.tone===3?0:3})}>Errors</button><button onClick={()=>update({reset:s.reset+1})}>Reset</button></div>
 <div className="probe">{proj?<><Explorer pca s={s} update={update}/><div className="readout"><img src={photo(r.image_id)} alt="Selected tissue"/><div>#{r.image_id} · C{r.center} · {r.label?'Tumour':'No tumour'}<br/>LOCO mean P(tumour) {pct(proj.predictions[s.index])}</div></div>
 {s.neighbours&&<details><summary>Nearest patches · cosine distance</summary><div className="neighbours">{s.neighbours[s.index].map(([j,v])=><button key={j} onClick={()=>s.select(j)}><img src={photo(d.patches[j].image_id)} alt={'Patch '+d.patches[j].image_id}/>{v.toFixed(3)}</button>)}</div>Full encoder vectors · all centres</details>}
 <p>{s.tone===4?'Brighter · higher mean-score confidence':s.tone===2?'Rose · predicted tumour / Ivory · predicted negative':s.tone===3?'Gold · incorrect at mean LOCO probability threshold 0.5':s.tone===1?'C0 gold · C1 sage · C2 ivory · C3 rose · C4 clay':'Rose · tumour / Ivory · no tumour'}</p>
 <p>Three axes retain {pct(proj.variance.reduce((a,b)=>a+b))} of training variance. Distances lose information. Separation does not measure accuracy.</p>
 <div className="scene-portal-row"><ScenePortalLink to={'/lab?model='+models[s.model]+'&id='+r.image_id} label={'Explore '+names[s.model]+' in Lab'} onClick={()=>{follow(r.image_id);saveExploreState({modelIdx:s.model})}}/></div>
 {s.free?'Orbit by dragging · right-drag to pan · Ctrl + wheel to zoom':'Guided camera'} · click a patch</>:'Waiting for matched feature coordinates…'}</div></>}
 {step===8&&<><small>08 / Seed 42 · {names[s.model]}</small><h2>How much can we learn<br/><em>from so little?</em></h2><div className="instruments"><span>{2*s.budget} training patches · normal above, tumour below</span>{ks.map(k=><button key={k} onClick={()=>update({budget:k})} aria-pressed={s.budget===k}>K = {k}</button>)}<ScenePortalLink to={'/few-shot?k='+s.budget+'&model='+s.model} label="Investigate label efficiency" onClick={()=>saveExploreState({budget:s.budget,modelIdx:s.model})}/></div></>}
 </div>}
 {step===8&&<div className="curveArrival" style={{opacity:fade(8.48,8.77)}}>
 <small>Centre 2 · {names[s.model]} · mean accuracy</small>
 <svg viewBox="0 0 360 176"><path d="M35 10V144H346" stroke="currentColor" fill="none" pathLength="1" strokeDasharray="1" strokeDashoffset={1-fade(8.49,8.82)}/>
 {[0,50,100].map(v=><text key={v} x="0" y={147-1.25*v}>{v}%</text>)}
 <polyline points={curve.map((v,i)=>[47+57*i,144-v*125].join(',')).join(' ')} fill="none" stroke="#822946" strokeWidth="2" pathLength="1" strokeDasharray="1" strokeDashoffset={1-fade(8.7,9.18)}/>
 {curve.map((v,i)=><g key={i} opacity={fade(8.71+i*.083,8.82+i*.083)}><circle cx={47+57*i} cy={144-v*125} r={s.budget===ks[i]?6:3} fill="#571b32"/><text x={47+57*i} y="166" textAnchor="middle">{ks[i]}</text></g>)}</svg>
 <div className="curveKeys">{ks.map(n=><button key={n} aria-pressed={s.budget===n} onClick={()=>update({budget:n})}>{n}</button>)}</div>
 <strong>{pct(curve[ks.indexOf(s.budget)])} ± {pct(sd(d.few.filter(a=>a.model===models[s.model]&&a.k===s.budget).map(a=>a.accuracy)))} SD</strong> · {s.budget} per class · three seeds<p>{s.budget===1?"One patch represents each class.":((curve[ks.indexOf(s.budget)]-curve[0])*100).toFixed(1)+" pp versus K = 1 · patch labels only"}</p>
 <div className="scene-portal-row"><ScenePortalLink light={false} to={'/results?model='+s.model} label="Inspect full results" onClick={()=>saveExploreState({modelIdx:s.model})}/></div>
 </div>}
 </div>
}
