import {useRef,useState} from 'react'
import {createPortal} from 'react-dom'
import {models,names,pct} from '../lib/study'
import {Follow} from './Specimen'
import {matches,type Session} from './Traverse'
export function Explorer({s,update,pca=false}:{s:Session,update:(v:Partial<Session>)=>void,pca?:boolean}){
 const dialog=useRef<HTMLDialogElement>(null),[angle,rotate]=useState(0),[second,set]=useState(1),[open,show]=useState(false)
 const patches=s.study!.patches,indices=patches.map((_,i)=>i).filter(i=>matches(s,patches[i]))
 const change=(v:Partial<Session>)=>update({...v,page:0})
 const choices=['Truth · rose tumour','Hospital · C0–4','Prediction · rose tumour','Correctness · gold errors','Confidence · brighter is higher']
 return <div className="explorer"><Follow id={patches[s.index].image_id}/>
 <button className="touchInspect" aria-pressed={s.touch&&s.free} onClick={()=>update({touch:!s.touch||!s.free,free:true})}>{s.free&&s.touch?'Enable page scroll':'Drag & pinch'}</button>
 {!pca&&<a href="#part7">Trace into features ↗</a>}<details><summary>Explore · {indices.length} patches</summary>
 <input aria-label="Search patch ID" placeholder="Patch ID" value={s.query} onChange={e=>change({query:e.target.value.trim()})}/>
 <select aria-label="Filter centre" value={s.site} onChange={e=>change({site:+e.target.value})}><option value="-1">All hospitals</option>{[0,1,2,3,4].map(i=><option value={i} key={i}>C{i}</option>)}</select>
 <select aria-label="Filter class" value={s.truth} onChange={e=>change({truth:+e.target.value})}><option value="-1">Both classes</option><option value="0">No tumour</option><option value="1">Tumour</option></select>
 <button onClick={()=>change({truth:-1,site:-1,query:''})}>Clear filters</button>
 {indices.length?<button onClick={()=>s.select(indices[(indices.indexOf(s.index)+1)%indices.length])}>Next match →</button>:<p>No matching patches</p>}
 {!indices.includes(s.index)&&<p>Selection outside filters</p>}
 {!pca&&indices.length>45&&<button onClick={()=>update({page:(s.page+1)%Math.ceil(indices.length/45)})}>Grid {s.page+1}/{Math.ceil(indices.length/45)} →</button>}
 <button aria-pressed={s.free} onClick={()=>update({free:!s.free,reset:s.reset+1})}>{s.free?'Use guided camera':'Enable free camera'}</button>
 {pca?<><select aria-label="Point colour" value={s.tone} onChange={e=>update({tone:+e.target.value})}>{choices.map((v,i)=><option key={v} value={i}>{v}</option>)}</select>
 <button onClick={()=>{set((s.model+1)%3);show(true);dialog.current?.showModal()}}>Compare encoders</button></>:<p>Free camera · drag to pan, Ctrl + wheel to zoom</p>}</details>
 {pca&&createPortal(<dialog className="paired" ref={dialog} onClose={()=>show(false)}><button onClick={()=>dialog.current?.close()}>Close ×</button> Compare with <select aria-label="Second encoder" value={second} onChange={e=>set(+e.target.value)}>{names.map((n,i)=>i!==s.model&&<option value={i} key={n}>{n}</option>)}</select>
 <div>{open&&[s.model,second].map(m=>{
 const data=s.projections![models[m]],scale=95/Math.max(...data.points.map(v=>Math.hypot(...v)))
 return <section key={m}>{names[m]} · #{patches[s.index].image_id} · P(tumour) {pct(data.predictions[s.index])}
 <svg viewBox="-100 -100 200 200">{[...indices.filter(i=>i!==s.index),...(indices.includes(s.index)?[s.index]:[])].map(i=>{
 const [x,y,z]=data.points[i]
 return <circle key={i} cx={scale*(x*Math.cos(angle)+z*Math.sin(angle))} cy={-scale*y} r={i===s.index?3:1.2} fill={patches[i].label?'#ec748c':'#f9eacc'} stroke={i===s.index?'white':'none'} onClick={()=>s.select(i)}/>}
 )}</svg></section>})}</div>
 Rotate both <input type="range" aria-label="Rotate both" min="-3.14" max="3.14" step=".02" value={angle} onChange={e=>rotate(+e.target.value)}/>
 <p>Independent PCA axes and scales · rose indicates tumour labels. Pick a point to match its ID across views. Scores are LOCO means.</p></dialog>,document.body)}
 </div>
}
