import {useState,useEffect,useRef} from 'react'
import {Link} from 'react-router-dom'
import {names,models,Patch,photo,pct,useStudy,samples} from '../lib/study'
import {useScores} from './Atlas'
import {Follow,follow} from './Specimen'
export function Gallery({rows,index,select,inspect}:{rows:Patch[],index:number,select:(i:number)=>void,inspect:(i:number)=>void}){
 const [zoom,scale]=useState(1),drag=useRef(0)
 return <div className="gallery3"><div onPointerDown={e=>{drag.current=e.clientX;e.currentTarget.setPointerCapture(e.pointerId)}} onPointerUp={e=>{
 const dx=drag.current-e.clientX
 if(Math.abs(dx)>18)select(Math.max(0,Math.min(rows.length-1,index+Math.round(dx/80))))
 else if(e.target===e.currentTarget){const b=e.currentTarget.getBoundingClientRect(),j=Math.round((e.clientX-b.left-b.width/2)/(b.width*.175));if(j===0)inspect(index);else select(Math.min(rows.length-1,Math.max(0,index+j)))}
 }}>{rows.slice(Math.max(index-4,0),index+5).map((p,i)=>{
 const j=Math.max(index-4,0)+i,off=j-index
 return <button key={p.image_id} aria-label={'Focus '+p.image_id} aria-pressed={!off} onClick={e=>{if(e.detail===0)off?select(j):inspect(j)}} style={{transform:'translate(-50%,-50%) translate3d('+off*78+'%,0,'+(-Math.abs(off)*85)+'px) rotateY('+(-Math.sign(off)*34)+'deg) scale('+(off?1:zoom)+')',zIndex:10-Math.abs(off)}}><img draggable={false} src={photo(p.image_id)} alt=""/>C{p.center} / #{p.image_id}</button>})}</div>
 <div className="editionBar"><button disabled={!index} onClick={()=>select(index-1)}>← Prev</button><label>Zoom <input type="range" min=".75" max="1.6" step=".05" value={zoom} onChange={e=>scale(+e.target.value)}/></label><button onClick={()=>inspect(index)}>Inspect #{rows[index]?.image_id}</button><button disabled={index>=rows.length-1} onClick={()=>select(index+1)}>Next →</button></div>
 <input aria-label="Browse archive" type="range" value={index} max={rows.length-1} onChange={e=>select(+e.target.value)}/></div>
}
function Tissue({p}:{p:Patch}){
 const [mean,set]=useState('Reading…'),scores=useScores()
 return <figure><img alt={'Patch '+p.image_id} src={photo(p.image_id)} onLoad={e=>{
 const ctx=document.createElement('canvas').getContext('2d')!;ctx.drawImage(e.currentTarget,0,0)
 const px=ctx.getImageData(0,0,96,96).data
 set([0,1,2].map(i=>{let sum=0;for(let j=i;j<px.length;j+=4)sum+=px[j];return Math.round(sum/9216)}).join(' / '))
 }}/><figcaption>#{p.image_id} · C{p.center} · {p.label?'Tumour':'No tumour'}<br/>Mean RGB · {mean}</figcaption>
 {names.map((n,i)=><div key={n}>{n} · {pct(scores(p.image_id,i)?.p??NaN)}</div>)}<Follow id={p.image_id}/></figure>
}
export function Compare({chosen,remove}:{chosen:Patch[],remove:(p:Patch)=>void}){
 return <><p>Compare two to four patches · mean LOCO tumour probabilities across seeds, raw linear probes.</p><div className="specCompare">{chosen.map(p=><section key={p.image_id}><Tissue p={p}/><button onClick={()=>remove(p)}>Remove ×</button></section>)}</div></>
}
export function InspectLinks({id}:{id:number}){
 return <div className="actions">{[['viewer','Viewer'],['preprocessing','Stain'],['lab','Classifier'],['#part7','Features']].map(([path,label])=><Link key={path} viewTransition to={'/'+path} onClick={()=>follow(id)}>Follow to {label} ↗</Link>)}</div>
}
export function Architecture({id,bb,choose}:{id:number,bb:string,choose:(v:string)=>void}){
 const [step,go]=useState(0),[peer,set]=useState(1),[play,start]=useState(false),scores=useScores()
 useEffect(()=>{if(play){const t=setInterval(()=>go(i=>(i+1)%6),1900);return()=>clearInterval(t)}},[play])
 const m=models.indexOf(bb)
 if(m<0)return <p>No saved architecture comparison for this model.</p>
 const specs=['ViT-B/16 · pathology pretraining','Residual CNN · ImageNet V2','Dense CNN · ImageNet V1'],dims=[768,2048,1024]
 const stages=['Tissue','Transform','Encoder','Embedding','Linear head','Prediction']
 return <div className="edition arch"><small>Architecture illustration · raw linear reference · no internal activations</small>
 <div className="editionBar">{names.map((n,i)=><button key={n} aria-pressed={i===m} onClick={()=>choose(models[i])}>{n}</button>)}<button onClick={()=>start(!play)}>{play?'Pause':'Play stages'}</button></div>
 <div className="architecture">{stages.map((n,i)=><button key={n} aria-pressed={i===step} onClick={()=>{go(i);start(false)}}>{i<2?<img src={photo(id)} alt="Input"/>:<span>{Array.from({length:[0,0,6,12,3,1][i]},(_,j)=><i key={j} style={{transform:'translateZ('+j*5+'px)'}}/>)}</span>}{n}</button>)}</div>
 <label>Compare with <select value={peer===m?(m+1)%3:peer} onChange={e=>set(+e.target.value)}>{names.map((n,i)=>i!==m&&<option key={n} value={i}>{n}</option>)}</select></label>
 <div className="spread" key={step}>{[m,peer===m?(m+1)%3:peer].map(i=><div key={i} className="phaseRead"><h3>{names[i]}</h3>
 <p>{['#'+id+' · RGB · 96 × 96 pixels','Pretrained input transform → 3 × 224 × 224',specs[i]+' · frozen',dims[i]+' output features',dims[i]+1+' fitted coefficients including bias','Saved LOCO mean P(tumour) · '+pct(scores(id,i)?.p??NaN)][step]}</p>
 <small>{specs[i]} · {dims[i]} features</small></div>)}</div>
 <p>These reference scores are independent of the live inference settings below. UNI and CONCH have no pilot classifier.</p></div>
}
export function Preview({bb,head,mode,center,seed,k,aug,stain}:{bb:string,head:string,mode:string,center:number,seed:number,k:string,aug:boolean,stain:string}){
 const {study:d,waiting}=useStudy(),[saved,save]=useState('')
 if(!d)return <p>{waiting}</p>
 const loco=mode==='loco',strategy=(aug?'stain_aug':'raw')+(head==='adapter'?'_adapter':'_linear')
 const r=d.runs.find(r=>r.protocol===(loco?'LOCO':'Mirror')&&r.model===bb&&r.center===center&&r.seed===seed&&r.strategy===strategy&&stain==='raw'&&!k)
 const line=[bb,mode,'C'+center,stain,head,aug?'augmented':'original','seed '+seed,k?'K='+k:'all'].join(' · ')
 const train=d.patches.filter(p=>loco?p.center!==center:p.partition==='train').length
 return <div className="edition"><small>Configuration preview / 1,200 pilot patches</small><p>{line}</p>
 <div className="splitPlane">{samples.map((id,i)=><div key={id} style={{left:i===center?'85%':(8+(i<center?i:i-1)*16)+'%',top:i===center?'48%':'42%'}}><img alt={'Centre '+i} src={photo(id)}/>C{i} · {center===i?'Eval':loco?'Train':i===1?'Val':i===2?'Test':'Source'}</div>)}</div>
 <p>{train} candidate training patches → {d.patches.filter(p=>p.center===center).length} evaluation patches · {k?'Blocked · no negative training slides':r?'Saved match · '+pct(r.accuracy)+' accuracy':'No matching saved run'}</p>
 <button onClick={()=>save(line)}>Pin configuration</button>{saved&&<p>Pinned · {saved}</p>}</div>
}

