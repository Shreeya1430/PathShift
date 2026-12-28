import {useSyncExternalStore,useState,useEffect} from 'react'
import {Link,useLocation} from 'react-router-dom'
import {useStudy,photo,models,names,pct} from '../lib/study'

const event='pathshift-selection'
function subscribe(fn:()=>void){
 window.addEventListener(event,fn)
 return ()=>window.removeEventListener(event,fn)
}
function stored(){return sessionStorage.getItem('specimen')}
export function follow(id:number|null){
 if(id===null)sessionStorage.removeItem('specimen')
 else sessionStorage.setItem('specimen',String(id))
 window.dispatchEvent(new Event(event))
}
export function useSpecimen(){
 const raw=useSyncExternalStore(subscribe,stored)
 return raw===null?null:Number(raw)
}
export function Follow({id}:{id:number}){
 const selected=useSpecimen()===id
 return <button className="follow" aria-pressed={selected} onClick={()=>follow(selected?null:id)}>{selected?'Stop following':'Follow this specimen'}</button>
}
export function Specimen(){
 const id=useSpecimen(),{study}=useStudy(),location=useLocation()
 const [open,show]=useState(false)
 const [scores,set]=useState<Record<string,{ids:number[],predictions:number[]}>>()
 useEffect(()=>show(false),[location])
 useEffect(()=>{if(open&&!scores)fetch('/study/projection.json').then(r=>r.json()).then(set).catch(()=>{})},[open,scores])
 if(id===null)return null
 const p=study?.patches.find(x=>x.image_id===id)
 return <aside className="memory"><button onClick={()=>show(!open)} aria-expanded={open}>
 {p&&<img src={photo(id)} alt=""/>} #{id} {p&&' · C'+p.center+(p.label?' · Tumour':' · Normal')} {open?'−':'+'}</button>
 {open&&<section>{p?<><img className="memoryPhoto" src={photo(id)} alt={'Followed patch '+id}/><strong>Slide {p.slide} · {p.label?'Tumour':'No tumour'}</strong>
 <p>Saved LOCO linear probes · mean tumour probability across seeds</p>
 {models.map((m,i)=>{const r=scores?.[m],j=r?.ids.indexOf(id)??-1
 return <div key={m}>{names[i]} · {r&&j>=0?pct(r.predictions[j]):'Unavailable'}</div>})}
 <nav>{[['dataset?id='+id,'Original'],['viewer','Viewer'],['preprocessing','Stain'],['lab','Classifier'],['#part7','Features'],['results#mistakes','Predictions']].map(([to,title])=><Link viewTransition key={to} to={'/'+to}>{title} ↗</Link>)}</nav></>:<p>Selected sample unavailable.</p>}
 <button onClick={()=>follow(null)}>Clear selection ×</button></section>}</aside>
}
