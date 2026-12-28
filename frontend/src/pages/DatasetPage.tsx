import {Compare,Gallery,InspectLinks} from '../components/Workbench'
import {Follow,useSpecimen,follow} from '../components/Specimen'
import {ContextBridge} from '../components/ContextBridge'
import {saveExploreState} from '../lib/navigation'
import {useEffect,useRef,useState} from 'react'
import {useSearchParams} from 'react-router-dom'
import {useStudy,photo} from '../lib/study'
import {Centres} from '../components/StudyFigures'
export function DatasetPage(){
 const {study:d,waiting}=useStudy()
 const pinned=useSpecimen()
 const [params]=useSearchParams()
 const urlCenter=params.get('center')??''
 const urlId=params.get('id')??''
 const [c,centre]=useState(urlCenter),[l,label]=useState(''),[q,search]=useState(urlId||(urlCenter?'':String(pinned??''))),[density,resize]=useState(144),[index,set]=useState(0),[z,zoom]=useState(1),[pan,move]=useState([0,0])
 useEffect(()=>{if(urlCenter!==''&&/^[0-4]$/.test(urlCenter)){centre(urlCenter);saveExploreState({center:Number(urlCenter)})}},[urlCenter])
 useEffect(()=>{if(urlId){search(urlId);set(0)}},[urlId])
 const [mode,switchTo]=useState(0),[ids,choose]=useState<number[]>([]),[limit,more]=useState(72)
 const modal=useRef<HTMLDialogElement>(null)
 if(!d)return <p>{waiting}</p>
 const rows=d.patches.filter(p=>(!c||+c===p.center)&&(!l||+l===p.label)&&String(p.image_id).includes(q))
 const p=rows[index]
 const selected=d.patches.filter(x=>ids.includes(x.image_id))
 function pair(id:number){choose(ids.includes(id)?ids.filter(x=>x!==id):[...ids.slice(-3),id])}
 function show(i:number){set((i+rows.length)%rows.length);zoom(1);move([0,0]);modal.current?.showModal()}
 return <div className="container sheet"><span className="kicker">Image archive / WILDS-Camelyon17</span><h1 className="page-title">Dataset explorer</h1>
 <div className="editionBar">{["Contact sheet","Spatial gallery","Compare"].map((v,i)=><button key={v} aria-pressed={mode===i} onClick={()=>{if(i===2&&p&&!ids.length)choose(rows.slice(index,index+2).map(x=>x.image_id));switchTo(i);more(Math.max(limit,index+1))}}>{v}</button>)}</div><div className="filters" onChange={()=>{set(0);more(72)}}><select aria-label="Centre" value={c} onChange={e=>centre(e.target.value)}><option value="">All centres</option>{[0,1,2,3,4].map(v=><option key={v} value={v}>Centre {v}</option>)}</select>
 <select aria-label="Label" value={l} onChange={e=>label(e.target.value)}><option value="">Both classes</option><option value="1">Tumour</option><option value="0">Normal</option></select>
 <input aria-label="Sample ID" placeholder="Search patch ID" value={q} onChange={e=>search(e.target.value.trim())}/>
 <label>Tile size <input type="range" min="90" max="270" value={density} onChange={e=>resize(+e.target.value)}/></label></div>
 <small aria-live="polite">{rows.length} patches · {rows.filter(p=>p.label).length} tumour · {rows.filter(p=>!p.label).length} normal · Select a tile to inspect</small>
 {mode===2&&<Compare chosen={selected} remove={x=>pair(x.image_id)}/>}
 {!rows.length?<p role="status">No patches match. <button onClick={()=>{search('');centre('');label('');set(0)}}>Clear filters</button></p>:mode===1?<Gallery rows={rows} index={index} select={set} inspect={show}/>:<>
 <div className="archive" style={{gridTemplateColumns:'repeat(auto-fill,minmax('+density+'px,1fr))'}}>{rows.slice(0,limit).map((r,i)=><button aria-pressed={mode===2?ids.includes(r.image_id):i===index} key={r.image_id} onClick={()=>{if(mode===2){pair(r.image_id);set(i)}else show(i)}}><img loading="lazy" src={photo(r.image_id)} alt={r.label?'Tumour':'Normal'}/><small>C{r.center} / {r.image_id}</small></button>)}</div>
 {limit<rows.length&&<div className="editionBar"><button onClick={()=>more(limit+72)}>Load more · {rows.length-limit} remaining</button></div>}</>}
 <dialog className="inspector" ref={modal} onKeyDown={e=>{if(e.key==='ArrowRight')show(index+1);if(e.key==='ArrowLeft')show(index-1)}}>
 {p&&<><div className="actions"><button onClick={()=>show(index-1)}>← Previous</button><button onClick={()=>show(index+1)}>Next →</button><button onClick={()=>modal.current?.close()}>Close ×</button></div>
 <div className="inspectImage" onPointerDown={e=>e.currentTarget.setPointerCapture(e.pointerId)} onPointerMove={e=>{if(e.buttons)move(([x,y])=>[x+e.movementX,y+e.movementY])}}><img draggable={false} src={photo(p.image_id)} alt={'Patch '+p.image_id} style={{transform:'translate('+pan[0]+'px,'+pan[1]+'px) scale('+z+')'}}/></div>
 <label>Display zoom {z}× · drag to pan<input type="range" min="1" max="6" value={z} onChange={e=>{zoom(+e.target.value);move([0,0])}}/></label>
 <Follow id={p.image_id}/> <button onClick={()=>pair(p.image_id)}>{ids.includes(p.image_id)?"Remove comparison":"Add to comparison"}</button><InspectLinks id={p.image_id}/> Patch {p.image_id} · C{p.center} · {p.partition} · slide {p.slide} · patient {p.patient} · node {p.node} · ({p.x_coord}, {p.y_coord}) · {p.label?'tumour':'normal'}</>}</dialog>
 <h3>Where the patches come from</h3><p>Balanced sample from the <a href="https://huggingface.co/datasets/wltjr1007/Camelyon17-WILDS" target="_blank" rel="noreferrer">WILDS mirror ↗</a>. All 50 sampled slides contain tumour cells, including ITC. Normal patches can occur on positive slides. All 1,200 pilot records match official metadata. The full benchmark is pending.</p>
 <Centres d={d}/>
 <ContextBridge
   eyebrow={p ? `Selected specimen #${p.image_id} · C${p.center}` : 'Next step in the journey'}
   title="Move from raw specimen to stain and model analysis"
   description="Open the currently inspected tissue directly inside the stain workstation, slide coordinate viewer, or live classifier workbench."
   actions={[
     { to: p ? `/preprocessing?id=${p.image_id}` : '/preprocessing', label: 'Compare stains', primary: true, onClick: () => { if (p) follow(p.image_id); } },
     { to: '/viewer', label: 'Inspect slide', onClick: () => { if (p) follow(p.image_id); } },
     { to: p ? `/lab?id=${p.image_id}` : '/lab', label: 'Test model', onClick: () => { if (p) follow(p.image_id); } },
   ]}
 />
 </div>
}
