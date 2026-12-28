import {useState} from 'react'
import {models,names,useStudy,pct,Run,photo} from '../lib/study'
const download=(obj:unknown)=>'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(obj,null,2))
export function Ledger(){
 const {study:d,waiting}=useStudy()
 const [filters,set]=useState(['','','','']),[query,search]=useState(''),[a,one]=useState(new URLSearchParams(location.search).get('run')||''),[b,two]=useState(''),[table,view]=useState(false)
 if(!d)return <p>{waiting}</p>
 const rows=[...d.runs,...d.few],keys=['model','protocol','center','seed'] as const
 const pool=rows.filter(r=>keys.every((k,i)=>!filters[i]||String(r[k])===filters[i])&&(r.id+' '+r.strategy).toLowerCase().includes(query.toLowerCase()))
 const current=pool.find(r=>r.id===a)??pool[0]
 const compatible=current?rows.filter(r=>r.id!==current.id&&r.protocol===current.protocol&&r.seed===current.seed&&r.center===current.center&&r.k===current.k&&r.n===current.n&&r.train===current.train):[]
 const other=compatible.find(r=>r.id===b)??compatible[0]
 const label=(r:Run)=>[r.protocol,'C'+r.center,names[models.indexOf(r.model)],r.strategy,r.k?'K '+r.k:'','seed '+r.seed].join(' · ')
 return <div className="ledger"><div className="filters"><input aria-label="Search run" placeholder="Run ID or strategy" value={query} onChange={e=>search(e.target.value)}/>{keys.map((k,i)=><select key={k} aria-label={'Run '+k} value={filters[i]} onChange={e=>set(filters.map((s,j)=>i===j?e.target.value:s))}><option value="">All · {k}</option>{[...new Set(rows.map(r=>r[k]))].map(v=><option key={v}>{v}</option>)}</select>)}</div>
 <div className="editionBar"><span>{pool.length} saved runs</span><button onClick={()=>view(!table)}>{table?'Visual comparison':'Compact table'}</button><a download="pilot-runs.json" href={download(pool.map(({roc,support,probabilities,errors,...r})=>r))}>Export metrics ↓</a></div>
 {!current?<p>No saved run matches. <button onClick={()=>{set(['','','','']);search('')}}>Reset filters</button></p>:<>
 {table&&<div className="scroll" style={{maxHeight:360}}><table><thead><tr><th>Run</th><th>Accuracy</th><th>AUROC</th></tr></thead><tbody>{pool.map(r=><tr key={r.id}><td><button onClick={()=>{one(r.id);view(false)}}>{label(r)}</button></td><td>{pct(r.accuracy)}</td><td>{r.auroc.toFixed(4)}</td></tr>)}</tbody></table></div>}
 <div className="bookDark"><small>Matched protocol · test centre · seed · budget · split sizes</small><div className="spread">{[current,other].map((r,i)=>r?<section key={i}>
 <label>{i?'B / Compatible runs':'A / Selected run'}<select value={r.id} onChange={e=>i?two(e.target.value):one(e.target.value)}>{(i?compatible:pool).map(x=><option key={x.id} value={x.id}>{label(x)}</option>)}</select></label>
 <strong className="findingValue">{pct(r.accuracy)}</strong>Accuracy · {r.auroc.toFixed(4)} AUROC
 <svg viewBox="0 0 320 90" aria-label="Accuracy on a 0–100% scale"><path d="M5 48H315" stroke="#966775"/><path d="M5 48H315" stroke="#f3ac9b" strokeWidth="9" pathLength="1" strokeDasharray="1" style={{strokeDashoffset:1-r.accuracy,transition:'stroke-dashoffset .65s'}}/></svg>
 <details><summary>Run details</summary><p>{r.id} · {r.train} training · {r.n} evaluation · {r.errors.length} errors</p><div className="strip">{r.errors.slice(0,5).map(id=><img width="48" key={id} src={photo(id)} alt={'Error '+id}/>)}</div><a href={download(r)} download={r.id+'.json'}>Save run ↓</a></details></section>:<p key={i}>No compatible comparison.</p>)}</div>
 {other&&<p>B minus A · {((other.accuracy-current.accuracy)*100).toFixed(2)} pp · changed {['model','strategy'].filter(k=>current[k as keyof Run]!==other[k as keyof Run]).join(' and ')}</p>}</div></>}</div>
}

export function Replicate(){
 const [win,windows]=useState(true),[gpu,device]=useState(false),[at,set]=useState(0),[copied,copy]=useState('')
 const py=win?'.\\.venv\\Scripts\\python.exe':'.venv/bin/python'
 const stages=[
 ['Environment',win?'py -3.11 -m venv .venv':'python3.11 -m venv .venv','.venv','Start in a fresh repository checkout. Keep the pilot environment separate from full WILDS.'],
 ['Dependencies',py+' -m pip install -r requirements.txt','Python packages','Use a compatible PyTorch build. CUDA extraction needs a supported GPU and drivers.'],
 ['Dataset',py+' -m ml.data.download_cohort --per-center-per-class 120','data/manifest.csv','Public pilot mirror. Compare coordinates with official metadata before comparing results. Preserve the original data and stage labels.'],
 ['Models',py+' -m ml.models.check_access','Access status','Phikon and ImageNet baselines use public weights. UNI and CONCH require separate permissions. Never publish credentials or gated weights.'],
 ['Features',py+' -m ml.experiments.extract_features --backbones phikon resnet50_imagenet densenet121_imagenet --stain-modes raw stain_aug --device '+(gpu?'cuda':'cpu'),'artifacts/protocol_v2/features','Fit stain references within each training fold. CPU is the recorded pilot configuration.'],
 ['Training',py+' -m ml.experiments.run_experiments --backbones phikon resnet50_imagenet densenet121_imagenet --seeds 42 123 2024','artifacts/protocol_v2/results','Includes evaluation. Keep repeated seeds and held-out centres distinct.'],
 ['Evaluation',py+' -m ml.experiments.evidence','frontend/public/study/evidence.json','Export the saved pilot, including the support sets. This step requires the original pilot caches and result files.'],
 ['Verification',py+' -m ml.experiments.export_cases','frontend/public/study/cases.json','Checks held-out identities, errors and probabilities against saved runs.']
 ]
 const step=stages[at]
 return <div className="edition reproduce"><div className="editionBar">{['Windows','Linux','CPU','CUDA'].map((name,i)=><button key={name} aria-pressed={[win,!win,!gpu,gpu][i]} onClick={()=>{i<2?windows(i===0):device(i===3);copy('')}}>{name}</button>)}</div>
 <div className="spread"><nav>{stages.map(([n],i)=><button key={n} aria-pressed={at===i} onClick={()=>{set(i);copy('')}}>0{i+1}　{n}</button>)}</nav>
 <div key={at} className="phaseRead"><small>Pilot recipe · {gpu?'CUDA feature preview · availability unverified':'CPU'} · commands only</small><h2>{step[0]}</h2><p>{step[3]}</p><pre>{step[1]}</pre><button onClick={async()=>{try{await navigator.clipboard.writeText(step[1]);copy('Copied')}catch{copy('Select and copy the command above')}}}>{copied||'Copy command'}</button><details><summary>Expected output</summary>{step[2]}</details></div></div>
 <a href={download(stages.map(([stage,command,output])=>({stage,command,output})))} download="pilot-recipe.json">Download workflow ↓</a>　<a href="https://wilds.stanford.edu/">WILDS ↗</a>　<a href="https://camelyon17.grand-challenge.org/">CAMELYON17 ↗</a></div>
}

