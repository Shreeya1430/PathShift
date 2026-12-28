import {useEffect,useState} from 'react'
import {Link} from 'react-router-dom'
type Count={positive:number,negative:number,total:number,excluded:number}
type Audit={pilot:Count,original:Count,catalog:Count,cohort:Count,verified:Count,patients:number,budgets:number[],folds:{name:string,train:Count,test:Count,patients:number,slides:number[]}[]}
export function Inventory({k,set}:{k:number,set:(k:number)=>void}){
 const [data,load]=useState<Audit>(),[index,select]=useState(0),[failed,fail]=useState(false)
 useEffect(()=>{fetch('/study/availability.json').then(r=>r.json()).then(load).catch(()=>fail(true))},[])
 if(!data)return <p>{failed?'Inventory unavailable. Run ml.data.availability.':'Matching patient and node identifiers…'}</p>
 const f=data.folds[index],a=f.train
 return <section className="inventory">
 <div className="fold"><label>Training population &nbsp;<select value={index} onChange={e=>select(+e.target.value)}>{data.folds.map((x,i)=><option key={i} value={i}>{x.name}</option>)}</select></label>
 <span>{a.total} source slides · {f.patients} patients · {a.excluded} excluded</span></div>
 <div className="racks">{(['positive','negative'] as const).map((label,j)=><div key={label}><strong>{a[label]} <em>{label}</em></strong>
 <div className="slots" key={index+'-'+k}>{Array.from({length:Math.max(k,a[label])},(_,i)=><i key={i} className={i>=a[label]?'missing':i>=k?'extra':''} style={{animationDelay:i*10+'ms'}} title={j?'Negative slide slot':'Positive slide slot'}/>)}</div>
 {Math.max(0,k-a[label])} additional {label} slides needed</div>)}</div>
 <small>Solid marks show available slides up to K. Faint marks are surplus. Dashed outlines are missing. Held-out evaluation has {f.test.positive} positive and {f.test.negative} negative slides and requires both classes.</small>
 <div className="scroll"><table><thead><tr>{['K','Positive needed','Positive available','Negative needed','Negative available','Eligibility'].map(x=><th key={x}>{x}</th>)}</tr></thead>
 <tbody>{data.budgets.map(n=><tr key={n} aria-selected={n===k} onClick={()=>set(n)}><td><button onClick={()=>set(n)}>{n}</button></td><td>{n}</td><td>{a.positive}</td><td>{n}</td><td>{a.negative}</td><td>{Math.min(a.positive,a.negative)<n?'Insufficient training slides':!f.test.positive||!f.test.negative?'Single-class test':'Eligible'}</td></tr>)}</tbody></table></div>
 <details id="requirements"><summary>Why {a.total} of {data.pilot.total} slides? · Dataset requirements</summary>
 <p>The pilot covers {data.pilot.total} distinct patient–node pairs from {data.patients} patients. WILDS trains on C0, C3 and C4. LOCO trains on four centres. Both exclude test patients. Stage labels come from stages.csv. ITC, micro and macro count as positive under this study’s definition. A normal patch cannot establish slide negativity.</p>
 <p>CAMELYON17 lists {data.catalog.positive} positive and {data.catalog.negative} negative slides. The separate download cohort targets {data.cohort.positive} positive and {data.cohort.negative} negative slides. At the last audit {data.verified.total} whole-slide files passed integrity checks. Extract comparable bags from both classes before running MIL.</p></details>
 <div className="fold"><a href="/study/availability.json" download>Download fold audit ↓</a><Link to="/dataset">Dataset explorer ↗</Link><Link to="/few-shot">Few-shot study ↗</Link></div>
 </section>
}
