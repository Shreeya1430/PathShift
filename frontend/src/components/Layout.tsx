import {Specimen} from './Specimen'
import {ReactNode,useEffect,useRef,useState} from 'react'
import {Link,useLocation} from 'react-router-dom'
import {Menu,X,ArrowUpRight} from 'lucide-react'
import {routes,photo,samples,useStudy,avg} from '../lib/study'
export function Directory({close}:{close?:()=>void}){
 const {study}=useStudy()
 const curve=[1,2,4,8,16,32].map((k,i)=>[6+i*17,92-82*avg(study?.few.filter(r=>r.k===k&&r.model==='phikon').map(r=>r.accuracy)??[0])].join(',')).join(' ')
 const [active,set]=useState(0)
 useEffect(()=>{samples.forEach(id=>{const i=new Image();i.src=photo(id)})},[])
 return <div className="directory"><div>{routes.map(([path,title],i)=><Link key={path} viewTransition to={'/'+path} onClick={close} onMouseEnter={()=>set(i)} onFocus={()=>set(i)}><small>{String(i+1).padStart(2,'0')}</small>{title}<ArrowUpRight/></Link>)}</div>
 <figure data-mode={active} >
 {active===7&&study&&<svg className="previewLine" viewBox="0 0 100 100" aria-label="Phikon mean accuracy by patch budget"><polyline points={curve} fill="none" stroke="#fff" strokeWidth="2"/></svg>}
 {active===1&&<input aria-label="Preview Macenko comparison" className="previewSlider" type="range" onChange={e=>e.currentTarget.parentElement?.style.setProperty('--tone',e.target.value+'%')}/>}
 {active===1&&<img className="swatch" src="/api/patches/31026/image?stain=macenko" alt="Macenko preview" onError={e=>e.currentTarget.hidden=true}/>}
 <img style={{transform:'scale('+(1+(active%4)*.12)+') rotate('+(active%3-1)*6+'deg)'}} src={photo(samples[active%5])} alt="Pilot tissue detail"/>
 {[0,3,6,5,8].includes(active)&&<div className="contact">{samples.map((id,i)=><img key={active+"-"+id} style={{animationDelay:i*.09+'s'}} src={photo(id)} alt=""/>)}</div>}
 {[2,9].includes(active)&&<svg className="previewLine" viewBox="0 0 100 100">{[0,1,2,3,4].map(i=><g key={i} transform={'translate('+(8+i*18)+',30)'} stroke="ivory" fill="#571b32"><path d="M0 20h18"/><rect width="9" height="40" rx={active===9?4:0}/></g>)}</svg>}
 {active===10&&<strong className="briefCover">PathShift<br/><em>Research brief</em></strong>}
 <figcaption key={active}><b>{routes[active][1]}</b><br/>{routes[active][2]}</figcaption></figure></div>
}
export function Layout({children}:{children:ReactNode}){
 const end=useRef<HTMLDivElement>(null)
 useEffect(()=>{
 const el=end.current!
 let off:(()=>void)|undefined,done=false
 const io=new IntersectionObserver(([e])=>{
 if(!e.isIntersecting)return
 io.disconnect()
 import('./Stage').then(({slide,stage})=>{
 if(done)return
 off=stage(el,(scene,cam,canvas)=>{
 const specimen=slide(47644,2);scene.add(specimen)
 let x=0,y=0
 canvas.onpointermove=e=>{x=e.offsetX/canvas.clientWidth-.5;y=e.offsetY/canvas.clientHeight-.5}
 canvas.onpointerleave=()=>x=y=0
 return {draw:t=>{
 cam.position.z=Math.max(9,11/cam.aspect)
 specimen.rotation.set(-.44+y*.38,-.25+x*.35,.49+.045*Math.sin(t*.65))
 specimen.position.y=.13*Math.cos(t*.7)
 }}
 })
 })
 },{rootMargin:'350px'})
 io.observe(el);return()=>{done=true;io.disconnect();off?.()}
 },[])
 const dialog=useRef<HTMLDialogElement>(null),{pathname}=useLocation()
 const [live,set]=useState(false)
 useEffect(()=>{fetch('/api/health').then(r=>r.json()).then(x=>set(x.status==='ok')).catch(()=>set(false))},[pathname])
 const routeIdx=routes.findIndex(x=>'/'+x[0]===pathname)
 const progressPct=routeIdx>=0?Math.round(((routeIdx+1)/routes.length)*100):0
 return <><header className="mast"><Link viewTransition className="signature" to="/"><svg width="35" height="35" viewBox="-20 -20 40 40" aria-hidden>{Array.from({length:7},(_,i)=><ellipse key={i} cx="0" cy="-8" rx="6" ry="10" transform={'rotate('+i*360/7+')'} fill="none" stroke="currentColor" strokeWidth="1.5"/>)}</svg>PathShift</Link>
 <nav><Link viewTransition aria-current={pathname==='/research'?'page':undefined} to="/research">Research</Link><Link viewTransition aria-current={pathname==='/dataset'?'page':undefined} to="/dataset">Dataset</Link><Link viewTransition aria-current={pathname==='/lab'?'page':undefined} to="/lab">Laboratory</Link><Link viewTransition aria-current={pathname==='/results'?'page':undefined} to="/results">Results</Link></nav>
 <button onClick={()=>dialog.current?.showModal()}>Explore <Menu size={21}/></button></header>
 <dialog className="index" ref={dialog}><button onClick={()=>dialog.current?.close()}>Close <X/></button><Directory close={()=>dialog.current?.close()}/></dialog>
 <Specimen/><main key={pathname} className={'route route-'+pathname.slice(1)}>{pathname!=='/'&&<div className="mode">{live?'Local API connected':'Live tools unavailable'} · Saved pilot results · Research use only</div>}{children}{pathname!=='/'&&<div className="chapter-progress-wrap"><div className="chapter-progress-bar"><i style={{width:progressPct+'%'}}/></div><div className="chapter-progress-meta"><span>Journey step {String(Math.max(1,routeIdx+1)).padStart(2,'0')} / {routes.length}</span><span>{progressPct}% complete</span></div><nav className="neighbor">{[-1,1].map(n=>{const i=routeIdx>=0?routeIdx:0,r=routes[(i+n+routes.length)%routes.length];return <Link key={n} viewTransition to={'/'+r[0]}><small>{n<0?'← Previous chapter':'Continue journey →'}</small><br/>{r[1]}</Link>})}</nav></div>}</main>
 <footer className="closing closing-minimal"><section className="echo" aria-hidden ref={end}/>
 <div className="lastQuestion"><span>What changes.<br/><em>What remains.</em></span><button onClick={()=>window.scrollTo({top:0,behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'})}>Return to top ↑</button></div>
 <Link className="mark" to="/">Path<em>Shift</em></Link>
 <div className="closing-row"><small>For research use only.</small><div style={{display:'flex',gap:'1.25rem',alignItems:'center'}}><button type="button" onClick={()=>dialog.current?.showModal()}>All chapters</button><a href="https://registry.opendata.aws/camelyon/" target="_blank" rel="noreferrer">CAMELYON17 ↗</a><a href="https://wilds.stanford.edu/" target="_blank" rel="noreferrer">WILDS ↗</a></div></div></footer></>
}
