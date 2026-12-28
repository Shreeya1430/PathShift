import {useEffect,useRef,useState} from 'react'
import {createPortal} from 'react-dom'

// A visitor-controlled pass through the actual scroll timeline.
export function Tour(){
 const [mode,set]=useState<'idle'|'playing'|'paused'>('idle')
 const [top,atTop]=useState(true)
 const progress=useRef<HTMLProgressElement>(null)
 useEffect(()=>{
 const scroll=()=>atTop(scrollY<innerHeight*.22)
 scroll();window.addEventListener('scroll',scroll,{passive:true})
 return ()=>window.removeEventListener('scroll',scroll)
 },[])
 useEffect(()=>{
 if(mode!=='playing')return
 let frame=0,last=0,elapsed=0
 const offset=(el:Element)=>el.getBoundingClientRect().top+scrollY
 const read=()=>[...Array.from({length:10},(_,i)=>offset(document.getElementById('part'+(i+1))!)),document.documentElement.scrollHeight-innerHeight]
 let positions=read()
 const resize=()=>{positions=read()}
 const duration=[4300,5300,6600,6200,6200,6000,6800,6500,8300,5400]
 let index=Math.max(0,positions.filter(y=>y<=scrollY+1).length-1)
 if(index===duration.length)index=0
 const start=scrollY
 let first=true
 const tick=(now:number)=>{
 if(last)elapsed+=Math.min(140,now-last)
 last=now
 const f=Math.min(1,elapsed/duration[index])
 const a=first?start:positions[index],b=positions[index+1]
 const u=Math.max(0,Math.min(1,(f-.12)/.88))
 window.scrollTo({top:a+(b-a)*u*u*(3-2*u),behavior:'instant'})
 if(progress.current)progress.current.value=(index+f)/duration.length
 if(f===1){elapsed=0;first=false;if(++index===duration.length){set('idle');return}}
 frame=requestAnimationFrame(tick)
 }
 const pause=(e:Event)=>{
 if(e.target instanceof Element&&e.target.closest('.tour'))return
 if(e instanceof KeyboardEvent&&e.key==='Escape')set('idle')
 else set('paused')
 }
 frame=requestAnimationFrame(tick)
 window.addEventListener('resize',resize)
 const events=['wheel','pointerdown','keydown','visibilitychange']
 events.forEach(name=>document.addEventListener(name,pause,{passive:true}))
 return ()=>{cancelAnimationFrame(frame);window.removeEventListener('resize',resize);events.forEach(name=>document.removeEventListener(name,pause))}
 },[mode])
 if(!top&&mode==='idle')return null
 return createPortal(<div className="tour">
 <button onClick={()=>set(mode==='playing'?'paused':'playing')}>{mode==='playing'?'Ⅱ  Pause':mode==='paused'?'▷  Resume':'▷  Play journey'}</button>
 {mode!=='idle'&&<><progress ref={progress} max={1} aria-label="Tour progress"/><button aria-label="End tour" onClick={()=>set('idle')}>×</button></>}
 </div>,document.body)
}
