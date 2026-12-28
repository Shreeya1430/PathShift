import {Tour} from './Tour'
import {useSpecimen} from './Specimen'
import {sceneAt,span,stops} from './Timeline'
import {Chapters} from './Chapters'
import {traverse,Session,Projection} from './Traverse'
import {useStudy,samples,models} from '../lib/study'
import {texture} from './Stage'
import {useEffect,useRef,useState} from 'react'
import * as T from 'three'
import {gsap} from 'gsap'
import {ScrollTrigger} from 'gsap/ScrollTrigger'
import {slide,stage,reduced} from './Stage'
import '../styles/dive.css'
gsap.registerPlugin(ScrollTrigger)
const clamp=T.MathUtils.clamp
function cells(){
 const field=new T.Group(),geo=new T.SphereGeometry(1,44,32)
 const uniforms={time:{value:0},stain:{value:0}}
 const film=new T.ShaderMaterial({transparent:true,depthWrite:false,uniforms,
 vertexShader:`uniform float time;varying vec3 point,n,v;
 void main(){vec3 p=position;float a=sin(p.x*5.+time)*sin(p.y*4.+p.z*3.)*.085+cos(p.y*7.-time)*.046;
 point=p*(1.+a);n=normalMatrix*normal;vec4 q=modelViewMatrix*vec4(point,1.);v=-q.xyz;gl_Position=projectionMatrix*q;}`,
 fragmentShader:`varying vec3 point,n,v;uniform float stain,time;
 void main(){float f=1.-abs(dot(normalize(n),normalize(v)));
 float k=sin(point.x*15.+sin(point.y*19.))*cos(point.z*21.+time);
 float grain=fract(sin(dot(floor(point.xy*420.),vec2(65.3,17.1)))*4687.);
 vec3 col=mix(vec3(.99,.48,.42),vec3(.76,.29,.51),stain);
 float shine=pow(max(0.,dot(normalize(n),normalize(vec3(-.6,.7,.5)))),19.);
 gl_FragColor=vec4(col+f*.42+shine*.62+grain*.07,.16+.55*f+shine*.44+.06*k+grain*.07);}`})
 const background=new T.Group(),coarse=new T.SphereGeometry(1,18,12)
 const membrane=film.clone();membrane.uniforms=uniforms
 membrane.vertexShader=film.vertexShader.replace('normalMatrix*normal','normalMatrix*mat3(instanceMatrix)*normal').replace('modelViewMatrix*vec4','modelViewMatrix*instanceMatrix*vec4')
 const shells=new T.InstancedMesh(coarse,membrane,41)
 const nuclei=new T.InstancedMesh(coarse,new T.MeshStandardMaterial({roughness:.43}),41)
 const grains=new T.InstancedMesh(new T.IcosahedronGeometry(1,0),new T.MeshStandardMaterial({color:0xf49684}),41*8)
 for(const mesh of [shells,nuclei,grains]){mesh.frustumCulled=false;mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);background.add(mesh)}
 const grainOffsets=Array.from({length:8},(_,j)=>new T.Matrix4().makeScale(.043,.043,.043).setPosition(.68*Math.cos(j*2.4),.62*Math.sin(j*2.4),.39*Math.sin(j*14)))
 const coreOffset=new T.Matrix4().makeScale(.55,.48,.56).setPosition(-.1,0,0),temp=new T.Matrix4()
 function sync(){
 background.position.copy(field.position);background.scale.copy(field.scale)
 for(let i=1;i<42;i++){
 const g=field.children[i];g.updateMatrix()
 shells.setMatrixAt(i-1,g.matrix)
 nuclei.setMatrixAt(i-1,temp.multiplyMatrices(g.matrix,coreOffset))
 grainOffsets.forEach((m,j)=>grains.setMatrixAt((i-1)*8+j,temp.multiplyMatrices(g.matrix,m)))
 }
 for(const mesh of [shells,nuclei,grains])mesh.instanceMatrix.needsUpdate=true
 }
 for(let i=0;i<42;i++){
 const cell=new T.Group(),shell=new T.Mesh(geo,film)
 cell.add(shell)
 if(i){shell.visible=false;nuclei.setColorAt(i-1,new T.Color(i%2?0x75233d:0x912949))}else{
 const core=new T.Mesh(geo,new T.MeshStandardMaterial({color:i%2?0x75233d:0x912949,roughness:.43}))
 core.scale.set(.55,.48,.56);core.position.x=-.1;cell.add(core)
 const vesicles=new T.InstancedMesh(new T.IcosahedronGeometry(1,1),new T.MeshStandardMaterial({color:0xf49684}),24)
 for(let j=0;j<24;j++){const r=.02+.032*Math.sin(j)**2;vesicles.setMatrixAt(j,new T.Matrix4().makeScale(r,r,r).setPosition(.68*Math.cos(j*2.4),.62*Math.sin(j*2.4),.39*Math.sin(j*14)))}
 cell.add(vesicles)}
 const s=i?.27+.68*Math.sin(i*2.7)**2:1.32
 cell.scale.set(s*1.12,s*(.74+.23*Math.cos(i)),s)
 if(i)cell.position.set(Math.sin(7*i)*5,Math.cos(11*i)*3,-10+14*(i%13)/13)
 field.add(cell)}
 return {field,uniforms,background,sync}
}
export function Dive({onModel,onBudget}:{onBudget:(k:number)=>void,onModel:(m:number)=>void}){
 const map=useRef<HTMLDialogElement>(null)
 const titles=['Specimen','Microscope','Cells','Staining','Centres','Patches','Features','Learning','Evidence','Explore']
 const captions=['Rotate the glass mount','Inspect the central label region','Explore illustrative anatomy','Compare stain transformations','Compare hospital samples','Search the pilot archive','Trace an encoder vector','Vary labels per class','Inspect held-out predictions','Open the research tools']
 const preview=(i:number)=><><img alt="" src={'/samples/'+samples[i<3?2:i%5]+'.png'}/><b>{titles[i]}</b><small>{captions[i]}</small></>
 const {study}=useStudy()
 const [phase,move]=useState(0)
 const [settings,change]=useState({touch:false,page:0,site:-1,truth:-1,query:"",tone:0,free:true,other:-1,c:2,index:0,budget:4,errors:false,focus:0,id:47644,model:0,by:false,reset:0,inspect:false,zoom:false})
 const [projections,load]=useState<Record<string,Projection>>()
 const update=(v:Partial<Session>)=>{if(v.budget)onBudget(v.budget);if(v.model!==undefined)onModel(v.model);change(prev=>({...prev,...v}))}
 const [neighbours,near]=useState<Record<string,number[][][]>>()
 const centre=useRef((v:number)=>{const c=v<5?v:samples.indexOf(v);if(c>=0)change(prev=>({...prev,c,id:samples[c],zoom:false,inspect:false}))}).current
 const session=useRef<Session>(null!)
 const pinned=useSpecimen()
 useEffect(()=>{if(study&&pinned!==null){
 const index=study.patches.findIndex(p=>p.image_id===pinned)
 if(index>=0)change(prev=>({...prev,index,inspect:true,focus:prev.focus+1,query:'',truth:-1,site:-1,page:0}))
 }},[study,pinned])
 const anchor=study?.patches.findIndex(r=>r.image_id===settings.id)??0
 session.current={...settings,index:settings.inspect?settings.index:Math.max(0,anchor),study,projections,centre,neighbours:neighbours?.[models[settings.model]],select:index=>update({index,inspect:true,focus:settings.focus+1})}
 useEffect(()=>{if(study)fetch('/study/neighbours.json').then(r=>r.json()).then(x=>{if(study.patches.every((p,i)=>x.ids[i]===p.image_id))near(x)}).catch(()=>{})},[study])
 useEffect(()=>{if(study)fetch('/study/projection.json').then(r=>r.json()).then(x=>{
 if(models.every(m=>study.patches.every((p,i)=>x[m].ids[i]===p.image_id)))load(x)}).catch(()=>{})},[study])
 const root=useRef<HTMLDivElement>(null),mount=useRef<HTMLDivElement>(null)
 const [q,quality]=useState(localStorage.getItem('quality')||'Balanced'),[label,set]=useState('Membrane')
 useEffect(()=>{
 const el=root.current!
 let p=0,tail=0
 const trigger=ScrollTrigger.create({trigger:el,start:'top top',end:'bottom bottom',onUpdate:self=>{
 const y=self.progress*span;p=Math.min(1,y/4);tail=sceneAt(y);move(Math.round(tail*100)/100)
 el.style.setProperty('--read',String(T.MathUtils.smoothstep(tail,8,9.25)))
 const milestones=[...stops,span]
 const part=Math.max(1,milestones.findIndex(v=>v>=y))
 el.style.setProperty('--progress',String((part-1+(y-milestones[part-1])/(milestones[part]-milestones[part-1]))/9))
 el.style.setProperty('--depart',String(T.MathUtils.smoothstep(tail,0,.4)));el.style.setProperty('--exit',String(Math.min(1,p*6)));el.dataset.step=p<.16?'glass':p<.48?'lens':'cell'
 el.style.setProperty('--iris',String(clamp((p-.11)*5,0,1)*clamp((.56-p)*7,0,1)))}})
 const seek=(e:KeyboardEvent)=>{
 if(!['ArrowUp','ArrowDown'].includes(e.key)||!(e.target instanceof Element)||!e.target.closest('.reticle'))return
 e.preventDefault()
 const d=(trigger.end-trigger.start)/span
 const sign=e.key==='ArrowUp'?-1:1
 window.scrollTo({top:window.scrollY+sign*d*(e.shiftKey?.25:.05),behavior:'instant'})
 }
 el.addEventListener('keydown',seek)
 const clean=stage(mount.current!,(scene,cam,canvas)=>{
 const specimen=slide(47644,2),{field,uniforms,background,sync}=cells()
 const trip=traverse(scene,cam,canvas,()=>session.current)
 const probeScale=new T.Vector3(),radii=field.children.map(g=>g.scale.clone()),ray=new T.Raycaster()
 let hot=-1,start=0
 function inspect(e:PointerEvent){
 hot=-1
 if(u<.51||tail>0)return
 const b=canvas.getBoundingClientRect()
 ray.setFromCamera(new T.Vector2((e.clientX-b.left)*2/b.width-1,1-(e.clientY-b.top)*2/b.height),cam)
 const hit=ray.intersectObjects(field.children.map(o=>o.children[0]),false)[0]
 if(hit)hot=field.children.findIndex(g=>g===hit.object.parent)
 canvas.style.cursor=hot>=0?'pointer':'grab'
 }
 canvas.onclick=e=>{if(u>.51&&!tail&&hot>=0&&Math.abs(e.clientX-start)<5)set(prev=>prev==='Nucleus'?'Cytoplasm':'Nucleus')}
 const original=field.children.map(g=>g.position.clone())
 const core=field.children[0].children[1] as T.Mesh<T.SphereGeometry,T.MeshStandardMaterial>
 const tissue=texture(47644),morph={value:0},resolution={value:new T.Vector2()}
 const optics= new Map([[47644,tissue]])
 const current={value:tissue}
 core.material.onBeforeCompile=shader=>{
 shader.uniforms.morph=morph;shader.uniforms.tissue=current;shader.uniforms.resolution=resolution
 shader.fragmentShader='uniform vec2 resolution;uniform float morph;uniform sampler2D tissue;\n'+shader.fragmentShader.replace('#include <opaque_fragment>',`
 vec2 flatUV=(gl_FragCoord.xy-.5*resolution)/max(resolution.x,resolution.y)+.5;
 vec2 uv2=mix(normal.xy*.48+.5,flatUV,smoothstep(.25,.99,morph));
 uv2+=.015*sin(uv2.yx*18.+sin(uv2*31.))*sin(morph*3.14159);
 float change=smoothstep(.0,1.,morph+.16*sin(uv2.x*26.)*sin(uv2.y*21.)*sin(morph*3.14159));
 outgoingLight=mix(outgoingLight,texture2D(tissue,uv2).rgb,change);
 #include <opaque_fragment>`)}
 const shell=field.children[0].children[0] as T.Mesh<T.SphereGeometry,T.ShaderMaterial>
 shell.material.uniforms.membraneExit={value:0}
 shell.material.fragmentShader='uniform float membraneExit;\n'+shell.material.fragmentShader.replace('grain*.07);','grain*.07);gl_FragColor.a*=1.-membraneExit;')
 scene.add(specimen,field,background);field.position.z=-6
 let x=0,y=0,rx=0,ry=0,drag=false,dx=0,dy=0,t0=performance.now(),u=p
 canvas.onpointerdown=e=>{start=e.clientX;inspect(e);drag=true;canvas.setPointerCapture(e.pointerId)}
 canvas.onlostpointercapture=()=>drag=false
 canvas.onpointermove=e=>{if(!drag&&!tail)inspect(e);x=e.clientX/innerWidth-.5;y=e.clientY/innerHeight-.5
 if(drag&&!tail&&e.isPrimary){dx+=e.movementX*.011;dy+=e.movementY*.011}}
 canvas.onpointerleave=()=>{hot=-1;x=y=0}
 return {stop(){trip.stop();optics.forEach(tex=>tex.dispose())},draw:t=>{
 if(!tail&&cam.position.x!==0)cam.position.x=0
 if(tail>=1.38){field.visible=background.visible=false;specimen.visible=false;u=1;return trip.draw(tail,t)}
 if(tail<1.34){cam.rotation.set(0,0,0);cam.position.x=cam.position.y=0;canvas.style.touchAction="pan-y"}
 u+= (p-u)*(reduced?1:.17)
 const enter=clamp(1-u*5,0,1),mobile=cam.aspect<.93,a=cam.aspect
 const z=mobile?10.9/a:Math.max(8,19.6/a)
 if(tail<1.38)cam.position.z=u<.41?T.MathUtils.lerp(z,.52,Math.pow(u/.41,.74)):T.MathUtils.lerp(.52,-1.7,(u-.41)/.59)
 specimen.visible=tail===0&&cam.position.z>.115
 const intro=reduced?0:Math.pow(clamp(1-(performance.now()-t0)/1350,0,1),3)
 rx+=(x-rx)*.07;ry+=(y-ry)*.07
 if(!drag&&enter){dx*=.93;dy*=.93}
 specimen.position.set(-.66+enter*(.66+(mobile?0:z*a*.124)),enter*((mobile?-.115*z:0)+.075*Math.sin(t)),0)
 specimen.rotation.set(enter*(-.43+ry*.35+dy+intro),enter*(-.24+rx*.5+dx+.05*Math.sin(t*.7)),enter*(.56+.045*Math.cos(t*.6)-intro*.56),'ZXY')
 field.visible=u>.36;uniforms.time.value=t*.48;uniforms.stain.value=clamp((u-.69)*4,0,1)
 field.scale.setScalar(mobile?.46:1);field.position.x=(mobile?0:.68)+rx*.36;field.position.y=(mobile?-.55:0)+ry*.3
 field.children.forEach((g,i)=>{g.scale.lerp(probeScale.copy(radii[i]).multiplyScalar(hot===i&&!tail?1.09:1),.16);g.rotation.set(i?i+t*.05:dy,i?i+t*.08:dx+t*.16,i*.7)})
 const out=T.MathUtils.smoothstep(tail,.05,.74)
 const id=session.current.id
 if(!optics.has(id))optics.set(id,texture(id))
 current.value=optics.get(id)!
 resolution.value.set(canvas.width,canvas.height)
 morph.value=T.MathUtils.smoothstep(tail,.36,.76);shell.material.uniforms.membraneExit.value=out
 field.children.forEach((g,i)=>{if(i)g.position.copy(original[i]).multiplyScalar(1+out*5)})
 field.position.x=field.position.x*(1-out)+.132*out;field.position.y*=1-out;field.scale.lerp(new T.Vector3(1,1,1),out);field.children[0].rotation.y*=1-out
 core.scale.set(.55,.48,.56).multiplyScalar(1+out*1.4)
 field.visible=field.visible&&tail<.84
 background.visible=field.visible&&out<.99
 if(background.visible)sync()
 if(tail>0&&tail<.85)cam.position.z-=out*1.94
 return trip.draw(tail,t)
 }} })
 return()=>{el.removeEventListener("keydown",seek);clean?.();trigger.kill()}
 },[])
 return <div ref={root} style={{height:(span+1)*100+"svh"}} className="dive" data-step="glass" id="step0"><Tour/><div className="surface">
 <div className="print"><small>01 &nbsp; / &nbsp; Computational pathology</small><h1>Path<em>Shift</em></h1><h2>The same disease.<br/><em>A different appearance.</em></h2><p>Exploring how machines interpret tissue across hospitals, stains and limited labelled data.</p></div>
 <div ref={mount} className="space" role="img" aria-label="Interactive glass slide with patch 47644, followed by illustrative cells"/>
 <div className="ocular"/><aside className="micro"><small>02 / Real H&amp;E · C2</small><h2>Into the tissue.</h2>Patch 47644 · 96 × 96 pixels<br/>The central 32 × 32 pixels determine the tumour label.</aside>
 <aside className="cyto"><small>03 / Illustrative cells</small><h2>What happens when the same tissue <em>looks different?</em></h2>
 {['Membrane','Cytoplasm','Nucleus','Hide'].map(l=><button key={l} aria-pressed={l===label} onClick={()=>set(l)}>{l}</button>)}
 <p>{label==='Membrane'?'The translucent boundary around the cell.':label==='Cytoplasm'?'The region between the membrane and nucleus.':label==='Nucleus'?'The darker structure inside the cell.':''}</p></aside>
 <div className="rim"><a href="#part4">↓ &nbsp; Scroll to explore</a><span>Drag to rotate &nbsp; / &nbsp; Illustrative specimen mount</span><select aria-label="Rendering quality" value={q} onChange={e=>{quality(e.target.value);localStorage.setItem('quality',e.target.value)}}>{['High','Balanced','Low'].map(x=><option key={x}>{x}</option>)}</select></div>
 <Chapters phase={phase} s={session.current} update={update}/>
 <nav className="reticle" aria-label="Research journey" title="Arrow keys for fine movement · Shift for larger steps">{titles.map((n,i)=><a key={n} href={'#part'+(i+1)} aria-label={n}><span>{preview(i)}</span></a>)}<i/><button aria-label="Journey overview" onClick={()=>map.current?.showModal()}>⊕</button></nav>
 <dialog className="journey" ref={map}><button onClick={()=>map.current?.close()}>Close ×</button><h2>Research journey</h2><section>{titles.map((n,i)=><a href={'#part'+(i+1)} key={n} onClick={()=>map.current?.close()}>{preview(i)}</a>)}</section></dialog>
 </div>{stops.map((top,i)=><span className="waypoint" key={i} id={'part'+(i+1)} style={{top:top*100+'svh'}}/>)} </div>
}
