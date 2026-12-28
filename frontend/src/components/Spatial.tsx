import {useEffect,useRef,useState} from 'react'
import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {stage,slide,texture,reduced} from './Stage'
import {Study,samples,models,names,photo,pct} from '../lib/study'
export function Archive({c,set}:{c:number,set:(n:number)=>void}){
 const ref=useRef<HTMLDivElement>(null),current=useRef(c);current.current=c
 useEffect(()=>stage(ref.current!,(scene,cam,canvas)=>{
 const deck=samples.map((id,i)=>slide(id,i));scene.add(...deck)
 let x=0,pos=2
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);x=e.clientX}
 canvas.onpointerup=e=>{
 const b=canvas.getBoundingClientRect(),diff=x-e.clientX
 if(Math.abs(diff)>25)set((current.current+Math.sign(diff)+5)%5)
 else{
 const ray=new T.Raycaster();ray.setFromCamera(new T.Vector2((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2),cam)
 const o=ray.intersectObjects(deck,true)[0]?.object.parent
 const i=deck.findIndex(v=>v===o);if(i>=0)set(i)
 }}
 return {draw:t=>{
 pos+=(current.current-pos)*(reduced?1:.11)
 cam.position.z=Math.max(12,9/cam.aspect)
 deck.forEach((g,i)=>{const a=(i-pos)*1.256637
 g.position.set(Math.sin(a)*Math.min(6.6,cam.aspect*3.1),.09*Math.cos(t+i),4.4*(Math.cos(a)-1))
 g.rotation.set(-.2,.65*Math.sin(a),1.08+.22*Math.cos(a))})
 }}
 }),[set])
 return <><div className="space gallery3" ref={ref} tabIndex={0} role="group" aria-label="Slide carousel, use left and right arrows" onKeyDown={e=>{if(['ArrowRight','ArrowLeft'].includes(e.key))set((c+(e.key==='ArrowRight'?1:4))%5)}}/>
 <div className="choices">{samples.map((id,i)=><button key={id} onClick={()=>set(i)} aria-pressed={i===c}>C{i}</button>)}<a target="_blank" rel="noreferrer" href={photo(samples[c])}>Open patch ↗</a></div></>
}
export function Structure({id=47644,model='phikon',scroll=false}:{id?:number,model?:string,scroll?:boolean}){
 const ref=useRef<HTMLDivElement>(null),p=useRef(0),[step,set]=useState(0)
 const index=models.indexOf(model)
 useEffect(()=>stage(ref.current!,(scene,cam,canvas)=>{
 const map=texture(id),tiles=new T.Group();scene.add(tiles)
 for(let i=0;i<16;i++){
 const geo=new T.PlaneGeometry(.996,.996),uv=geo.attributes.uv
 for(let j=0;j<4;j++)uv.setXY(j,(i%4+uv.getX(j))/4,(Math.floor(i/4)+uv.getY(j))/4)
 tiles.add(new T.Mesh(geo,new T.MeshBasicMaterial({map,side:T.DoubleSide})))}
 const layers=new T.Group();scene.add(layers)
 const n=index===0?12:4
 for(let i=0;i<n+2;i++){
 const layer=new T.Mesh(new T.BoxGeometry(.115,i<n?3:i===n?2:.6,i<n?2.9:.5),new T.MeshStandardMaterial({color:i<n?0xe9bbc2:0xe6a094,transparent:true,opacity:.48}))
 layer.position.x=-1+i*4.8/(n+1);layers.add(layer)
 layers.add(new T.LineSegments(new T.EdgesGeometry(layer.geometry),new T.LineBasicMaterial({color:0xf5c1a8})))
 layers.children[layers.children.length-1].position.x=layer.position.x}
 let u=0,rot=0
 canvas.onpointermove=e=>{if(e.buttons)rot+=e.movementX*.008}
 return {draw:t=>{
 const target=scroll?T.MathUtils.clamp((innerHeight-canvas.getBoundingClientRect().top)/(innerHeight+canvas.clientHeight),0,1):p.current
 u+=(target-u)*(reduced?1:.1)
 cam.position.z=Math.max(9,14/cam.aspect)
 const f=T.MathUtils.smoothstep(u,.22,.78)
 tiles.rotation.y=rot+f*.68;tiles.position.x=-3.4*f;tiles.scale.setScalar(1-.55*f)
 tiles.children.forEach((m,i)=>{
 const gap=1+Math.sin(u*Math.PI)*.34
 m.position.set((i%4-1.5)*gap,(Math.floor(i/4)-1.5)*gap,i===10?2.8*Math.sin(u*Math.PI):Math.sin(i+t)*Math.sin(u*Math.PI)*.62)})
 layers.scale.setScalar(Math.max(.001,f));layers.rotation.y=rot-.47;layers.rotation.x=.22
 }}
 }),[id,index,scroll])
 return <div><div className="space network3" ref={ref}/>{!scroll&&<input type="range" min="0" max="100" value={step} onChange={e=>{set(+e.target.value);p.current=+e.target.value/100}} aria-label="Unfold model"/>}
 <small>Conceptual division of patch {id} · drag to rotate · {index===0?'12 transformer blocks → 768':index===1?'4 residual stages → 2,048':index===2?'4 dense blocks → 1,024':'encoder → feature'} dimensions → classification head. The tiles illustrate spatial processing only.</small></div>
}
type Projection={ids:number[],points:number[][],variance:number[],predictions:number[]}
export function Cloud({d}:{d:Study}){
 const ref=useRef<HTMLDivElement>(null),[data,load]=useState<Record<string,Projection>>(),[model,choose]=useState(0),[filter,set]=useState(-1),[by,colour]=useState(false),[selected,pick]=useState(0),[reset,home]=useState(0)
 const projection=data?.[models[model]],patch=d.patches[selected],params=useRef({model,filter,by})
 params.current={model,filter,by}
 useEffect(()=>{fetch('/study/projection.json').then(r=>r.json()).then(x=>{
 if(models.every(m=>d.patches.every((p,i)=>x[m].ids[i]===p.image_id)))load(x)
 }).catch(()=>{})},[d])
 useEffect(()=>{
 if(!data)return
 return stage(ref.current!,(scene,cam,canvas)=>{
 const controls=new OrbitControls(cam,canvas);controls.enableDamping=true;controls.minDistance=.5;controls.maxDistance=40
 const points=new T.InstancedMesh(new T.IcosahedronGeometry(.052,1),new T.MeshBasicMaterial(),d.patches.length)
 points.frustumCulled=false;scene.add(points)
 const spaces=models.map(m=>{const a=data[m].points.map(v=>new T.Vector3().fromArray(v)),scale=4/Math.max(...a.map(v=>v.length()));return a.map(v=>v.multiplyScalar(scale))})
 const pos=spaces[params.current.model].map(v=>v.clone()),mat=new T.Matrix4(),ray=new T.Raycaster()
 let focus=-1,down=0,key='',anim=1
 canvas.onpointerdown=e=>down=e.clientX
 function hit(e:PointerEvent){
 const b=canvas.getBoundingClientRect()
 ray.setFromCamera(new T.Vector2((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2),cam)
 return ray.intersectObject(points)[0]?.instanceId}
 canvas.onpointermove=e=>{if(!e.buttons){const i=hit(e);if(i!=null)pick(i)}}
 canvas.onpointerup=e=>{if(Math.abs(e.clientX-down)<4){const i=hit(e);if(i!=null){pick(i);focus=i}}}
 controls.addEventListener('start',()=>focus=-1)
 return {stop:()=>controls.dispose(),draw:()=>{
 const {model,filter,by}=params.current,k=[model,filter,by].join()
 if(k!==key){key=k;anim=reduced?1:55;focus=-1}
 const changed=anim>0;if(changed){
 pos.forEach((v,i)=>{const patch=d.patches[i],show=filter<0||filter===patch.center
 v.lerp(spaces[model][i],anim===1?1:.115);points.setMatrixAt(i,mat.makeScale(1,1,1).setPosition(show?v:new T.Vector3(1000,1000,1000)))
 points.setColorAt(i,new T.Color(by?['#fec47c','#b4c384','#faede0','#dc5374','#ad7c70'][patch.center]:patch.label?'#fa6f99':'#f6deb1'))})
 points.instanceMatrix.needsUpdate=true;points.instanceColor!.needsUpdate=true;points.boundingSphere=null;anim--}
 if(focus>=0){const v=pos[focus];controls.target.lerp(v,.09);cam.position.lerp(v.clone().add(new T.Vector3(0,0,2.8)),.09)}
 return controls.update()||anim>0||focus>=0||changed
 }}
 })
 },[data,d,reset])
 return <div className="universe" id="features"><h3>Feature space</h3><div className="choices">{names.map((n,i)=><button key={n} onClick={()=>choose(i)} aria-pressed={model===i}>{n}</button>)}
 <select aria-label="Filter centre" value={filter} onChange={e=>{const c=+e.target.value;set(c);pick(c<0?0:d.patches.findIndex(x=>x.center===c))}}><option value="-1">All centres</option>{samples.map((v,i)=><option value={i} key={v}>C{i}</option>)}</select>
 <button onClick={()=>colour(!by)}>Colour by {by?'class':'centre'}</button><button onClick={()=>home(reset+1)}>Reset</button></div>
 <div className="space cloud3" ref={ref}>{!projection&&'Waiting for matching projections…'}</div>
 {projection&&<><div className="reading"><img src={photo(patch.image_id)} alt="Selected patch"/>#{patch.image_id} · C{patch.center} · {patch.label?'Tumour':'No tumour'}<br/>LOCO linear probe · mean tumour probability {pct(projection.predictions[selected])}</div>
 <p>{by?'C0 gold · C1 olive · C2 ivory · C3 rose · C4 clay':'Rose indicates tumour. Ivory indicates no tumour.'} Drag to orbit, wheel to zoom, right-drag to pan and click to focus.</p>
 <small>Three PCA axes retain {pct(projection.variance.reduce((a,b)=>a+b))} of training variance. Projection discards detail. Apparent separation cannot establish accuracy. Models have independent axes. Motion connects matching patch IDs.</small></>}
 </div>
}
