import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {slide,reduced,texture} from './Stage'
import {Study,models,photo,samples} from '../lib/study'
export type Projection={ids:number[],points:number[][],predictions:number[],variance:number[]}
export function matches(s:Session,p:Study['patches'][number]){
 return (s.site<0||p.center===s.site)&&(s.truth<0||p.label===s.truth)&&String(p.image_id).includes(s.query)
}
export type Session={touch:boolean,site:number,truth:number,query:string,page:number,tone:number,free:boolean,other:number,budget:number,focus:number,errors:boolean,neighbours?:number[][][],c:number,model:number,index:number,by:boolean,zoom:boolean,reset:number,inspect:boolean,id:number,select:(i:number)=>void,centre:(n:number)=>void,projections?:Record<string,Projection>,study?:Study}
const smooth=T.MathUtils.smoothstep,lerp=T.MathUtils.lerp
export function traverse(scene:T.Scene,cam:T.PerspectiveCamera,canvas:HTMLCanvasElement,state:()=>Session){
 const world=new T.Group();scene.add(world)
 const deck=samples.map((id,i)=>slide(id,i));world.add(...deck)
 const tiles=new T.Group();world.add(tiles)
 for(let i=0;i<36;i++){
 const geo=new T.PlaneGeometry(.327,.327),uv=geo.attributes.uv
 for(let j=0;j<4;j++)uv.setXY(j,(i%6+uv.getX(j))/6,(Math.floor(i/6)+uv.getY(j))/6)
 tiles.add(new T.Mesh(geo,new T.MeshBasicMaterial({transparent:true})))}
 function wheel(e:WheelEvent){if(!e.ctrlKey&&!e.metaKey)e.stopImmediatePropagation()}
 canvas.addEventListener('wheel',wheel,true)
 const controls=new OrbitControls(cam,canvas);controls.enabled=false;controls.enableDamping=true
 controls.minDistance=1.2;controls.maxDistance=28
 const map=new T.TextureLoader().load('/study/tiles.webp')
 map.colorSpace=T.SRGBColorSpace;map.generateMipmaps=false;map.minFilter=T.LinearFilter
 const geometry=new T.PlaneGeometry(),offset=new Float32Array(1200*2)
 geometry.setAttribute('tile',new T.InstancedBufferAttribute(offset,2))
 const material=new T.ShaderMaterial({transparent:true,side:T.DoubleSide,uniforms:{atlas:{value:map},blend:{value:0},dim:{value:0}},
 vertexShader:`attribute vec2 tile; varying vec2 coord,local; varying vec3 tint;
 void main(){coord=tile+(uv*.975+.0125)/36.;local=uv;tint=instanceColor;
 vec4 p=modelViewMatrix*instanceMatrix*vec4(0.,0.,0.,1.);
 p.xy+=position.xy*instanceMatrix[0][0];gl_Position=projectionMatrix*p;}`,
 fragmentShader:`uniform sampler2D atlas;uniform float blend,dim;varying vec2 coord,local;varying vec3 tint;
 void main(){vec4 tex=texture2D(atlas,coord);float mask=1.-smoothstep(.44,.5,length(local-.5));
 gl_FragColor=mix(tex,vec4(tint,mask),blend);gl_FragColor.a*=1.-dim;
 if(gl_FragColor.a<.04)discard;
 #include <colorspace_fragment>
 }`})
 const cloud=new T.InstancedMesh(geometry,material,1200)
 cloud.frustumCulled=false;world.add(cloud)
 const axes=new T.PolarGridHelper(4,8,4,64,0xb37988,0x71394b)
 axes.position.y=-2.55;world.add(axes)
 const pointer=new T.Vector2(),ray=new T.Raycaster()
 let latest="",still=0,pos=2,phase=0,x=0,reset=0,orbit=false,loaded=false,dead=false,model=-1,fly=0,old=-1
 const spaces:T.Vector3[][]=[],matrix=new T.Matrix4(),coords:T.Vector3[]=[],textures=new Set<T.Texture>()
 let prior=0,pair=0,startY=0,lens=0,hover=-1,aim=-1,focus=-1
 const tip=document.createElement('img')
 tip.className='sampleTip';tip.alt='';canvas.parentElement!.append(tip)
 const probe=new T.Vector3(),saved=new T.Vector3(),orientation=new T.Quaternion(),target=new T.Vector3()
 const sizes=new Float32Array(1200)
 const tint=['#edac76','#b4c384','#faede0','#dc5374','#be8e84','#f27f9a','#f6deb1','#ffe49a','#843545'].map(c=>new T.Color(c))
 const lifts=deck.map(()=>0)
 function hit(e:PointerEvent){
 const b=canvas.getBoundingClientRect()
 pointer.set((e.clientX-b.left)/b.width*2-1,1-2*(e.clientY-b.top)/b.height)
 if(phase<3.2){
 ray.setFromCamera(pointer,cam)
 const obj=ray.intersectObjects(deck,true)[0]?.object.parent
 return deck.findIndex(g=>g===obj)}
 let best=Infinity,index=-1
 coords.forEach((v,i)=>{
 if(!sizes[i])return
 const p=probe.copy(v).project(cam),dist=Math.hypot((p.x-pointer.x)*cam.aspect,p.y-pointer.y)
 const radius=Math.max(.024,sizes[i]*1.65/cam.position.distanceTo(v))
 if(p.z<1&&dist<radius&&dist/radius<best){best=dist/radius;index=i}})
 return index}
 function over(e:PointerEvent){
 if(phase<2||phase>6.65||e.buttons)return
 const i=hit(e);hover=phase<3.2?i:-1
 const item=state().study?.patches[i]
 if(phase>5.84&&item){
 tip.src=photo(item.image_id);tip.style.left=Math.min(innerWidth-100,e.clientX+14)+'px';tip.style.top=Math.min(innerHeight-100,e.clientY+12)+'px';tip.style.opacity='1'
 }else tip.style.opacity='0'
 still=0}
 function leave(){hover=-1;pointer.set(0,0);tip.style.opacity='0'}
 canvas.addEventListener('pointermove',over);canvas.addEventListener('pointerleave',leave)
 controls.addEventListener('start',()=>aim=-1)
 function down(e:PointerEvent){x=e.clientX;startY=e.clientY}
 function up(e:PointerEvent){
 if(!e.isPrimary)return
 const s=state(),delta=x-e.clientX
 if(phase>1.95&&phase<3.18&&Math.abs(delta)>24){s.centre((s.c+Math.sign(delta)+5)%5);return}
 if(Math.hypot(delta,startY-e.clientY)>6||phase<2||phase>6.75)return
 const index=hit(e)
 if(index>=0){if(phase<3.2)s.centre(index);else if(phase>4.1)s.select(index)}
 }
 canvas.addEventListener('pointerdown',down);canvas.addEventListener('pointerup',up)
 function preload(d:Study,projections:Record<string,Projection>){
 loaded=true;cloud.count=d.patches.length
 for(const m of models){
 const data=projections[m],vs=data.points.map(p=>new T.Vector3().fromArray(p)),scale=3.6/Math.max(...vs.map(v=>v.length()))
 spaces.push(vs.map(v=>v.multiplyScalar(scale)))}
 d.patches.forEach((_,i)=>{offset[i*2]=(i%36)/36;offset[i*2+1]=1-(Math.floor(i/36)+1)/36})
 geometry.attributes.tile.needsUpdate=true
 }
 return {stop(){tip.remove();canvas.removeEventListener('pointermove',over);canvas.removeEventListener('pointerleave',leave);dead=true;canvas.removeEventListener("wheel",wheel,true);controls.dispose();map.dispose();textures.forEach(t=>t.dispose());canvas.removeEventListener('pointerdown',down);canvas.removeEventListener('pointerup',up)},
 draw(p:number,t:number){
 const dt=prior&&t?Math.min(.08,t-prior):1/30
 prior=t
 const damp=(rate:number)=>reduced?1:1-Math.exp(-rate*dt)
 phase=p;const s=state(),d=s.study,a=cam.aspect,mobile=a<1
 if(phase<5.84||phase>6.65)tip.style.opacity='0'
 world.visible=p>1.37
 if(!loaded&&p>.1&&s.projections&&d)preload(d,s.projections)
 if(!world.visible){saved.setScalar(0);still=0;controls.enabled=false;orbit=false;return}
 const f=smooth(p,1.80,2.38)*(1-smooth(p,2.95,3.73)),breakup=smooth(p,3.67,4.56),embed=smooth(p,4.95,5.98),learn=smooth(p,6.58,7.65)
 pos+=(s.c-pos-5*Math.round((s.c-pos)/5))*damp(4.5);lens+=(Number(s.zoom)-lens)*.12
 const registered=.073+1.96/(.6498394*Math.max(1,a))
 const z=lerp(registered,Math.max(13,9/a),f*(1-.48*lens))
 const resting=new T.Vector3(pointer.x*f*.09,pointer.y*f*.06,lerp(z,Math.max(10,8/a),smooth(p,3.7,4.55))+embed*1.5+smooth(p,8,9.25)*2)
 if(mobile)resting.y-=embed*(1-learn)*1.55
 const grid=p>=4.55&&p<=4.95,active=s.free&&(grid||p>=5.97&&p<=6.58)
 controls.touches.ONE=grid?T.TOUCH.PAN:T.TOUCH.ROTATE
 controls.mouseButtons.LEFT=grid?T.MOUSE.PAN:T.MOUSE.ROTATE
 if(!active){
 const retain=!s.free?0:p<5.46?smooth(p,4.25,4.55)*(1-smooth(p,4.95,5.45)):smooth(p,5.48,5.97)*(1-smooth(p,6.58,7.22))
 cam.position.copy(resting);cam.quaternion.identity()
 if(saved.lengthSq()){cam.position.lerp(saved,retain);cam.quaternion.slerp(orientation,retain)}
 if(!retain){saved.setScalar(0);controls.target.setScalar(0);aim=-1;focus=s.focus}
 }else{
 if(!orbit&&!saved.lengthSq()||reset!==s.reset){cam.position.copy(resting);controls.target.set(0,resting.y,0);aim=-1;reset=s.reset}
 if(focus!==s.focus){aim=s.index;focus=s.focus}
 if(!grid&&aim>=0&&coords[aim]){
 controls.target.lerp(coords[aim],damp(3.8))
 cam.position.lerp(target.copy(coords[aim]).addScaledVector(probe.copy(cam.position).sub(controls.target).normalize(),4),damp(3.6))}
 }
 const moving=active&&controls.update()
 if(active){saved.copy(cam.position);orientation.copy(cam.quaternion)}
 const key=[s.touch,s.query,s.site,s.truth,s.tone,s.free,s.page,!!s.neighbours,p,s.index,s.by,s.model,s.reset,s.inspect,s.errors,s.focus,s.budget,a,loaded,map.version].join('/')
 if(key!==latest||moving){latest=key;still=0}
 if(p>4.55&&++still>(fly||aim>=0?60:30))return false
 controls.enabled=active;orbit=active;canvas.style.touchAction=active&&s.touch?"none":"pan-y"
 pair+=(Number(s.other>=0&&s.other!==s.c)-pair)*damp(4.5)
 deck.forEach((g,i)=>{
 const angle=(i-pos)*Math.PI*.4,spread=Math.sin(angle)*Math.min(6.4,a*3.1)
 const mesh=g.children[4] as T.Mesh<T.PlaneGeometry,T.MeshBasicMaterial>
 lifts[i]+=((hover===i?1:0)-lifts[i])*.14
 const lift=lifts[i]*f
 const glass=g.children[0] as T.Mesh<T.BufferGeometry,T.ShaderMaterial>
 if(!glass.material.uniforms.coating){
 glass.material.uniforms.coating={value:0}
 glass.material.fragmentShader='uniform float coating;\n'+glass.material.fragmentShader.replace('dust*.035);','dust*.035);gl_FragColor.a*=coating;')
 glass.material.needsUpdate=true}
 glass.material.uniforms.coating.value=smooth(p,1.79,2.14)*(1-smooth(p,3.23,3.63))
 g.visible=p<3.88&&(i===s.c||f>.001)
 g.position.set(lerp(-.66,spread*(hover>=0?1.035:1),f),f*(mobile?.4:.15)+.06*Math.sin(i+t)*f,(Math.cos(angle)-1)*(5+9*(1-f))+lift*.68)
 g.rotation.set((-.24+pointer.y*.1)*f+lift*.14,(Math.sin(angle)*.62+pointer.x*.09)*f,1.23*f+.055*f*Math.sin(t+i))
 const mix=pair*f,side=i===s.c?-1:i===s.other?1:0
 if(mix>0){
 g.position.lerp(target.set(side*(mobile?1.65:2.48),mobile?.9:.25,side?1:-12),mix)
 g.rotation.y*=1-mix;g.rotation.z=lerp(g.rotation.z,1.57,mix)}
 g.scale.setScalar(i===s.c?1:Math.max(.001,f))
 if(i===s.c)tiles.children.forEach(o=>{const m=(o as T.Mesh<T.PlaneGeometry,T.MeshBasicMaterial>).material;m.map=mesh.material.map;m.opacity=smooth(p,3.48,3.7)*(1-smooth(p,4.04,4.53))})
 })
 
 tiles.visible=p>3.45&&p<4.54
 tiles.children.forEach((o,i)=>{const row=Math.floor(i/6),col=i%6
 const delay=Math.hypot(row-2.5,col-2.5)*.055
 const j=smooth(p,3.7+delay,4.33+delay)
 o.position.set((col-2.5)*(.327+j*.41),(row-2.5)*(.327+j*.35),.083+j*(.35-delay*4))
 o.rotation.y=j*(col-2.5)*.055})
 cloud.visible=loaded&&p>3.85;axes.visible=embed>.94&&learn<.15
 if(!cloud.visible||!d)return
 if(model!==s.model){model=s.model;fly=1}
 fly=reduced?0:Math.max(0,fly-dt*.95)
 if(old!==s.index){old=s.index}
 const support=d.few.find(r=>r.k===s.budget&&r.seed===42&&r.model===models[s.model])?.support||[]
 const mat=material.uniforms;mat.blend.value=embed*(1-learn);mat.dim.value=.12*learn
 const v=new T.Vector3(),upAxis=new T.Vector3(0,1,0)
 const cols=Math.min(8,s.budget),rows=Math.ceil(s.budget/cols)
 const spacing=Math.min(1.14,(mobile?4.45:5.4)/cols,3.15/(rows*2))*(1-.16*smooth(p,8,8.56))
 const neighbours=s.neighbours?.[s.index]
 const ranks=new Map(support.map((id,i)=>[id,i]))
 let rank=0
 const filtering=smooth(p,4.16,4.55)*(1-smooth(p,6.58,6.82)),colour=new T.Color()
 const prediction=s.projections![models[s.model]].predictions
 d.patches.forEach((sample,i)=>{
 const h=ranks.get(sample.image_id)??-1,selected=i===s.index
 const chosen=selected&&s.inspect
 const match=matches(s,sample),n=match?(rank++-45*s.page+d.patches.length)%d.patches.length:i
 const group=n%45,col=group%9-4,row=Math.floor(group/9)-2,layer=Math.floor(n/45)
 const depth=layer*.95
 const drift=1+depth*.065
 v.set((col*.79+pointer.x*.08+Math.sin(layer*.8)*.23)*drift,(row*.74+pointer.y*.08-.24)*drift,-depth-.05*col*col)
 if(!selected&&group===22)v.z-=3
 if(layer===0&&!selected&&s.inspect){v.x*=1.18;v.y*=1.18;v.z-=.7}
 if(selected)v.set(0,-.18,chosen?3:1)
 const arrive=smooth(p,selected?5.39:4.95+layer*.009,5.98)
 v.lerp(spaces[s.model][i],arrive)
 const gather=smooth(p,6.82,7.65)
 if(h>=0){
 const line=Math.floor(h/cols)
 const side=smooth(p,7.99,8.6)
 v.lerp(target.set(((h%cols)-(cols-1)/2)*spacing-side*(mobile?0:2.9),((rows*2-1)/2-line)*spacing+side*(mobile?2.15:0),1),gather)}
 else v.applyAxisAngle(upAxis,learn*.44)
 const dest=coords[i]??=v.clone()
 dest.lerp(v,(fly||p>=4.55&&p<4.96||p>=7.65&&p<=8)&&!reduced?damp(5.5):1)
 const isNear=neighbours?.some(([j])=>j===i)
 const wrong=Number(prediction[i]>=.5)!==sample.label
 const bright=selected||s.tone===3&&wrong||isNear
 const marker=(bright?.158:.09)*(1+Number(h>=0)*1.25*smooth(p,6.58,6.91))
 const appear=smooth(p,4.11+Math.min(.32,layer*.04),4.47+Math.min(.32,layer*.035))
 let size=lerp(chosen?1.56:selected?.88:group===22?0:layer===0?.55:0,marker,arrive)*appear
 if(h<0)size*=1-smooth(p,6.72,7.33)
 else size=lerp(size,.91*spacing,gather)
 if(!match)size*=1-filtering
 sizes[i]=size
 cloud.setMatrixAt(i,matrix.makeScale(size,size,size).setPosition(dest))
 const label=s.tone===2?Number(prediction[i]>=.5):sample.label
 colour.copy(tint[h>=0&&learn>.05||selected?7:s.tone===3?wrong?7:8:s.tone===1?sample.center:label?5:6])
 if(s.tone===4&&!selected&&learn===0)colour.copy(tint[8]).lerp(tint[6],Math.abs(prediction[i]-.5)*2)
 cloud.setColorAt(i,colour)
 })
 cloud.instanceMatrix.needsUpdate=true;cloud.instanceColor!.needsUpdate=true
 }}
}
