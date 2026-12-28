// Viewport lengths → shared scene coordinates. Keep the first four lengths unmodified.
export const cues=[[0,0],[4,0],[5.65,.94],[6.65,1.36],[7.35,1.8],[8.5,2.38],[9.5,2.95],[10.6,3.72],[11.8,4.55],[12.8,4.95],[14,5.98],[15.2,6.58],[16.55,7.65],[17.85,8],[19.5,9.25]]
export const span=19.5
export const stops=[0,1.12,3.4,6.1,9,12.2,14.58,17.2]
export function sceneAt(y:number){
 const i=cues.findIndex(([end])=>end>=y)
 if(i<=0)return i===0?0:9.25
 const [x,p]=cues[i-1],[end,q]=cues[i]
 return p+(q-p)*(y-x)/(end-x)
}
