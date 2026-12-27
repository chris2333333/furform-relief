importScripts('pyodide.js','ort.wasm.min.js')
ort.env.wasm.numThreads=1
ort.env.wasm.wasmPaths=new URL('./',location.href).href
const sessions={}
let py,ready
self.progress=value=>postMessage({value})
async function fetchFile(name){
 const res=await fetch(name)
 if(!res.ok) throw Error('无法加载 '+name)
 return res
}
async function init(){
 progress(2)
 py=await loadPyodide({indexURL:new URL('./',location.href).href})
 await py.loadPackage(['numpy','opencv-python'])
 await py.runPythonAsync(await (await fetchFile('engine.py')).text())
 progress(10)
}
self.inferWeb=async (key,data,h,w)=>{
 if(!sessions[key]){
   const n=key==='animal'?3:5
   const buf=new Uint8Array(key==='animal'?54478120:99060839)
   for(let i=0;i<n;i++){
     const chunk=new Uint8Array(await (await fetchFile(key+'.onnx.'+i)).arrayBuffer())
     buf.set(chunk,i*20000000)
     progress((n===3?12:39)+i*4)
   }
   sessions[key]=await ort.InferenceSession.create(buf,{executionProviders:['wasm'],enableCpuMemArena:false})
 }
 const m=sessions[key], v=data.getBuffer('f32')
 try{
   const input=new ort.Tensor('float32',v.data.slice(),[1,3,h,w])
   const r=await m.run({[m.inputNames[0]]:input})
   const out=m.outputNames.map(k=>r[k].data)
   if(out.length===1)return out[0]
   const result=new Float32Array(out[0].length+out[1].length)
   result.set(out[0]);result.set(out[1],out[0].length);return result
 }finally{v.release()}
}
self.onmessage=async({data})=>{
 try{
  await (ready??=init())
  py.FS.writeFile('/photo.png',new Uint8Array(data))
  progress(11)
  const refined=await py.runPythonAsync('await process()')
  const files={}
  for(const name of ['portrait','compact','base','check']){
   const path='/'+name+'.png'
   files[name]=new Blob([py.FS.readFile(path)],{type:'image/png'})
   py.FS.unlink(path)
  }
  py.FS.unlink('/photo.png')
  postMessage({files,refined})
 }catch(e){postMessage({error:String(e)})}
}
