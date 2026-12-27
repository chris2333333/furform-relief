const $=id=>document.getElementById(id)
const stage=$('stage'), picture=$('picture'), action=$('action'), statusLine=$('status')
let worker,photo,name,urls={},busy=false,view='original',generation=0
const mode=()=>document.querySelector('[name=mode]:checked').value
const setStatus=s=>statusLine.textContent=s
function clearUrls(){
 for(const url of Object.values(urls)) URL.revokeObjectURL(url)
 urls={}
}
function setBusy(b){
 busy=b
 $('loading').hidden=!b
 $('replace').hidden=b||!photo
 action.disabled=b||!photo
 action.textContent=b?'正在转换…':urls.portrait?'下载 PNG':'开始转换'
}
async function select(file){
 if(!file||busy)return
 if(!['image/png','image/jpeg','image/webp'].includes(file.type)||file.size>20*1024**2){
  setStatus('请选择 20 MB 以内的 JPG、PNG 或 WebP 照片。');return
 }
 const token=++generation
 try{
  const img=await createImageBitmap(file,{imageOrientation:'from-image'})
  if(token!==generation){img.close();return}
  const s=Math.min(1,1536/Math.max(img.width,img.height))
  if(Math.min(img.width,img.height)*s<128){img.close();throw Error('照片过小或过窄，请选用短边至少 128 像素的照片。')}
  const can=document.createElement('canvas')
  can.width=Math.round(img.width*s);can.height=Math.round(img.height*s)
  const ctx=can.getContext('2d')
  ctx.fillStyle='white';ctx.fillRect(0,0,can.width,can.height)
  ctx.drawImage(img,0,0,can.width,can.height);img.close()
  const blob=await new Promise(resolve=>can.toBlob(resolve,'image/png'))
  if(!blob||token!==generation)return
  clearUrls()
  photo=blob;name=file.name.replace(/\.[^.]+$/,'')
  urls.original=URL.createObjectURL(blob)
  $('empty').hidden=true;picture.hidden=false;stage.classList.add('active');$('views').hidden=true
  setBusy(false);show('original')
  setStatus(can.width+' × '+can.height+' px · 首次转换约需几分钟')
 }catch(err){setStatus(err.name==='InvalidStateError'?'无法读取这张照片，请换一张。':err.message)}
}
function choose(){if(!busy)$('file').click()}
$('choose').onclick=$('replace').onclick=choose
$('file').onchange=e=>{select(e.target.files[0]);e.target.value=''}
$('help').onclick=()=>document.querySelector('dialog').showModal()
for(const evt of ['dragover','drop'])document.addEventListener(evt,e=>e.preventDefault())
stage.ondragover=()=>{if(!busy)stage.classList.add('drag')}
stage.ondragleave=()=>stage.classList.remove('drag')
stage.ondrop=e=>{stage.classList.remove('drag');select(e.dataTransfer.files[0])}
function stop(msg){
 worker?.terminate();worker=null
 setBusy(false);setStatus(msg)
}
$('cancel').onclick=()=>stop('已取消，仍可重新转换。')
function progress(value){
 $('loading').querySelector('progress').value=value
 $('step').textContent=value<11?'正在加载图像处理工具':value<38?'正在定位双眼和鼻尖':value<62?'正在计算浮雕高度':value<83?'正在精修面部':'正在增强毛发纹理'
}
function fail(reason){
 console.error(reason);stop('转换未完成，请检查网络并用桌面 Chrome 或 Edge 重试。')
}
action.onclick=async()=>{
 if(!photo||busy)return
 if(urls.portrait){
  const a=document.createElement('a');a.href=urls[mode()];a.download=name+'-'+mode()+'.png';a.click();return
 }
 setBusy(true);progress(1);setStatus('请保持此页面打开。')
 try{
  worker??=new Worker('worker.js')
  worker.onerror=e=>fail(e.message)
  worker.onmessage=({data})=>{
   if(data.error)return fail(data.error)
   if(data.value)return progress(data.value)
   for(const [k,f] of Object.entries(data.files))urls[k]=URL.createObjectURL(f)
   setBusy(false);$('views').hidden=false;show('map')
   setStatus(data.refined?'已定位双眼和鼻尖。可切换预览，下载所选灰度图。':'五官定位不稳定，已跳过精修，仅增强毛发。')
  }
  const w=worker,bytes=await photo.arrayBuffer()
  if(worker===w)w.postMessage(bytes,[bytes])
 }catch(e){fail(e)}
}
async function show(v){
 view=v
 document.querySelectorAll('[data-view]').forEach(b=>{
  b.classList.toggle('active',b.dataset.view===v);b.setAttribute('aria-pressed',b.dataset.view===v)
 })
 if(v!=='light'){picture.src=urls[v==='map'?mode():v];return}
 const key='light'+mode(),src=urls[mode()]
 if(!urls[key]){
  const img=new Image();img.src=src;await img.decode()
  const c=document.createElement('canvas');c.width=img.width;c.height=img.height
  const ctx=c.getContext('2d');ctx.filter='blur(1.4px)';ctx.drawImage(img,0,0)
  const px=ctx.getImageData(0,0,c.width,c.height),d=px.data,copy=d.slice(),s=c.width*4
  for(let i=s+4;i<d.length-s-4;i+=4){
   const x=(copy[i+4]-copy[i-4])*.045,y=(copy[i+s]-copy[i-s])*.045
   d[i]=d[i+1]=d[i+2]=255*(.16+.82*(.76*x+.46*y+.46)/Math.hypot(1,x,y))
  }
  ctx.putImageData(px,0,0)
  const blob=await new Promise(r=>c.toBlob(r))
  if(urls[mode()]!==src)return
  urls[key]=URL.createObjectURL(blob)
 }
 if(view==='light')picture.src=urls[key]
}
$('modes').onchange=()=>{if(urls.portrait)show(view==='light'?view:'map')}
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>show(b.dataset.view))
