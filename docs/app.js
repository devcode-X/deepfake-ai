const $=id=>document.getElementById(id)
const view=$('view'),ctx=view.getContext('2d',{willReadFrequently:true}),out=$('out'),label=$('label')
let session, pending, version=0
async function infer(data){
 const size=224*224,input=new Float32Array(size*3)
 if(data)for(let i=0;i<size;i++)for(let c=0;c<3;c++)input[c*size+i]=data[4*i+c]/127.5-1
 const result=await session.run({[session.inputNames[0]]:new ort.Tensor('float32',input,[1,3,224,224])})
 const logits=result[session.outputNames[0]].data
 if(logits.length!==2||!logits.every(Number.isFinite))throw Error('Invalid output')
 return 1/(1+Math.exp(logits[0]-logits[1]))
}
async function prepare(){
 if(!pending)pending=(async()=>{
  $('load').disabled=true
  out.textContent='Loading model and checking two output classes…'
  ort.env.wasm.numThreads=1
  ort.env.wasm.wasmPaths=new URL('./',location.href).href
  session=await ort.InferenceSession.create('./model.onnx',{executionProviders:['wasm']})
  await infer(null)
  $('load').textContent='Model ready'
 })().catch(e=>{pending=null;$('load').disabled=false;throw e})
 return pending
}
async function request(path, options) {
 const url='https://devcodex-ai.onrender.com'+path
 const res=await fetch(url,{...options,method:'POST',credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(150000)})
 const body=await res.json().catch(()=>null)
 if(!res.ok || !body)throw Error(body?.detail || 'Server is starting or unavailable. Try again in a minute.')
 return body
}
let objectURL, busy=false, ready=false
const server=()=>$('mode').value==='server'
function update(){
 const remote=server()
 $('engine').textContent=remote?'Render CPU':'Browser WASM'
 $('agree').hidden=!remote
 $('load').hidden=remote
 $('privacy').textContent=remote?'5 MiB · 4 MP. Sends the original file to Render only when you analyze.':'10 MiB · 16 MP. Your photo stays here. The first analysis downloads about 99 MB.'
 $('run').textContent=remote?'Send & analyze →':'Analyze crop →'
 $('run').disabled=busy||!ready||(remote&&!$('consent').checked)
 $('mode').disabled=$('file').disabled=$('clear').disabled=$('consent').disabled=busy
 $('load').disabled=busy||!!pending
}
function clear(){
 version++;ready=false
 if(objectURL)URL.revokeObjectURL(objectURL)
 $('full').removeAttribute('src')
 ctx.clearRect(0,0,224,224)
 $('full').hidden=view.hidden=$('chart').hidden=true
 $('scan').hidden=false
 $('scan').removeAttribute('hidden')
 $('consent').checked=false
 label.textContent='Waiting for an image'
 out.textContent='Choose a portrait to begin.'
 update()
}
$('clear').onclick=()=>{$('file').value='';clear()}
$('consent').onchange=update
$('mode').onchange=$('file').onchange=async()=>{
 clear()
 const f=$('file').files[0],v=version,remote=server()
 if(!f)return
 try{
  if(!['image/jpeg','image/png','image/webp'].includes(f.type))throw Error('Choose a JPEG, PNG or WebP.')
  if(f.size>(remote?5:10)*1048576)throw Error('Image exceeds the selected size limit.')
  const img=await createImageBitmap(f)
  try{
   if(version!==v)return
   if(img.width*img.height>(remote?4:16)*1e6)throw Error('Too many pixels for this mode. Resize the image first.')
   if(remote){
    objectURL=URL.createObjectURL(f)
    $('full').src=objectURL;$('full').hidden=false
   }else{
    const n=Math.min(img.width,img.height)
    ctx.drawImage(img,(img.width-n)/2,(img.height-n)/2,n,n,0,0,224,224)
    view.hidden=false
   }
   $('scan').setAttribute('hidden','')
   label.textContent=remote?'Portrait ready':'Check the crop'
   out.textContent=remote?'Review the permission box, then send for face detection.':'Make sure one face fills the square.'
   ready=true;update()
  }finally{img.close()}
 }catch(e){if(version===v){label.textContent='Check the image';out.textContent=e.message}}
}
$('load').onclick=async()=>{
 busy=true;update()
 try{await prepare();out.textContent='Model self-test passed.'}
 catch(e){out.textContent='Local model unavailable. '+e.message.slice(0,140)}
 finally{busy=false;update()}
}
$('run').onclick=async()=>{
 if($('run').disabled)return
 busy=true;update();$('chart').hidden=true
 label.textContent='Analyzing…'
 if(matchMedia('(max-width:760px)').matches)$('results').focus()
 try{
  let score
  if(server()){
   out.textContent='Looking for the largest face. The free server may take a minute to wake up.'
   const body=new FormData()
   body.append('file',$('file').files[0],'portrait')
   score=(await request('/predict',{body})).fake_score
  }else{
   await prepare()
   score=await infer(ctx.getImageData(0,0,224,224).data)
  }
  if(!Number.isFinite(score)||score<0||score>1)throw Error('Unexpected model score.')
  label.textContent=score>.8?'Leans synthetic':score<.2?'Leans real':'Inconclusive'
  out.textContent='Real '+((1-score)*100).toFixed(1)+'% · Synthetic '+(score*100).toFixed(1)+'%'
  $('meter').value=score;$('chart').hidden=false
 }catch(e){label.textContent='Analysis unavailable';out.textContent=e.message.slice(0,150)}
 finally{busy=false;update()}
}
clear()
