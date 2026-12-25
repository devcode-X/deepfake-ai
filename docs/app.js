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
function error(e){out.textContent='Could not complete analysis. Try a current desktop browser with enough memory. '+e.message.slice(0,140)}
$('load').onclick=async()=>{try{await prepare();out.textContent='Self-test passed. Choose a portrait, then analyze the crop.'}catch(e){error(e)}}
function clear(){
 version++;ctx.clearRect(0,0,224,224);view.hidden=true;$('meter').hidden=true;$('run').disabled=true
 label.textContent='Waiting for an image';out.textContent='Choose a portrait to begin.'
}
$('clear').onclick=()=>{clear();$('file').value=''}
$('file').onchange=async()=>{
 clear();const file=$('file').files[0],v=version
 if(!file)return
 if(file.size>10485760||!['image/jpeg','image/png','image/webp'].includes(file.type)){out.textContent='Choose a supported image under 10 MiB.';return}
 try{
  const img=await createImageBitmap(file)
  try{
   if(version!==v)return
   if(img.width*img.height>16e6)throw Error('Use an image under 16 megapixels.')
   const n=Math.min(img.width,img.height)
   ctx.drawImage(img,(img.width-n)/2,(img.height-n)/2,n,n,0,0,224,224)
   view.hidden=false;$('run').disabled=false;label.textContent='Check the crop'
   out.textContent='Make sure one face fills the square. Analysis downloads the model if needed.'
  }finally{img.close()}
 }catch(e){error(e)}
}
$('run').onclick=async()=>{
 const v=version;$('run').disabled=true;$('meter').hidden=true
 try{
  await prepare();if(v!==version)return
  label.textContent='Analyzing…'
  const score=await infer(ctx.getImageData(0,0,224,224).data)
  if(v!==version)return
  label.textContent=score>.8?'Leans synthetic':score<.2?'Leans real':'Inconclusive'
  out.textContent='Fake class '+(score*100).toFixed(1)+'% · Real class '+((1-score)*100).toFixed(1)+'%'
  $('meter').value=score;$('meter').hidden=false
 }catch(e){if(v===version){label.textContent='Unavailable';error(e)}}finally{if(v===version)$('run').disabled=false}
}
