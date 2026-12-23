let transcriber;
const sampleRate=16000;

function coveredGaps(chunks,duration){
  const gaps=[];
  let end=0;
  for(const chunk of chunks){
    const [start,finish]=chunk.timestamp??[];
    if(!Number.isFinite(start))continue;
    if(start-end>=5&&start-end<=20)gaps.push([end,start]);
    end=Math.max(end,Number.isFinite(finish)?finish:start+.3);
  }
  if(duration-end>=5&&duration-end<=20)gaps.push([end,duration]);
  return gaps.slice(0,6);
}

function audible(samples){
  let energy=0;
  for(let i=0;i<samples.length;i+=8)energy+=samples[i]**2;
  return Math.sqrt(energy/Math.ceil(samples.length/8))>.007;
}

function enoughText(chunks){
  const words=chunks.flatMap(c=>c.text.normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]);
  if(words.join('').length<5)return false;
  for(let size=1;size<=6&&size*3<=words.length;size++){
    for(let i=0;i+size*3<=words.length;i++){
      if(words.slice(i,i+size).every((word,j)=>word===words[i+size+j]&&word===words[i+2*size+j]))return false;
    }
  }
  return true;
}

async function recoverGaps(audio,chunks,options){
  if(!chunks.length)return chunks;
  const recovered=[];
  for(const [left,right] of coveredGaps(chunks,audio.length/sampleRate)){
    const offset=Math.max(0,left-.35);
    const segment=audio.subarray(Math.round(offset*sampleRate),Math.round((right+.35)*sampleRate));
    if(!audible(segment))continue;
    self.postMessage({type:'rechecking'});
    const attempt=await transcriber(segment,options);
    const words=(attempt.chunks??[]).flatMap(word=>{
      const [start,end]=word.timestamp??[];
      if(!Number.isFinite(start)||!Number.isFinite(end))return [];
      if(offset+start<left||offset+end>right)return [];
      return [{...word,timestamp:[offset+start,offset+end]}];
    });
    if(enoughText(words))recovered.push(...words);
  }
  return [...chunks,...recovered].sort((a,b)=>(a.timestamp?.[0]??0)-(b.timestamp?.[0]??0));
}

self.onmessage=async({data})=>{
  try{
    if(!transcriber){
      const {pipeline,env}=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1');
      env.allowLocalModels=false;
      env.backends.onnx.wasm.numThreads=1;
      transcriber=await pipeline('automatic-speech-recognition','Xenova/whisper-small',{
        device:'wasm',dtype:'q8',
        progress_callback:event=>{
          if(event.status==='progress')self.postMessage({type:'download',file:event.file,progress:event.progress});
        }
      });
    }
    self.postMessage({type:'recognizing'});
    const options={task:'transcribe',return_timestamps:'word',chunk_length_s:24,stride_length_s:4,no_repeat_ngram_size:6};
    if(data.language)options.language=data.language;
    const result=await transcriber(data.audio,options);
    const original=result.chunks??[];
    let chunks=original;
    try{chunks=await recoverGaps(data.audio,original,options);}catch(error){console.warn('Gap recovery unavailable',error);}
    self.postMessage({type:'result',chunks});
  }catch(error){
    self.postMessage({type:'error',message:error.message||String(error)});
  }
};
