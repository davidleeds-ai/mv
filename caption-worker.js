let transcriber;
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
    const options={task:'transcribe',return_timestamps:'word',chunk_length_s:30,stride_length_s:5};
    if(data.language)options.language=data.language;
    const result=await transcriber(data.audio,options);
    self.postMessage({type:'result',chunks:result.chunks??[]});
  }catch(error){
    self.postMessage({type:'error',message:error.message||String(error)});
  }
};
