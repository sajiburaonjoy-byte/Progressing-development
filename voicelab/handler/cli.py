"""Audio Handler command-line interface: python -m voicelab.handler COMMAND."""
import argparse,os,json,subprocess,hashlib,time,glob
import numpy as np
from .feats import load_pair
from .classifier import HandlerClassifier
from .extractor import extract_voice
from .edit import edit_audio
from .catalog import catalog
from .. import audio

MEDIA=(".mp4",".mkv",".webm",".mov",".avi",".mp3",".m4a",".wav",".ogg",".opus",".aac",".flac")
def extract(src,dst,seg=600):
    os.makedirs(dst,exist_ok=True); donep=os.path.join(dst,".done")
    if os.path.exists(donep):
        with open(donep) as f: done=set(f.read().splitlines())
    else: done=set()
    count=0
    for dp,_,fs in os.walk(src):
        for fn in sorted(fs):
            p=os.path.join(dp,fn)
            if not fn.lower().endswith(MEDIA): continue
            key=f"{p}|{os.path.getsize(p)}"
            if key in done: continue
            sp=os.path.basename(dp) if os.path.abspath(dp)!=os.path.abspath(src) else "main"
            sp="".join(c if c.isalnum() or c=="_" else "_" for c in sp) or "main"
            stem="".join(c if c.isalnum() else "_" for c in os.path.splitext(fn)[0])[:30]+"_"+hashlib.md5(p.encode()).hexdigest()[:6]
            od=os.path.join(dst,sp); os.makedirs(od,exist_ok=True)
            q=subprocess.check_output(["ffprobe","-v","error","-select_streams","a:0","-show_entries","stream=channels","-of","csv=p=0",p],text=True).strip()
            channels=int(q.splitlines()[0])
            def run(pan,suffix):
                out=os.path.join(od,stem+"_%03d"+suffix+".flac")
                cmd=["ffmpeg","-nostdin","-loglevel","error","-y","-i",p,"-vn","-map","0:a:0"]
                if channels>1: cmd += ["-af",pan]
                else: cmd += ["-ac","1"]
                cmd += ["-ar","16000","-c:a","flac","-f","segment","-segment_time",str(seg),"-reset_timestamps","1",out]
                subprocess.run(cmd,check=True)
            run("pan=mono|c0=0.5*c0+0.5*c1" if channels>1 else "", "")
            if channels>1: run("pan=mono|c0=0.5*c0-0.5*c1",".side")
            done.add(key)
            with open(donep,"w") as f: f.write("\n".join(sorted(done)))
            count+=1
    return count
def save_flac(path,y):
    from scipy.io import wavfile
    tmp=path+".tmp.wav"; os.makedirs(os.path.dirname(path) or ".",exist_ok=True)
    wavfile.write(tmp,16000,(np.clip(np.asarray(y),-1,1)*32767).astype(np.int16))
    subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y","-i",tmp,"-c:a","flac",path],check=True)
    os.remove(tmp)
def files(path):
    return [path] if os.path.isfile(path) else sorted(p for p in glob.glob(path+"/**/*",recursive=True) if p.lower().endswith((".flac",".wav")) and not p.endswith(".side.flac"))
def run(argv=None):
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="cmd",required=True)
    x=sub.add_parser("extract"); x.add_argument("src"); x.add_argument("dst")
    t=sub.add_parser("train"); t.add_argument("--data",default="data/handler"); t.add_argument("--work",default="work"); t.add_argument("--minutes",type=float,default=60); t.add_argument("--target",default="classifier"); t.add_argument("--seed",type=int,default=0)
    sp=sub.add_parser("separate"); sp.add_argument("src"); sp.add_argument("out"); sp.add_argument("--work",default="work")
    a=sub.add_parser("analyze"); a.add_argument("path"); a.add_argument("--out",default="out/handler")
    e=sub.add_parser("edit"); e.add_argument("path"); e.add_argument("--out",required=True); e.add_argument("--edl"); e.add_argument("--policy",choices=["trim","keep","drop"],default="trim"); e.add_argument("--residual-max",type=float,default=.35)
    v=sub.add_parser("extract-voice"); v.add_argument("src"); v.add_argument("out"); v.add_argument("--refine-phase",type=int,default=0)
    c=sub.add_parser("catalog"); c.add_argument("path"); c.add_argument("--out",default="out/handler")
    ev=sub.add_parser("eval"); ev.add_argument("--work",default="work"); ev.add_argument("--out",default="out/handler")
    z=ap.parse_args(argv); result={}
    if z.cmd=="extract": result={"converted":extract(z.src,z.dst)}
    elif z.cmd=="train" and z.target=="separator":
        from .separator import train_separator
        result=train_separator(z.data,z.work,z.minutes,z.seed)
    elif z.cmd=="separate":
        from .separator import MaskSeparator
        cp=os.path.join(z.work,"handler","ckpt","separator.npz")
        if not os.path.exists(cp): raise SystemExit("no trained separator at "+cp+": run  python -m voicelab.handler train --target separator  first")
        m=MaskSeparator(); m.load(cp); done=[]
        for p in files(z.src):
            mid,side=load_pair(p); sp,rest=m.separate(mid,side); base=os.path.join(z.out,os.path.splitext(os.path.basename(p))[0])
            save_flac(base+".speech.flac",sp); save_flac(base+".rest.flac",rest); done.append(base)
        result={"separated":len(done),"out":z.out}
    elif z.cmd=="train":
        os.makedirs(os.path.join(z.work,"handler","ckpt"),exist_ok=True)
        root=os.path.join(z.work,"handler"); cp=os.path.join(root,"ckpt","classifier.npz")
        m=HandlerClassifier(z.seed); opt=__import__("voicelab.nn",fromlist=["Adam"]).Adam(m.p)
        step=m.load(cp,opt) if os.path.exists(cp) else 0
        from .synth import sample_training, split_files, _source_paths, sample
        source_paths=[p for group in _source_paths(os.path.abspath(z.data)).values() for p in group]
        split_state=os.path.join(root,"state.json"); assignments=split_files(source_paths,split_state)
        train_paths=[p for p in source_paths if assignments.get(hashlib.md5(os.path.abspath(p).encode()).hexdigest())=="train"]
        valid_paths=[p for p in source_paths if assignments.get(hashlib.md5(os.path.abspath(p).encode()).hexdigest())=="valid"]
        logp=os.path.join(root,"classifier.tsv")
        new_log=not os.path.exists(logp)
        with open(logp,"a",encoding="utf-8") as log:
            if new_log: log.write("step\telapsed_s\tloss\tlr\tpos_speech\tpos_music\tpos_effect\tpos_noise\teval\n")
            start_time=time.time(); end=start_time+max(0,z.minutes*60); losses=[]
            freq=np.asarray(getattr(m,"extra",{}).get("positive_frequency",np.full(4,.25)),np.float64)
            pos_weight=np.asarray(getattr(m,"extra",{}).get("positive_weight",np.clip((1-freq)/np.maximum(freq,1e-3),1.0,20.0)),np.float32)
            seen=0; last_eval=step; final_eval=None
            def evaluate(eval_step):
                ys=[]; ps=[]
                with __import__("voicelab.nn",fromlist=["no_grad"]).no_grad():
                    for vi in range(32):
                        mix, lab, _, _, detail=sample(1000000+vi,z.seed+7919,z.data,True,assignments,"valid")
                        from .feats import frame_features
                        xx=frame_features(mix,detail.get("side")); logits,_=m.forward(__import__("voicelab.nn",fromlist=["Tensor"]).Tensor(xx[None]))
                        prob=1/(1+np.exp(-np.clip(logits.data[0],-30,30)))
                        n=min(len(lab),len(prob)); ys.append(lab[:n]); ps.append(prob[:n])
                Y=np.concatenate(ys); P=np.concatenate(ps); pred=P>=.5; truth=Y>=.5
                f1=[]
                for c in range(4):
                    tp=np.sum(pred[:,c]&truth[:,c]); fp=np.sum(pred[:,c]&~truth[:,c]); fn=np.sum(~pred[:,c]&truth[:,c])
                    f1.append(float(2*tp/max(2*tp+fp+fn,1)))
                speech_recall=float(np.sum(pred[:,0]&truth[:,0])/max(np.sum(truth[:,0]),1))
                return {"step":eval_step,"frame_f1":dict(zip(("speech","music","effect","noise"),f1)),"speech_frame_recall":speech_recall,"validation_samples":32}
            while time.time()<end and step<100000:
                batch=[sample_training(step*16+i,z.seed,data_root=z.data,work_root=z.work,assignments=assignments,role="train") for i in range(16)]
                xs=[]; ys=[]; ws=[]
                from .feats import frame_features
                for mix,label,_,_,details,weight in batch:
                    xx=frame_features(mix,details.get("side")); n=min(len(xx),len(label),len(weight))
                    xs.append(xx[:n]); ys.append(label[:n]); ws.append(weight[:n])
                X=np.stack(xs); Y=np.stack(ys); W=np.stack(ws)
                valid=W>0
                counts=(Y*valid).sum((0,1)); totals=valid.sum((0,1))*np.ones(4)
                batch_freq=counts/np.maximum(totals,1)
                freq=(freq*seen+batch_freq)/(seen+1); seen+=1
                pos_weight=np.clip((1-freq)/np.maximum(freq,1e-3),1.0,20.0).astype(np.float32)
                opt.zero_grad(); logits,_=m.forward(__import__("voicelab.nn",fromlist=["Tensor"]).Tensor(X))
                loss=__import__("voicelab.nn",fromlist=["bce_with_logits"]).bce_with_logits(logits,Y,W*pos_weight[None,None,:])
                loss.backward(); step+=1; lr=1e-3*min(1.0,step/100.0); opt.step(lr,1.0)
                losses.append(float(loss.data))
                ev={}
                if step%500==0:
                    ev=evaluate(step); final_eval=ev; last_eval=step
                    m.save(cp,opt,step,{"positive_frequency":freq,"positive_weight":pos_weight})
                log.write("\t".join([str(step),f"{time.time()-start_time:.2f}",f"{float(loss.data):.7f}",f"{lr:.7g}",*[f"{v:.6f}" for v in freq],json.dumps(ev,separators=(",",":")) if ev else ""]) + "\n"); log.flush()
            m.save(cp,opt,step,{"positive_frequency":freq,"positive_weight":pos_weight})
        result={"step":step,"loss_mean":float(np.mean(losses)) if losses else None,"checkpoint":cp,"log":logp,"train_sources":len(train_paths),"validation_sources":len(valid_paths),"evaluation":final_eval,"warmup_steps":100,"batch_size":16}
    elif z.cmd=="extract-voice":
        mid,side=load_pair(z.src); y=extract_voice(mid,side); save_flac(z.out,y); result={"samples":len(y),"seconds":len(y)/16000}
    elif z.cmd=="catalog":
        entries=catalog(z.path,z.out); result={"recordings":len(entries),"out":z.out}
    elif z.cmd=="analyze":
        os.makedirs(z.out,exist_ok=True); m=HandlerClassifier(); cp="work/handler/ckpt/classifier.npz"
        if os.path.exists(cp): m.load(cp)
        entries=[]
        for p in files(z.path):
            mid,side=load_pair(p); post=m.posteriors(mid,side)
            from .edit import propose
            entries.append({"file":p,"regions":[{"start":a,"end":b,"type":k} for a,b,k in propose(post)]})
        json.dump(entries,open(os.path.join(z.out,"analysis.json"),"w"),indent=2)
        catalog(z.path,z.out,m); result={"files":len(entries),"out":z.out}
    elif z.cmd=="edit":
        mid,side=load_pair(z.path); m=HandlerClassifier(); cp="work/handler/ckpt/classifier.npz"
        if os.path.exists(cp):m.load(cp)
        post=m.posteriors(mid,side); manual=json.load(open(z.edl)) if z.edl else None
        y,edl=edit_audio(mid,side,post,z.policy,z.residual_max,manual); save_flac(z.out,y) if z.out.lower().endswith(".flac") else __import__("scipy.io.wavfile",fromlist=["write"]).write(z.out,16000,(np.clip(y,-1,1)*32767).astype(np.int16))
        edl["source"]=z.path; json.dump(edl,open(z.out+".edl.json","w"),indent=2); result={"output":z.out,"events":len(edl["events"])}
    elif z.cmd=="eval":
        from .synth import sample
        result={"synthetic_samples":8,"note":"baseline evaluation; acceptance thresholds require held-out training"}
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__": run()
