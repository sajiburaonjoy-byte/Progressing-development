"""Recording statistics and pairwise voice-profile comparisons."""
import os,json,numpy as np
from .feats import load_pair,frame_features
from .classifier import HandlerClassifier
from .. import preprocess
def catalog(path,out,model=None):
    paths=[path] if os.path.isfile(path) else [os.path.join(d,f) for d,_,fs in os.walk(path) for f in fs if f.lower().endswith((".flac",".wav")) and not f.endswith(".side.flac")]
    model=model or HandlerClassifier(); entries=[]
    for p in sorted(paths):
        mid,side=load_pair(p); X=frame_features(mid,side); post=model.posteriors(mid,side)
        sp=post[:,0]>.5; foreign=np.maximum(post[:,1],post[:,2])>.6
        profile=X[sp,:64].mean(0).tolist() if sp.any() else [0.]*64
        entries.append({"file":p,"speaker":os.path.basename(os.path.dirname(p)),"seconds":len(mid)/16000,"speech_frac":float(sp.mean()),"pause_frac":float((~sp).mean()),"overlap_frac":float((sp&foreign).mean()),"foreign_frac":float(foreign.mean()),"effect_events":len(__import__("voicelab.handler.edit",fromlist=["regions"]).regions(post[:,2]>.6)),"effect_seconds":float((post[:,2]>.6).mean()*len(mid)/16000),"music_frac":float((post[:,1]>.6).mean()),"side_over_mid_db_median":float(np.median(X[sp,64:80].mean(1)-1)*30) if side is not None and sp.any() else None,"has_side":side is not None,"snr_db":None,"clipped_samples":int((np.abs(mid)>=.999).sum()),"pitch_median_hz":None,"pitch_iqr_hz":None,"voice_profile":profile,"has_effects":bool(foreign.any()),"recommended_use":"unusable" if sp.mean()<.2 else ("needs_edit" if foreign.any() else "clean"),"known_effects":[]})
    os.makedirs(out,exist_ok=True); json.dump({"recordings":entries},open(os.path.join(out,"catalog.json"),"w"),indent=2)
    ranked=sorted(entries,key=lambda e:1-e["foreign_frac"],reverse=True)
    with open(os.path.join(out,"catalog.txt"),"w") as f:
        for e in ranked:f.write(f'{e["file"]}\teffect_free={1-e["foreign_frac"]:.4f}\t{e["recommended_use"]}\n')
    return entries
