"""Conservative frame-state editing and auditable EDL generation."""
import numpy as np
from scipy.ndimage import median_filter
from .. import audio
from .extractor import extract_voice
def regions(mask,hop=256,sr=16000,min_s=.15,gap=.2):
    ids=np.where(mask)[0]; out=[]
    if not len(ids): return out
    a=p=ids[0]
    for i in ids[1:]:
        if i-p<=int(gap*sr/hop): p=i
        else:
            if (p-a+1)*hop/sr>=min_s: out.append((a*hop/sr,(p+1)*hop/sr))
            a=p=i
    if (p-a+1)*hop/sr>=min_s: out.append((a*hop/sr,(p+1)*hop/sr))
    return out
def propose(post,hop=256):
    speech=post[:,0]>.5; foreign=np.maximum(post[:,1],post[:,2])>.6
    foreign=median_filter(foreign.astype(np.uint8),size=5).astype(bool)
    return [(a,b,"foreign_only" if not speech[max(0,int(a*16000/hop)):min(len(speech),int(b*16000/hop))].any() else "overlap") for a,b in regions(foreign,hop)]
def edit_audio(mid,side,post,policy="trim",residual_max=.35,manual=None):
    y=np.asarray(mid,np.float64); ev=[]; edits=propose(post)
    if manual is not None: edits=[(float(e["start"]),float(e["end"]),e["action"]) for e in manual]
    parts=[]; pos=0; sr=16000
    for i,(a,b,typ) in enumerate(edits):
        a=max(0,min(len(y)/sr,a)); b=max(a,min(len(y)/sr,b))
        ia,ib=int(a*sr),int(b*sr)
        if ia<pos: continue
        parts.append(y[pos:ia])
        action="cut" if typ in ("foreign_only","cut") else "mask"
        if action=="mask" and policy!="drop":
            seg=y[ia:ib]
            ss=side[ia:ib] if side is not None else None
            z=extract_voice(seg,ss)
            if policy=="trim": z=np.zeros(min(len(z),int(.2*sr)))
            parts.append(z)
        else: parts.append(np.zeros(min(ib-ia,int(.2*sr))))
        ev.append({"id":i+1,"start":a,"end":b,"action":action,"type":typ,"confidence":float(np.mean(np.max(post[max(0,int(a*sr/256)):max(1,int(b*sr/256))],axis=1))) if len(post) else 0,"residual":None,"unresolved":typ=="overlap","known_effect":None,"reason":"classifier proposal; review required"})
        pos=ib
    parts.append(y[pos:])
    out=np.concatenate(parts) if parts else y.copy()
    return out,{"source":"","sr":sr,"duration_in":len(y)/sr,"duration_out":len(out)/sr,"policy":policy,"events":ev,"time_map":[]}
