import sys, glob; sys.path.insert(0,'/home/claude/r4')
import numpy as np
from voicelab import audio, preprocess, stage1
from voicelab.handler import emulate, synth
m,mean,std=emulate.load_emulator('/home/claude/w3/ckpt/unitae_s1_k96.npz')
sp=preprocess.load_any('/home/claude/r4/data/audio/speaker1/speaker1_edited_000.flac')[16000*30:16000*150]
rng=np.random.default_rng(0)
def rms_act(x):
    h=1600; f=x[:len(x)//h*h].reshape(-1,h); e=(f**2).mean(1); return np.sqrt(e[e>np.percentile(e,50)].mean())
lm0,act0,off0=emulate.prepare(sp); e0,_=emulate.residual(m,mean,std,lm0,off0)
print("clean speech residual median %.3f p90 %.3f"%(np.median(e0[act0]),np.percentile(e0[act0],90)))
for kind in ("effect","noise"):
    for snr in (10,5,0,-5):
        src=synth.procedural(kind,len(sp),np.random.default_rng(1))
        if kind=="effect":
            ev=np.zeros(len(sp)); 
            for t in np.linspace(5,110,10):
                a=int(t*16000); b=a+int(rng.uniform(.5,1.5)*16000); ev[a:b]=1
            src=src*ev
        g=rms_act(sp)/ (rms_act(src[ev>0] if kind=='effect' else src)+1e-9) * 10**(-snr/20) if kind!='effect' else rms_act(sp)/(np.sqrt((src[ev>0]**2).mean())+1e-9)*10**(-snr/20)
        mix=sp+g*src
        lm,act,off=emulate.prepare(mix); e,_=emulate.residual(m,mean,std,lm,off)
        n=min(len(e),len(e0),len(act0))
        if kind=="effect":
            evf=ev[np.minimum(np.arange(n)*256,len(ev)-1)]>0
            pos=e[:n][evf&act0[:n]]; neg=e[:n][(~evf)&act0[:n]]
        else:
            pos=e[:n][act0[:n]]; neg=e0[:n][act0[:n]]
        print(f"{kind:7s} level {snr:+3d} dB: AUC {emulate.auc(pos,neg):.3f}  residual speech-only {np.median(neg):.3f} -> with foreign {np.median(pos):.3f}")
