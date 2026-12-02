import sys; sys.path.insert(0,'/home/claude/r4')
import numpy as np
from voicelab import preprocess
from voicelab.handler import emulate
m,mean,std=emulate.load_emulator('/home/claude/w3/ckpt/unitae_s1_k96.npz')
y=preprocess.load_any('/home/claude/real_ex/spk/video_db2ee7_000.flac')
lm,act,off=emulate.prepare(y); e,_=emulate.residual(m,mean,std,lm,off)
t=np.arange(len(e))*256/16000
def reg(a,b): return (t>=a)&(t<b)
pure=reg(0.05,3.2)|reg(191.34,191.62)
near=reg(-1,4.0)|reg(190.3,193.3)
neg=act&~near
print("pure-effect frames",pure.sum(),"speech frames elsewhere",neg.sum())
print("AUC pure effect vs speech: %.3f"%emulate.auc(e[pure],e[neg]))
print("residual: speech median %.3f p90 %.3f p99 %.3f | pure effect median %.3f min %.3f"%(np.median(e[neg]),np.percentile(e[neg],90),np.percentile(e[neg],99),np.median(e[pure]),e[pure].min()))
thr=np.percentile(e[neg],99)
print("share of pure-effect frames above speech p99: %.2f"%(e[pure]>thr).mean())
for a,b in ((3.2,3.55),(191.62,192.10)):
    r=reg(a,b); print(f"overlap {a}-{b}: median {np.median(e[r]):.3f} max {e[r].max():.3f}; share above speech p99 {(e[r]>thr).mean():.2f}")
# false alarms: frames elsewhere above p99 of their own
far=~near
runs=(e>np.percentile(e[neg],99.5))&far
print("frames elsewhere above speech p99.5 (by definition ~0.5%%): %d"%runs.sum())
