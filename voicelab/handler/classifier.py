"""Residual temporal voice/music/effect/noise classifier; train with handler train."""
import os, numpy as np
from .. import nn
def _init(shape,rng,scale=None): return nn.param((rng.normal(size=shape)*(scale or (2/shape[0])**.5)).astype(np.float32))
class HandlerClassifier:
    def __init__(self,seed=0):
        r=np.random.default_rng(seed); self.p={}
        def add(k,sh,scale=None): self.p[k]=_init(sh,r,scale)
        add("in.W",(85,128)); add("in.b",(128,))
        for i in range(6):
            add(f"b{i}.g",(128,)); self.p[f"b{i}.g"].data[:]=1
            add(f"b{i}.be",(128,))
            add(f"b{i}.W",(5,128,128),np.sqrt(2.0/(5*128))); add(f"b{i}.b",(128,))
        add("out.W",(128,4)); add("out.b",(4,))
    def forward(self,x):
        h=nn.relu(nn.linear(x,self.p["in.W"],self.p["in.b"]))
        for i,d in enumerate((1,2,4,8,16,1)):
            z=nn.layernorm(h,self.p[f"b{i}.g"],self.p[f"b{i}.be"])
            z=nn.relu(nn.conv1d(z,self.p[f"b{i}.W"],self.p[f"b{i}.b"],dilation=d))
            h=nn.add(h,z)
        return nn.linear(h,self.p["out.W"],self.p["out.b"]),h
    def _infer(self, X, chunk=2048, overlap=128, activations=False):
        out=[]; acts=[]
        if len(X)==0:
            empty=np.zeros((0,4),np.float32)
            return (empty,np.zeros((0,128),np.float32)) if activations else empty
        stride=chunk-overlap
        starts=list(range(0,len(X),stride))
        with nn.no_grad():
            for j,start in enumerate(starts):
                stop=min(len(X),start+chunk)
                z,h=self.forward(nn.Tensor(X[None,start:stop]))
                lo=0 if j==0 else overlap//2
                hi=len(z.data[0]) if stop==len(X) else len(z.data[0])-overlap//2
                out.append(1/(1+np.exp(-np.clip(z.data[0,lo:hi],-30,30))))
                if activations: acts.append(h.data[0,lo:hi].copy())
                if stop==len(X): break
        probs=np.concatenate(out,axis=0)
        if len(probs)>len(X): probs=probs[:len(X)]
        if activations:
            h=np.concatenate(acts,axis=0)[:len(X)]
            return probs,h
        return probs
    def posteriors(self,mid,side=None):
        from .feats import frame_features
        return self._infer(frame_features(mid,side))
    def penultimate(self,mid,side=None):
        from .feats import frame_features
        return self._infer(frame_features(mid,side),activations=True)[1]
    def save(self,path,opt=None,step=0,extra=None):
        os.makedirs(os.path.dirname(path) or ".",exist_ok=True)
        d={k:v.data for k,v in self.p.items()}; d["step"]=np.array(step)
        if extra:
            for k,v in extra.items(): d["extra_"+k]=np.asarray(v)
        if opt:
            d["opt_t"]=np.array(opt.t)
            for k,v in opt.m.items(): d["m_"+k]=v
            for k,v in opt.v.items(): d["v_"+k]=v
        np.savez_compressed(path,**d)
    def load(self,path,opt=None):
        z=np.load(path)
        for k,v in self.p.items(): v.data[:]=z[k]
        if opt and "opt_t" in z:
            opt.t=int(z["opt_t"])
            for k in opt.m: opt.m[k][:]=z["m_"+k]; opt.v[k][:]=z["v_"+k]
        self.extra={k[6:]:z[k].copy() for k in z.files if k.startswith("extra_")}
        return int(z["step"]) if "step" in z else 0
