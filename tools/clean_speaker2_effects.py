"""Conservatively suppress the known stereo effects in speaker2_female_000.

The effect catalogue stores paired mid/side snippets. We align each mid snippet to
its source mono recording, then use the paired side snippet as an effect-only mask.
Only confidently aligned events are changed. Original source is never overwritten.
"""
from __future__ import annotations
import argparse, json, os, re, sys
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter
from numpy.lib.stride_tricks import sliding_window_view
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from voicelab import audio


def align_snippet(source: np.ndarray, template: np.ndarray, expected: float, radius: float = 3.5):
    """Return (sample_start, normalized correlation); coarse 4x then full-rate refine."""
    sr = audio.SR
    lo = max(0, int((expected-radius)*sr)); hi = min(len(source), int((expected+radius+len(template)/sr)*sr))
    x = source[lo:hi:4].astype(np.float64); e = template[::4].astype(np.float64)
    if len(x) < len(e) or len(e) < 128:
        return None, 0.0
    x -= x.mean(); e -= e.mean()
    w = sliding_window_view(x, len(e)); dots = w @ e
    en = np.einsum('ij,ij->i', w, w)
    score = np.abs(dots) / np.sqrt(np.maximum(en*np.dot(e,e), 1e-15))
    k = int(np.argmax(score)); coarse = lo + k*4
    a=max(0,coarse-8); b=min(len(source)-len(template),coarse+9)
    best=(-1.0,a)
    ee=template.astype(np.float64); ee-=ee.mean(); ee_norm=np.dot(ee,ee)
    for st in range(a,b):
        xx=source[st:st+len(ee)].astype(np.float64); xx-=xx.mean()
        q=abs(float(np.dot(xx,ee)))/np.sqrt(max(float(np.dot(xx,xx))*ee_norm,1e-15))
        if q>best[0]: best=(q,st)
    return best[1], float(best[0])


def suppress_event(source, side, start, max_atten_db=18.0):
    """Apply a conservative, smoothed side-dominance mask to one aligned event."""
    n=min(len(side),len(source)-start)
    if n<=0: return source
    side=side[:n].astype(np.float64); mid=source[start:start+n].astype(np.float64)
    # STFTs share the same analysis window and hop. Side is the spatially distinct effect.
    M=audio.stft(mid); S=audio.stft(side)[:len(M)]
    ratio=np.abs(S)/(np.abs(M)+1e-7)
    raw=np.clip(1.0-ratio**2,0.0,1.0)**2
    # Smooth mask in time/frequency to avoid musical-noise and zipper artefacts.
    gain=gaussian_filter(raw, sigma=(0.8,1.0), mode='nearest')
    floor=10**(-max_atten_db/20)
    gain=np.maximum(gain,floor)
    cleaned=audio.istft(M*gain,len(mid))
    # 12 ms equal-power style crossfade around the changed segment.
    fade=min(int(.012*audio.SR), n//4)
    if fade>0:
        w=np.linspace(0,1,fade,endpoint=False)
        cleaned[:fade]=mid[:fade]*(1-w)+cleaned[:fade]*w
        cleaned[-fade:]=cleaned[-fade:]*(1-w[::-1])+mid[-fade:]*w[::-1]
    source[start:start+n]=cleaned.astype(source.dtype,copy=False)
    return source


def run(src, effects_dir, out, report_path, min_corr=.10, time_offset=0.0):
    source,sr=sf.read(src,dtype='float32')
    if sr!=audio.SR or source.ndim!=1: raise ValueError('expected 16 kHz mono source')
    original=source.copy(); decisions=[]; applied=0
    files=sorted(p for p in os.listdir(effects_dir) if p.startswith('video3_effect_') and p.endswith('.flac') and not p.endswith('.side.flac'))
    for name in files:
        m=re.search(r'_(\d+(?:\.\d+)?)s\.flac$',name)
        if not m: continue
        expected=float(m.group(1))-float(time_offset);
        if expected < 0: continue
        midp=os.path.join(effects_dir,name); sidep=midp[:-5]+'.side.flac'
        if not os.path.exists(sidep):
            decisions.append({'file':name,'status':'skip_no_side'}); continue
        mid,_=sf.read(midp,dtype='float32'); side,_=sf.read(sidep,dtype='float32')
        n=min(len(mid),len(side)); mid=mid[:n]; side=side[:n]
        start,corr=align_snippet(original,mid,expected)
        rec={'file':name,'expected_time_s':expected+float(time_offset),'segment_expected_time_s':expected,'matched_time_s':None if start is None else round(start/sr,4),'correlation':round(corr,4),'duration_s':round(n/sr,4)}
        if start is None or corr<min_corr:
            rec['status']='skip_low_confidence'; decisions.append(rec); continue
        # Side must carry meaningful energy; otherwise this pair cannot justify a change.
        side_rms=float(np.sqrt(np.mean(side**2))); mid_rms=float(np.sqrt(np.mean(mid**2)))
        rec['side_to_mid_db']=round(20*np.log10((side_rms+1e-9)/(mid_rms+1e-9)),2)
        if side_rms < 1e-5:
            rec['status']='skip_weak_side'; decisions.append(rec); continue
        suppress_event(source,side,start)
        rec['status']='masked'; decisions.append(rec); applied+=1
    os.makedirs(os.path.dirname(out) or '.',exist_ok=True)
    sf.write(out, np.clip(source,-1,1), sr, format='FLAC', subtype='PCM_16')
    report={'source':src,'output':out,'sample_rate':sr,'duration_s':len(source)/sr,'candidate_events':len(decisions),'applied_events':applied,'min_correlation':min_corr,'segment_time_offset_s':float(time_offset),'events':decisions}
    os.makedirs(os.path.dirname(report_path) or '.',exist_ok=True)
    with open(report_path,'w') as f: json.dump(report,f,indent=2)
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('effects_dir'); ap.add_argument('out'); ap.add_argument('--report',default='speaker2_effect_cleanup.json'); ap.add_argument('--min-corr',type=float,default=.10); ap.add_argument('--time-offset',type=float,default=0.0)
    a=ap.parse_args(); print(json.dumps(run(a.src,a.effects_dir,a.out,a.report,a.min_corr,a.time_offset),indent=2))
