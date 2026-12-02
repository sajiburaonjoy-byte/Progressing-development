"""Audio Handler numerical and deterministic checks. Run: python tests/test_handler.py."""
import os,sys,tempfile,unittest
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),".."))
from voicelab import nn
class HandlerTests(unittest.TestCase):
 def grad(self,fn,x):
  x.grad=None; y=fn(); y.backward(); g=x.grad.copy(); worst=0
  for i in range(x.data.size):
   old=x.data.flat[i]; x.data.flat[i]=old+1e-6; a=float(np.asarray(fn().data).sum()); x.data.flat[i]=old-1e-6; b=float(np.asarray(fn().data).sum()); x.data.flat[i]=old
   num=(a-b)/2e-6; ana=g.flat[i]; worst=max(worst,abs(num-ana)/max(1e-6,abs(num)+abs(ana)))
  return worst
 def test_dilated_conv(self):
  nn.DT=np.float64; r=np.random.default_rng(1); x=nn.param(r.normal(size=(1,4,2))); w=nn.param(r.normal(size=(3,2,2))); b=nn.param(r.normal(size=2))
  worst=self.grad(lambda:nn.conv1d(x,w,b,dilation=2),x)
  self.assertLess(worst,1e-5)
 def test_sigmoid_grad(self):
  nn.DT=np.float64; x=nn.param(np.array([-.4])); self.assertLess(self.grad(lambda:nn.sigmoid(x),x),1e-5)
 def test_bce_grad(self):
  nn.DT=np.float64; x=nn.param(np.array([-.4])); f=lambda:nn.bce_with_logits(x,np.array([0.]))
  self.assertLess(self.grad(f,x),1e-5)
 def test_features_and_synth(self):
  from voicelab.handler.feats import frame_features
  from voicelab.handler.synth import sample
  x,y,_,_=sample(2,9); self.assertTrue(np.array_equal(x,sample(2,9)[0]))
  self.assertEqual(frame_features(x).shape[1],85)
 def test_chunked_features_match(self):
  from voicelab.handler.feats import frame_features
  r=np.random.default_rng(17); y=r.normal(0,.03,16000*4); side=r.normal(0,.002,len(y))
  a=frame_features(y,side,chunk_seconds=30)
  b=frame_features(y,side,chunk_seconds=.37)
  self.assertEqual(a.shape,b.shape)
  self.assertLess(float(np.max(np.abs(a-b))),1e-4)
  x,S,Q=frame_features(y,side,return_stft=True,chunk_seconds=.5)
  self.assertEqual(S.shape[0],x.shape[0]); self.assertEqual(Q.shape,S.shape)
 def test_synth_labels_stereo_and_split_freeze(self):
  from voicelab.handler.synth import sample,split_files
  import json
  a=sample(71,4,return_details=True); b=sample(71,4,return_details=True)
  self.assertTrue(np.array_equal(a[0],b[0])); self.assertTrue(np.array_equal(a[1],b[1]))
  self.assertEqual(a[1].shape,(501,4)); self.assertEqual(a[4]["scenario"],b[4]["scenario"])
  self.assertTrue(np.isfinite(a[0]).all()); self.assertTrue(np.isfinite(a[1]).all())
  with tempfile.TemporaryDirectory() as d:
   p1=os.path.join(d,"speaker_a","one.wav"); p2=os.path.join(d,"speaker_a","two.wav")
   os.makedirs(os.path.dirname(p1)); open(p1,"wb").close(); open(p2,"wb").close()
   state=os.path.join(d,"state.json"); first=split_files([p1],state)
   with open(state) as f: old=json.load(f)
   second=split_files([p1,p2],state)
   self.assertEqual(second[next(k for k in second if k in old)],next(iter(old.values())))
   self.assertIn("valid",second.values())
 def test_synth_uses_owner_audio_sources(self):
  from scipy.io import wavfile
  from voicelab.handler.synth import sample
  with tempfile.TemporaryDirectory() as d:
   os.makedirs(os.path.join(d,"voices","speaker1"))
   t=np.arange(16000)/16000; y=(.15*np.sin(2*np.pi*180*t)*32767).astype(np.int16)
   wavfile.write(os.path.join(d,"voices","speaker1","voice.wav"),16000,y)
   outputs=[sample(i,12,data_root=d,return_details=True) for i in range(30)]
   x,labels,clean,foreign,meta=next(item for item in outputs if "speech" in item[4]["sources"])
   self.assertIn("speech",meta["sources"])
   self.assertEqual(len(x),8*16000); self.assertEqual(len(clean),len(x))
 def test_feedback_and_hard_negative_training_windows(self):
  from scipy.io import wavfile
  from voicelab.handler.synth import sample_training
  with tempfile.TemporaryDirectory() as d:
   src=os.path.join(d,"clean.wav"); work=os.path.join(d,"work"); os.makedirs(os.path.join(work,"handler"))
   t=np.arange(12*16000)/16000; y=(.12*np.sin(2*np.pi*190*t)*32767).astype(np.int16)
   wavfile.write(src,16000,y)
   feedback=[{"file":src,"start":3.0,"end":5.0,"label":"effect"}]
   fp=os.path.join(work,"handler","feedback.json")
   with open(fp,"w") as f: __import__("json").dump(feedback,f)
   found=None
   for i in range(250):
    item=sample_training(i,31,work_root=work)
    if item[4]["scenario"]=="owner_feedback": found=item; break
   self.assertIsNotNone(found)
   self.assertTrue(np.any(found[1][:,2] == 1))
   self.assertTrue(np.any(found[5] == 3))
   from voicelab.handler.synth import _read_training_window
   for label, column in (("speech",0),("music",1),("effect",2),("noise",3),("pause",None)):
    _, target, _, weight, _ = _read_training_window({"file":src,"start":3.0,"end":5.0,"label":label},np.random.default_rng(8))
    self.assertTrue(np.any(weight == 3))
    if column is None: self.assertFalse(np.any(target))
    else: self.assertTrue(np.any(target[:,column] == 1))
   os.remove(fp)
   hp=os.path.join(work,"handler","hard_negatives.json")
   with open(hp,"w") as f: __import__("json").dump([{"file":src,"start":2.0,"end":4.0}],f)
   found=None
   for i in range(250):
    item=sample_training(i,47,work_root=work)
    if item[4]["scenario"]=="owner_feedback": found=item; break
   self.assertIsNotNone(found)
   self.assertEqual(found[4]["label"],"speech")
   self.assertTrue(np.all(found[1][:,0] >= 0))
   self.assertTrue(np.any(found[5] == 3))
 def test_feature_pair_length_validation(self):
  from voicelab.handler.feats import frame_features
  with self.assertRaises(ValueError): frame_features(np.zeros(2000),np.zeros(1999))
 def test_extract_stereo_sidecar_and_segment_size(self):
  import shutil,subprocess
  if not shutil.which("ffmpeg") or not shutil.which("ffprobe"): self.skipTest("ffmpeg/ffprobe unavailable")
  from scipy.io import wavfile
  from voicelab.handler.cli import extract,files
  from voicelab.handler.feats import load_pair
  with tempfile.TemporaryDirectory() as d:
   src=os.path.join(d,"src"); dst=os.path.join(d,"dst"); os.makedirs(os.path.join(src,"speaker"))
   t=np.arange(48000)/16000; stereo=np.stack([.2*np.sin(2*np.pi*220*t),.2*np.sin(2*np.pi*220*t+.3)],1)
   wavfile.write(os.path.join(src,"speaker","stereo.wav"),16000,(stereo*32767).astype(np.int16))
   self.assertEqual(extract(src,dst,seg=1),1)
   mids=files(dst); sides=sorted(os.path.join(os.path.dirname(p),os.path.basename(p)[:-5]+".side.flac") for p in mids)
   self.assertGreaterEqual(len(mids),3); self.assertEqual(len(mids),len(sides)); self.assertTrue(all(os.path.exists(p) for p in sides))
   for m,s in zip(mids,sides): self.assertEqual(len(load_pair(m)[0]),len(load_pair(m)[1]))
   self.assertEqual(extract(src,dst,seg=1),0)
 def test_classifier_chunked_inference_and_checkpoint_state(self):
  from voicelab.handler.classifier import HandlerClassifier
  r=np.random.default_rng(19); model=HandlerClassifier(3)
  x=r.normal(size=(2200,85)).astype(np.float32)
  whole=model._infer(x,chunk=len(x),overlap=0)
  chunked=model._infer(x,chunk=1024,overlap=128)
  self.assertEqual(chunked.shape,(2200,4))
  self.assertLess(float(np.max(np.abs(whole-chunked))),1e-5)
  probs,acts=model._infer(x,chunk=1024,overlap=128,activations=True)
  self.assertEqual(probs.shape,(2200,4)); self.assertEqual(acts.shape,(2200,128))
  with tempfile.TemporaryDirectory() as d:
   path=os.path.join(d,"classifier.npz")
   opt=nn.Adam(model.p); model.save(path,opt,17,{"positive_weight":np.array([1.,2.,3.,4.])})
   restored=HandlerClassifier(3); opt2=nn.Adam(restored.p)
   self.assertEqual(restored.load(path,opt2),17)
   self.assertTrue(np.array_equal(restored.extra["positive_weight"],[1.,2.,3.,4.]))
 def test_slow_20_minute_feature_memory(self):
  if os.environ.get("VOICELAB_SLOW") != "1": self.skipTest("set VOICELAB_SLOW=1")
  import resource
  from voicelab.handler.feats import frame_features
  y=np.zeros(16000*20*60,np.float32); x=frame_features(y,chunk_seconds=30)
  self.assertEqual(x.shape,(75001,85))
  self.assertLess(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1536)
if __name__=="__main__": unittest.main()
