"""Focused checks for the rejection-only geometry preflight."""
import sys,tempfile,unittest
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from wp3d.motion import core_cell_mask,select_geometry

def visible(alpha,cols,rows):
 a=np.asarray(Image.fromarray(np.uint8(alpha*255+.5)).resize((cols,rows)))
 return np.maximum.reduce([a[:-1,:-1],a[1:,:-1],a[:-1,1:],a[1:,1:]])>13

class PreflightTest(unittest.TestCase):
 def test_core_is_subset_after_alpha_raise(self):
  rng=np.random.default_rng(379)
  for w,h in [(465,1024),(1024,465),(23,39),(128,128)]:
   for i in range(15):
    a=(cv2.resize(rng.random((8,8)).astype('float32'),(w,h))>.5).astype('float32')
    if i%3==0:a=cv2.GaussianBlur(a,(0,0),1.3)
    if i==0:a[:]=1
    core=core_cell_mask(a,129,229)
    raised=np.maximum(a,rng.random(a.shape).astype('float32')*(a>.02))
    self.assertFalse((core&~visible(raised,129,229)).any())
 def test_empty_matte_does_not_reject_foreground(self):
  self.assertFalse(core_cell_mask(np.zeros((1024,465),'float32'),129,229).any())
 def test_early_rejection_still_fails_exact_check(self):
  rng=np.random.default_rng(379);rejected=0
  with tempfile.TemporaryDirectory() as name:
   folder=Path(name);a=np.zeros((160,96),'float32');a[10:150,8:88]=1
   final=np.maximum(a,cv2.GaussianBlur(a,(0,0),4))
   Image.new('RGBA',(96,160),(30,40,50,255)).save(folder/'bg.png')
   rgba=np.full((160,96,4),100,'uint8');rgba[...,3]=np.uint8(final*255+.5);Image.fromarray(rgba).save(folder/'fg.png')
   for i in range(30):
    shape=(9,7) if i%2 else (229,129)
    q=cv2.resize(rng.random(shape).astype('float32')*1.1+.08,(129,229))
    cfg=dict(fx=1.46,fy=1.46*96/160,pivot=[.5,.5,.75],variants=[dict(layers=[dict(texture='bg.png',q=np.full((229,129),.15)),dict(texture='fg.png',q=q)])])
    masks=[np.ones((228,128),bool),core_cell_mask(a,129,229)]
    for route in ['regional_depth','subject_edge']:
     if select_geometry(cfg,folder,route,.8,masks) is None:
      rejected+=1;self.assertIsNone(select_geometry(cfg,folder,route,.8))
   self.assertGreater(rejected,0)

if __name__=='__main__':unittest.main()
