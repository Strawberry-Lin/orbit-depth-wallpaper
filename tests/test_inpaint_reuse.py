"""Exact-input reuse, invalidation, interpolation and original-colour checks."""
import sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from wp3d import layered

class InpaintReuseTest(unittest.TestCase):
 def setUp(self):
  layered.reset_inpaint_cache();self.calls=0
  self.rgb=np.random.default_rng(379).random((93,57,3),dtype=np.float32)
  self.hole=np.zeros((93,57),bool);self.hole[25:60,10:40]=True
  def infer(role,inputs,outputs):
   self.calls+=1
   return {'output':np.clip(inputs['image']*.7+.2,0,1)*255}
  self.mock=patch.object(layered,'infer',infer,create=True);self.mock.start()
 def tearDown(self):self.mock.stop();layered.reset_inpaint_cache()
 def test_identical_inputs_reuse_prediction(self):
  a=layered.inpaint(self.rgb,self.hole);b=layered.inpaint(self.rgb.copy(),self.hole.copy())
  self.assertEqual(self.calls,1);np.testing.assert_array_equal(a,b)
  np.testing.assert_array_equal(b[~self.hole],self.rgb[~self.hole])
 def test_changed_image_or_mask_invalidate(self):
  layered.inpaint(self.rgb,self.hole)
  changed=self.rgb.copy();changed[0,0]=1-changed[0,0];layered.inpaint(changed,self.hole)
  mask=self.hole.copy();mask[5:12,5:12]=True;layered.inpaint(changed,mask)
  self.assertEqual(self.calls,3)
 def test_reuse_keeps_call_specific_interpolation(self):
  layered.inpaint(self.rgb,self.hole,True)
  reused=layered.inpaint(self.rgb,self.hole,False)
  self.assertEqual(self.calls,1)
  layered.reset_inpaint_cache();fresh=layered.inpaint(self.rgb,self.hole,False)
  np.testing.assert_array_equal(reused,fresh);self.assertEqual(self.calls,2)
 def test_job_reset_releases_previous_prediction(self):
  layered.inpaint(self.rgb,self.hole);layered.reset_inpaint_cache()
  self.assertIsNone(layered._inpaint_cache);self.assertEqual(layered.inpaint_cache_hits,0)
  layered.inpaint(self.rgb,self.hole);self.assertEqual(self.calls,2)

if __name__=='__main__':unittest.main()
