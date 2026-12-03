"""Regression contracts for constrained foreground layers, independent of models."""
import sys
import unittest
from pathlib import Path
import numpy as np
import tempfile
import cv2
from PIL import Image

from wp3d.subject_layers import prepare, alpha_for_layer, build


class SubjectLayersTest(unittest.TestCase):
    def test_continuous_surface_keeps_matte_depth_span_and_full_gain(self):
        h,w=240,160
        alpha=np.zeros((h,w),'float32');alpha[20:220,20:140]=1;alpha[20:220,19]=.4
        depth=np.tile(np.linspace(.2,.9,w,dtype='float32'),(h,1))
        plan=prepare(alpha,depth)
        foreground=np.dstack([np.full((h,w,3),.7,'float32'),alpha])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            Image.fromarray(np.uint8(foreground*255+.5)).save(root/'fg.png')
            Image.new('RGB',(w,h),'gray').save(root/'bg.png')
            raw=(root/'fg.png').read_bytes()
            fields=[np.full((229,129),v,'float32') for v in (.15,.7)]
            baseline=dict(layers=[dict(texture='bg.png',q=fields[0]),dict(texture='fg.png',q=fields[1])])
            cfg=dict(w=w,h=h,fx=1.46,fy=1.46*w/h,pivot=[.5,.5,.75])
            result=build(plan,foreground[...,:3],baseline,(fields,1.14,1.),cfg,root,.8)
            self.assertIsNotNone(result)
            candidate,geometry,record=result
            self.assertEqual(len(candidate['layers']),2)
            self.assertEqual((root/'fg.png').read_bytes(),raw)
            self.assertEqual(geometry[2],1.)
            self.assertGreaterEqual(record['depthSpan'],record['targetDepthSpan']*.98)
            self.assertGreater(float(np.ptp(geometry[0][1])),.25)

    def test_soft_edges_have_one_owner_and_preserve_composite(self):
        rng = np.random.default_rng(381)
        alpha = rng.integers(0, 256, (63, 97)).astype('float32')/255
        alpha[12:40, 10:70] = 1
        foreground = rng.random((*alpha.shape, 3), dtype='float32')
        background = rng.random((*alpha.shape, 3), dtype='float32')
        for count in (2, 3, 8, 11):
            labels = rng.integers(count, size=alpha.shape)
            union = np.zeros_like(alpha)
            composite = background.copy()
            for k in range(count):
                a = alpha_for_layer(alpha, labels, k)
                # Even arbitrary hidden fill must not alter the neutral result.
                color = np.where((labels > k)[..., None], rng.random(foreground.shape), foreground)
                union = a+(1-a)*union
                composite = a[..., None]*color+(1-a[..., None])*composite
            np.testing.assert_array_equal(union, alpha)
            np.testing.assert_allclose(composite, alpha[..., None]*foreground+(1-alpha[..., None])*background, atol=1e-7)

    def test_plan_ignores_background_depth_and_rejects_flat_subject(self):
        alpha = np.zeros((120, 160), 'float32')
        alpha[30:95, 35:115] = 1
        depth = np.tile(np.linspace(0, 1, 160, dtype='float32'), (120, 1))
        plan = prepare(alpha, depth)
        changed = depth.copy()
        changed[alpha == 0] = 99
        np.testing.assert_array_equal(plan['q'], prepare(alpha, changed)['q'])
        self.assertIsNone(prepare(alpha, np.ones_like(depth)*.7))
        self.assertIsNone(prepare(np.zeros_like(alpha), depth))

    def test_decoder_budget_does_not_require_downsampling_matte(self):
        depth = np.tile(np.linspace(0, 1, 1024, dtype='float32'), (1024, 1))
        plan = prepare(np.ones_like(depth), depth)
        count = len(plan['cuts'])+1
        self.assertLessEqual((count+3)*depth.size, 12_000_000)
        self.assertLessEqual(count+1, 12)


if __name__ == '__main__':
    unittest.main()
