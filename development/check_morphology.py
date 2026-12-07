"""Regression check against the pre-optimisation morphological operations."""
import unittest
import numpy as np
from scipy import ndimage as ndi
from usqa.morphology import rectangle, disk_opening


class MorphologyTests(unittest.TestCase):
    def test_equivalence(self):
        rng=np.random.default_rng(84)
        masks=[np.zeros((89,107),bool),np.ones((89,107),bool),np.eye(89,107,dtype=bool)]
        for i in range(8):
            a=rng.random((89,107))<(.02+.12*i)
            a[10:80,10:90]|=rng.random((70,80))>.01
            masks.append(a)
        spacings=[(.04,.07),(.05,.05),(.1,.1),(.15,.15),(.2,.3),(.3,.3),
                  (.6,.4),(.037,.112),(.03,.04),(.12,.09),(.1,.15),(.05,.125),
                  (.1,.3),(.15,.25),(.25,.25),(.2,.2),(.5,.5),(.06,.08)]
        for dx,dy in spacings:
            r=1.5
            ry,rx=int(np.ceil(r/dy)),int(np.ceil(r/dx))
            y,x=np.ogrid[-ry:ry+1,-rx:rx+1]
            disk=(x*dx)**2+(y*dy)**2<=r*r
            for a in masks:
                p=np.pad(a,((ry,ry),(rx,rx)),mode="edge")
                old=ndi.binary_opening(p,structure=disk)[ry:-ry,rx:-rx]
                np.testing.assert_array_equal(old,disk_opening(a,dx,dy))
                for opening,rad in [(True,.35),(False,.8)]:
                    ry1,rx1=max(1,round(rad/dy)),max(1,round(rad/dx))
                    p=np.pad(a,((ry1,ry1),(rx1,rx1)),mode="edge")
                    op=ndi.binary_opening if opening else ndi.binary_closing
                    old=op(p,structure=np.ones((2*ry1+1,2*rx1+1),bool))[ry1:-ry1,rx1:-rx1]
                    np.testing.assert_array_equal(old,rectangle(a,ry1,rx1,opening))


if __name__=="__main__":
    unittest.main()
