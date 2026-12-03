"""Check the Android orbit at its full allowed travel before publishing a scene."""
import numpy as np
from PIL import Image

def core_cell_mask(alpha, cols, rows):
    """Only certain interior cells, for rejecting impossible geometry before inpainting.

    Alpha can increase during compositing. A wide erosion keeps every bicubic
    resize footprint inside the opaque core, so the final visibility mask must
    still include these cells. Boundary cells remain for the final exact check.
    """
    import cv2
    h, w = alpha.shape
    radius = 2 * int(np.ceil(max(w / cols, h / rows))) + 3
    core = cv2.erode((alpha >= .995).astype('uint8'), np.ones((2*radius+1,2*radius+1),'uint8'))
    core = np.asarray(Image.fromarray(core).resize((cols, rows), Image.Resampling.NEAREST)) > 0
    return np.maximum.reduce([core[:-1,:-1], core[1:,:-1], core[:-1,1:], core[1:,1:]])


def select_geometry(cfg, folder, route, gain, cell_masks=None):
    layers = cfg["variants"][0]["layers"]
    fields = [np.asarray(layer["q"], dtype=np.float32) for layer in layers]
    if any(not np.isfinite(field).all() for field in fields):
        return None
    rows, cols = fields[0].shape
    u, v = np.meshgrid(np.linspace(0,1,cols), np.linspace(0,1,rows))
    fx, fy = cfg["fx"], cfg["fy"]
    pu, pv, pq = cfg["pivot"]
    origin = np.array([(pu-.5)/(fx*pq), (.5-pv)/(fy*pq), -1/pq])
    adjustable = [i>0 or len(fields)==1 for i in range(len(fields))]
    medians = [np.median(f) for f in fields]
    masks = cell_masks
    if masks is None:
        masks = []
        for layer in layers:
            with Image.open(folder/layer["texture"]) as tex:
                alpha = np.asarray(tex.convert("RGBA").getchannel("A").resize((cols,rows)))
            masks.append(np.maximum.reduce([alpha[:-1,:-1],alpha[1:,:-1],alpha[:-1,1:],alpha[1:,1:]])>13)
    scales = [1] if route in ("layered","conservative") else ([1,.75,.5] if route=="regional_depth" else [1,.75,.5,.25,.125])
    for contrast in scales:
        qs = [m+(f-m)*contrast if change else f for f,m,change in zip(fields,medians,adjustable)]
        required = 1.14
        failed = False
        for dx,dy in [(x,y) for x in (-1,0,1) for y in (-1,0,1) if x or y]:
            ay,ax = -np.arctan(.085*pq*dx*gain/fx), np.arctan(.085*pq*dy*gain/fx)
            cy,sy,cx,sx = np.cos(ay),np.sin(ay),np.cos(ax),np.sin(ax)
            rot = np.array([[cy,0,-sy],[sx*sy,cx,sx*cy],[cx*sy,-sx,cx*cy]])
            kx,ky,kz = origin-rot@origin
            a,b = (u-.5)/fx,(.5-v)/fy
            for i,q in enumerate(qs):
                t = sy*a-cy
                den = sx*b-cx*t-kz*q
                x = .5+fx*(cy*a+sy+kx*q)/den
                y = .5-fy*(cx*b+sx*t+ky*q)/den
                if i==0:
                    margin = max(x[:,0].max(),1-x[:,-1].min(),y[0].max(),1-y[-1].min(),0)
                    required = max(required,1/max(.001,1-2*margin))
                def cross(ax,ay,bx,by): return ax*by-ay*bx
                topx,topy = np.diff(x,axis=1),np.diff(y,axis=1)
                leftx,lefty = np.diff(x,axis=0),np.diff(y,axis=0)
                areas = [cross(topx[:-1],topy[:-1],leftx[:,:-1],lefty[:,:-1]),
                         cross(topx[1:],topy[1:],leftx[:,1:],lefty[:,1:]),
                         cross(topx[:-1],topy[:-1],leftx[:,1:],lefty[:,1:]),
                         cross(topx[1:],topy[1:],leftx[:,:-1],lefty[:,:-1])]
                if np.any((np.minimum.reduce(areas)<=0)&masks[i]):
                    failed = True
                    break
            if failed: break
        if not failed:
            for zoom in (1.14,1.18,1.22,1.26,1.30,1.35):
                if zoom >= required: return qs,zoom,contrast
    return None
