"""Preserve rich foreground depth on a validated, seam-free matte surface.

Only separated vegetation enters here; portraits and true occlusion layering
keep their own routes. Depth span and camera gain are not flattened for safety.
"""
import math
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from .motion import select_geometry


def prepare(alpha, depth):
    h, w = alpha.shape
    if depth.shape != alpha.shape or not np.isfinite(depth).all():
        return None
    radius = max(1, round(max(h, w) * .002))
    core = cv2.erode((alpha > .95).astype('uint8'),
                    np.ones((2*radius+1, 2*radius+1), 'uint8')) > 0
    if core.sum() < max(32, h*w*.005):
        return None
    indices = distance_transform_edt(~core, return_distances=False, return_indices=True)
    # A depth predictor is not a segmentation model. Never use background or
    # mixed edge depth to place a thin twig in the background building's band.
    q = .15 + .85 * depth[indices[0], indices[1]]
    lo, hi = np.quantile(q[core], [.02, .98])
    if hi-lo < .12:
        return None
    q = cv2.GaussianBlur(np.float32(np.clip(q, lo, hi)), (0, 0),
                        .75*max(w/128, h/228))
    # Preserve the accepted matte's native resolution within the decoder budget
    # (one background plus the source and clock textures).
    limit = min(11, 12_000_000 // (w*h) - 3)
    if limit < 2:
        return None
    count = min(limit, max(2, int(math.ceil((hi-lo)/.06))))
    cuts = np.linspace(lo, hi, count+1)[1:-1]
    labels = np.digitize(q, cuts)
    return dict(q=q, core=core, cuts=cuts, labels=labels,
                bounds=[float(q.min()), *cuts, float(q.max())])


def alpha_for_layer(alpha, labels, index):
    # Overlap may only be hidden behind opaque original foreground. Repeating a
    # soft edge in every cumulative layer changes opacity and produces ghosts.
    return alpha * np.where(alpha == 1, labels >= index, labels == index)


def continuous_surface(plan, rgba, baseline, baseline_geometry, cfg, folder, gain):
    """A matte is a surface boundary, not eight copies of the same silhouette.

    Keep DA-V2's foreground depth span while regularizing only grid-scale slopes.
    Artificial band cuts disappear when one texture owns the continuous surface.
    Real occlusion-heavy scenes still use the separate layered route in author.py.
    """
    alpha=rgba[...,3]
    rows,cols=baseline_geometry[0][0].shape
    core=plan['core']
    raw=cv2.resize(np.float32(plan['q']),(cols,rows))
    core_grid=cv2.resize(np.float32(core),(cols,rows),interpolation=cv2.INTER_AREA)>.95
    if core_grid.sum()<16:return None
    lo,hi=np.quantile(raw[core_grid],[.05,.95])
    old=cv2.resize(baseline_geometry[0][1],alpha.shape[::-1])
    old_span=float(np.diff(np.quantile(old[core],[.05,.95]))[0])
    target_span=float(hi-lo)
    if target_span<old_span*1.2 or target_span-old_span<.05:return None
    for sigma in (0.,.5,1.,1.5,2.):
        q=cv2.GaussianBlur(raw,(0,0),sigma) if sigma else raw.copy()
        a,b=np.quantile(q[core_grid],[.05,.95])
        if b-a<1e-6:continue
        # Restore robust depth range after slope smoothing. No camera/gain reduction.
        q=np.clip((q-a)*(hi-lo)/(b-a)+lo,raw.min(),raw.max()).astype('float32')
        layers=[dict(baseline['layers'][0]),dict(baseline['layers'][1])]
        layers[0]['q']=baseline_geometry[0][0];layers[1]['q']=q
        candidate=dict(id='subject_surface',title='精细主体连续景深',layers=layers)
        candidate_cfg=dict(cfg,variants=[candidate])
        geometry=select_geometry(candidate_cfg,folder,'layered',gain)
        if geometry is None:continue
        span=float(np.diff(np.quantile(cv2.resize(q,alpha.shape[::-1])[core],[.05,.95]))[0])
        # Never accept a smoother result whose measurable depth span falls back
        # toward the old flat-looking subject route.
        if span<target_span*.98:continue
        return candidate,(geometry[0],geometry[1],1.),dict(
            depthSource='Depth Anything V2 Small',foregroundLayers=1,
            representation='continuous_matte_surface',baselineDepthSpan=round(old_span,5),
            depthSpan=round(span,5),targetDepthSpan=round(target_span,5),
            globalDepthContrast=1.,gridSmoothingSigma=sigma)
    return None


def build(plan, rgb, baseline, baseline_geometry, cfg, folder, gain):
    """Return validated layers/geometry/report, or None to retain the baseline.

    Geometry and depth benefit are checked before extra inpainting. Input files
    have already been quantized for Android; exact alpha ownership uses those
    same values. All temporary textures stay in the generation work directory.
    """
    with Image.open(folder/baseline['layers'][1]['texture']) as image:
        rgba = np.float32(image.convert('RGBA'))/255
    # Prefer exact single-surface coverage to independent alpha bands, which
    # produce seams and repeated silhouettes despite a perfect neutral composite.
    # If no full-gain surface passes, retain the already validated baseline;
    # never silently publish the old duplicate-silhouette layering.
    return continuous_surface(plan,rgba,baseline,baseline_geometry,cfg,folder,gain)
