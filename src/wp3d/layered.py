"""Phase 8 copy of phase7/layered_build.py: same RULES; depth passed in, LaMa weight-only fp16."""
"""Depth-layer decomposition with per-layer occlusion inpainting (MPI / 3D-photo style).

Generic rule set, no image-specific coordinates or thresholds:
  * DA V2 dense disparity, guided-filter aligned to RGB edges.
  * Layer cuts = natural breaks (1-D Jenks / multi-Otsu DP) of the disparity histogram,
    smallest K in [3,8] whose widest class is <= max_class_width.
  * Layer k covers itself and everything nearer.  Pixels clearly nearer than its upper cut
    (by delta) are removed (mask dilated to drop mixed edge pixels) and refilled by LaMa
    using only layer-k-and-farther context, so no foreground colour leaks behind.
  * Pixels just above the cut keep their original colour, so continuous surfaces that
    cross a cut stay seamless.
  * Each layer gets its own depth mesh; depth is clipped to the layer band and smoothed
    with a fixed Gaussian so a mesh never spans an occlusion jump.
"""
from pathlib import Path
import json,sys,time
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt
RULES={'max_class_width':.15,'k_min':3,'k_max':8,'delta':.04,'hole_dilate_frac':.006,'alpha_radius_frac':.003,'alpha_eps':1e-4,'q_far':.15,'q_near':1.0,'q_smooth_cells':1.5,'min_component_frac':5e-4,'guide_radius_frac':.004,'guide_eps':1e-3,'grid':[129,229],
 'sharpen_windows':[7,7,5,5,5],'jump':.12,'fg_expand_frac':.004,'soft_radius_frac':.006,'soft_eps':1e-3}
_inpaint_cache=None
inpaint_cache_hits=0

def reset_inpaint_cache():
 global _inpaint_cache,inpaint_cache_hits
 _inpaint_cache=None;inpaint_cache_hits=0
def sharpen(dn,windows,jump):
 # discontinuity sharpening (same purpose as 3d-photo-inpainting's sparse bilateral median pass):
 # pixels on a steep depth ramp snap to the nearer extreme so no layer receives a thin sliver of the edge
 d=dn.copy()
 for s in windows:
  ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(s,s));mx=cv2.dilate(d,ker);mn=cv2.erode(d,ker);edge=(mx-mn)>jump
  d=np.where(edge,np.where(mx-d<d-mn,mx,mn),d).astype('float32');d=np.where(edge,cv2.medianBlur(d,3),d).astype('float32')
 return d
def guided(I,p,r,eps):
 # He et al. guided filter with colour guide
 k=(2*r+1,2*r+1);mI=cv2.blur(I,k);mp=cv2.blur(p,k);cov=cv2.blur(I*p[...,None],k)-mI*mp[...,None]
 var=np.stack([np.stack([cv2.blur(I[...,a]*I[...,b],k)-mI[...,a]*mI[...,b] for b in range(3)],-1) for a in range(3)],-2)+eps*np.eye(3,dtype='float32')
 a=np.linalg.solve(var,cov[...,None])[...,0];b=mp-(a*mI).sum(-1);return (cv2.blur(a,k)*I).sum(-1)+cv2.blur(b,k)
def jenks(x,K,B=128):
 hist,edges=np.histogram(x,bins=B,range=(0,1));c=(edges[:-1]+edges[1:])/2;w=np.concatenate([[0],np.cumsum(hist)]).astype(float);s=np.concatenate([[0],np.cumsum(hist*c)]);s2=np.concatenate([[0],np.cumsum(hist*c*c)])
 def cost(i,j):
  W=w[j+1]-w[i];return 0. if W==0 else (s2[j+1]-s2[i])-(s[j+1]-s[i])**2/W
 INF=1e30;Dp=np.full((K+1,B),INF);Pp=np.zeros((K+1,B),int)
 for j in range(B):Dp[1,j]=cost(0,j)
 for k in range(2,K+1):
  for j in range(k-1,B):
   v=[Dp[k-1,i-1]+cost(i,j) for i in range(k-1,j+1)];m=int(np.argmin(v));Dp[k,j]=v[m];Pp[k,j]=m+k-1
 cuts=[];j=B-1
 for k in range(K,1,-1):i=Pp[k,j];cuts.append(float(edges[i]));j=i-1
 return sorted(cuts)
def smooth_fill(q,mask,sigma):
 # normalised-convolution fill near the support, nearest fill beyond reach
 if not mask.any():return q.copy()
 _,ix=distance_transform_edt(~mask,return_indices=True);base=q[ix[0],ix[1]];m=np.float32(mask);num=cv2.GaussianBlur(np.float32(q)*m,(0,0),sigma);den=cv2.GaussianBlur(m,(0,0),sigma)
 return np.where(mask,q,np.where(den>1e-3,num/np.maximum(den,1e-6),base))
def fg_est(rgb,a):
 a=a[...,None];F=rgb.copy();B=rgb.copy()
 for r in [90,6]:
  ba=cv2.blur(a,(r,r))[...,None];bf=cv2.blur(F*a,(r,r))/(ba+1e-5);bb=cv2.blur(B*(1-a),(r,r))/(1-ba+1e-5);F=np.clip(bf+a*(rgb-a*bf-(1-a)*bb),0,1);B=bb
 return F.astype('float32')
def inpaint(rgb, hole, cubic=True):
 global _inpaint_cache,inpaint_cache_hits
 h,w=hole.shape
 scale=512/max(h,w);sw=max(1,round(w*scale));sh=max(1,round(h*scale))
 left=(512-sw)//2;top=(512-sh)//2
 pads=((top,512-sh-top),(left,512-sw-left))
 r=np.pad(cv2.resize(rgb,(sw,sh),interpolation=cv2.INTER_AREA),pads+((0,0),),mode='symmetric')
 m=np.pad(cv2.resize(hole.astype('uint8'),(sw,sh),interpolation=cv2.INTER_NEAREST),pads,mode='symmetric')
 # Adjacent depth bands occasionally create identical 512px model inputs.
 # Keep only the previous prediction for this job; never reuse across a
 # changed image/mask or cache the full-resolution composite.
 if _inpaint_cache is not None and np.array_equal(r,_inpaint_cache[0]) and np.array_equal(m,_inpaint_cache[1]):
  out=_inpaint_cache[2];inpaint_cache_hits+=1
 else:
  out=infer('inpaint',{'image':r.transpose(2,0,1)[None],'mask':m[None,None]},['output'])['output'][0].transpose(1,2,0)/255
  _inpaint_cache=(r,m,out)
 patched=cv2.resize(out[top:top+sh,left:left+sw],(w,h),interpolation=cv2.INTER_CUBIC if cubic else cv2.INTER_LINEAR)
 return np.where(hole[...,None],patched.clip(0,1),rgb).astype('float32')

def clean_labels(L,K,min_px):
 # merge tiny islands / pinholes of each "k and nearer" support into the surrounding layer
 kernel=np.ones((3,3),np.uint8)
 for k in range(K-1,0,-1):
  sup=(L>=k).astype('uint8');n,cc,st,_=cv2.connectedComponentsWithStats(sup,8)
  for c in range(1,n):
   if st[c,4]<min_px:
    x,y,w,h=st[c,:4]
    box=np.s_[max(0,y-1):y+h+1,max(0,x-1):x+w+1]
    labels=L[box];region=cc[box]==c
    ring=(cv2.dilate(region.astype('uint8'),kernel)>0)&~region
    labels[region]=int(np.median(labels[ring])) if ring.any() else k-1
  sup=(L>=k).astype('uint8');n,cc,st,_=cv2.connectedComponentsWithStats(1-sup,8)
  small=st[:,4]<min_px;small[0]=False
  L[small[cc]]=k
 return L
def build(name,rgb,d,prefix='p8'):
 t0=time.perf_counter();h,w=rgb.shape[:2];d=d.astype('float32');assert d.shape==(h,w)
 lo,hi=np.percentile(d,[1,99.5]);dn=np.clip((d-lo)/max(hi-lo,1e-6),0,1).astype('float32')
 g=max(2,round(RULES['guide_radius_frac']*max(h,w)));dn=np.clip(guided(rgb,dn,g,RULES['guide_eps']),0,1).astype('float32')
 dn=sharpen(dn,RULES['sharpen_windows'],RULES['jump'])
 # mixed edge pixels at an occlusion jump belong to the nearer surface (3D-photo convention),
 # so the farther layer never keeps a halo of foreground colour
 m=max(1,round(RULES['fg_expand_frac']*max(h,w)));near=cv2.dilate(dn,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*m+1,2*m+1)));dn=np.where(near-dn>RULES['jump'],near,dn).astype('float32')
 sample=dn.ravel()[::5];K=RULES['k_max'];cuts=None
 for k in range(RULES['k_min'],RULES['k_max']+1):
  c=jenks(sample,k)
  if max(np.diff([0]+c+[1]))<=RULES['max_class_width']:K=k;cuts=c;break
 if cuts is None:cuts=jenks(sample,K)
 # bound every layer's internal depth span: split any class still wider than max_class_width uniformly
 b=[0.]+cuts+[1.];cuts=[]
 for lo_,hi_ in zip(b[:-1],b[1:]):
  n=int(np.ceil((hi_-lo_)/RULES['max_class_width']-1e-9));cuts+= [lo_+(hi_-lo_)*i/n for i in range(1,n)]+([hi_] if hi_<1 else [])
 cuts=sorted(set(round(c,6) for c in cuts));K=len(cuts)+1
 L=np.digitize(dn,cuts).astype('int32');L=clean_labels(L,K,max(16,int(RULES['min_component_frac']*h*w)))
 bounds=[0.]+cuts+[1.];qmap=lambda x:RULES['q_far']+(RULES['q_near']-RULES['q_far'])*x
 e=max(3,round(RULES['hole_dilate_frac']*max(h,w))|1);ar=max(1,round(RULES['alpha_radius_frac']*max(h,w)));cell=w/(RULES['grid'][0]-1);sig=RULES['q_smooth_cells']*cell
 near_side=(dn-cv2.erode(dn,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(e,e))))>RULES['jump']  # foreground side of an occlusion edge
 near_band=cv2.dilate(near_side.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(e,e)))>0
 layers=[];info=[];C=None;rs=max(2,round(RULES['soft_radius_frac']*max(h,w)))
 soft_zone=cv2.dilate(near_band.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rs+1,2*rs+1)))>0
 for k in range(K):
  support=L>=k;own=L==k
  if k<K-1:
   # remove nearer content; on smooth slopes keep original colour up to cut+delta, at occlusion jumps remove a band
   hole=(L>k)&((dn>=bounds[k+1]+RULES['delta'])|near_band)
   col=inpaint(rgb,hole) if hole.any() else rgb.copy()
  else:hole=np.zeros_like(own);col=rgb.copy()
  if k==0:alpha=np.ones((h,w),'float32');F=col;C=col.copy()
  else:
   # alpha: depth ramp across a cut on smooth slopes; colour-guided soft matte at occlusion jumps (defocused edges)
   ramp=np.maximum(np.float32(support),np.clip((dn-bounds[k]+RULES['delta'])/RULES['delta'],0,1))
   soft=np.clip(guided(rgb,np.float32(support),rs,RULES['soft_eps']),0,1)
   alpha=np.where(soft_zone,soft,ramp).astype('float32')
   # smallest alpha that can reproduce the target over the lower composite with a valid colour
   diff=col-C;amin=np.where(diff>0,diff/np.maximum(1-C,1e-3),-diff/np.maximum(C,1e-3)).max(-1).clip(0,1);alpha=np.maximum(alpha,amin).astype('float32')
   # foreground colour from the compositing equation with the known lower composite C, so rest view == target
   a3=alpha[...,None];F=np.where(a3>.02,(col-(1-a3)*C)/np.maximum(a3,.02),col).clip(0,1).astype('float32');C=(a3*F+(1-a3)*C).astype('float32')
  keep=own|((L>k)&~hole)  # own pixels and just-above-cut pixels keep measured depth
  top=bounds[k+1]+RULES['delta'] if k<K-1 else 1.
  qk=qmap(np.clip(dn,bounds[k],top));qk=smooth_fill(qk,keep,2*sig);qk=cv2.GaussianBlur(np.float32(qk),(0,0),sig)
  if k==0:qk=np.minimum(qk,qmap(bounds[1]+RULES['delta']))
  tex=f'{prefix}-{name}-L{k}.png';Image.fromarray(np.uint8(np.dstack([F,alpha]).clip(0,1)*255+.5) if k else np.uint8(F.clip(0,1)*255+.5)).save(A/tex)
  layers.append({'texture':tex,'q':cv2.resize(np.float32(qk),tuple(RULES['grid']),interpolation=cv2.INTER_AREA).astype(np.float32)})
  info.append({'k':k,'band':[bounds[k],bounds[k+1]],'own_fraction':float(own.mean()),'support_fraction':float(support.mean()),'hole_fraction':float(hole.mean()),'q_range':[float(qk[keep].min()),float(qk[keep].max())] if keep.any() else None})
 cfg={'label':name,'w':w,'h':h,'fx':1.46,'fy':1.46*w/h,'pivot':[.5,.5,.75],'zoom':1.14,'variants':[{'id':'layered','title':'深度分层 + 逐层补洞','layers':layers}]}
 rec={'id':name,'K':K,'cuts':cuts,'seconds':round(time.perf_counter()-t0,2),'layers':info,'rules':RULES,'lama_calls':sum(1 for x in info if x['hole_fraction']>0)}
 return cfg,rec
