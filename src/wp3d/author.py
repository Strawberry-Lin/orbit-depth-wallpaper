"""On-device scene author. The geometry and compositing recipes derive from the desktop P8 evaluation."""
import json, shutil, time
from pathlib import Path
from importlib.resources import read_binary
import io
import math
import numpy as np
import cv2
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt
from . import layered as LB
from . import subject_layers as SL
from .motion import select_geometry, core_cell_mask

rules=json.loads(read_binary(__package__, "policy.json"))
keys=list(rules["labels"])
TF=np.load(io.BytesIO(read_binary(__package__, "text.npy")))
def infer(role, inputs, outputs):
 shapes={}
 for name, value in inputs.items():
  shapes[name]=list(value.shape)
  if name!="num_tokens":np.ascontiguousarray(value,dtype="<f4").tofile(A/("input-"+name))
 dims=json.loads(str(bridge.infer(role,json.dumps(shapes),",".join(outputs))))
 return {k:np.fromfile(A/("output-"+k),dtype="<f4").reshape(dims[k]) for k in outputs}

# ---------- semantic (SigLIP vision q4, 4 views) ----------
def semantic(im):
 im=im.copy();im.thumbnail((1024,1024));w,h=im.size;side=min(w,h)
 boxes=[(0,round((h-side)*v),w,round((h-side)*v)+side) for v in [0,.5,1]] if h>w else [(round((w-side)*v),0,round((w-side)*v)+side,h) for v in [0,.5,1]]
 views=[ImageOps.pad(im,(max(w,h),max(w,h)),color=(127,127,127))]+[im.crop(b) for b in boxes]
 prep=lambda v:((np.float32(v.convert('RGB').resize((224,224),Image.Resampling.BICUBIC))/255-.5)/.5).transpose(2,0,1)
 f=infer('semantic',{'pixel_values':np.stack([prep(v) for v in views])},['pooler_output'])['pooler_output'];f/=np.linalg.norm(f,axis=1,keepdims=True);sc=(f@TF.T).mean(0);si=np.argsort(sc)[::-1]
 return {'label':keys[si[0]],'margin':float(sc[si[0]]-sc[si[1]]),'scores':{keys[j]:float(sc[j]) for j in si},'views':len(views),'calibrated_probability':False}
# ---------- faces (MediaPipe, full frame + 3 tiles) ----------
def biou(a,b):
 x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3]);i=max(0,x1-x0)*max(0,y1-y0);return i/max(1e-6,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
def faces():
 found=[]
 for points in json.loads(str(bridge.facePoints())):
  lm=np.asarray(points); box=np.r_[lm.min(0),lm.max(0)].clip(0,1).tolist()
  if not any(biou(box,f['box'])>.3 for f in found):found.append({'box':box,'landmarks':lm})
 return found
# ---------- cutout (BiRefNet_lite 1024, own wfp16 exports) ----------
MEAN=np.array([.485,.456,.406],'float32');STD=np.array([.229,.224,.225],'float32')
def cutout(im,kind,size):
 x=((np.float32(im.resize((1024,1024),Image.Resampling.BILINEAR))/255-MEAN)/STD).transpose(2,0,1)[None]
 y=infer(kind,{'input_image':x},['output_image'])['output_image'][0,0]
 y=np.clip(y,0,1) if kind=='cutout_person' else (1/(1+np.exp(-y)) if y.min()<-.01 or y.max()>1.01 else np.clip(y,0,1))
 return cv2.resize(np.float32(y),size)
# ---------- MoGe-2 ViT-S (metric points -> depth) ----------
def uv_grid(w,h):
 ar=w/h;sx=ar/(1+ar*ar)**.5;sy=1/(1+ar*ar)**.5
 u=np.linspace(-sx*(w-1)/w,sx*(w-1)/w,w);v=np.linspace(-sy*(h-1)/h,sy*(h-1)/h,h);return np.stack(np.meshgrid(u,v),-1)
def solve_shift(uv,xyz):
 xy=xyz[:,:2].astype('float64');z=xyz[:,2].astype('float64');uv=uv.astype('float64')
 def res(sh):
  p=xy/(z+sh)[:,None];f=(p*uv).sum()/np.square(p).sum();return (f*p-uv).ravel()
 sh=0.
 for _ in range(100):
  r=res(sh);e=1e-6*max(1.,abs(sh));J=(res(sh+e)-r)/e;jj=J@J
  if jj<1e-20:break
  step=-(J@r)/jj;lam=1.;c=r@r
  while lam>1e-6:
   if (res(sh+lam*step)**2).sum()<c:break
   lam*=.5
  sh+=lam*step
  if abs(lam*step)<1e-7*max(1.,abs(sh)):break
 return sh
def moge(im,size,tokens=1800):
 W,H=im.size;ar=W/H;bh=round((tokens/ar)**.5);bw=round((tokens*ar)**.5)
 feed={'image':(np.float32(im.resize((bw*14,bh*14),Image.Resampling.BILINEAR))/255).transpose(2,0,1)[None]}
 feed['num_tokens']=np.array(tokens,dtype='int64')
 out=infer('depth_subject',feed,['points','mask']);pts=out['points'][0];mask=out['mask'][0]>.5;h,w=pts.shape[:2]
 uv=uv_grid(w,h);iy=(np.arange(64)*h/64).astype(int);ix=(np.arange(64)*w/64).astype(int);ml=mask[iy][:,ix]
 if not ml.any():return np.zeros(size[::-1],'float32'),np.zeros(size[::-1],bool)
 sh=solve_shift(uv[iy][:,ix][ml],pts[iy][:,ix][ml]);d=pts[...,2]+sh;valid=mask&(d>0)
 if not valid.any():return np.zeros(size[::-1],'float32'),np.zeros(size[::-1],bool)
 d=cv2.resize(np.where(valid,d,float(d[valid].max())).astype('float32'),size,interpolation=cv2.INTER_LINEAR);valid=cv2.resize(valid.astype('uint8'),size,interpolation=cv2.INTER_NEAREST)>0
 q=np.zeros_like(d)
 if valid.any():
  q[valid]=1/d[valid];lo,hi=np.quantile(q[valid],[.02,.98]);q=np.clip((q-lo)/max(float(hi-lo),1e-6),0,1);q[~valid]=0
 return q.astype('float32'),valid
# ---------- Depth Anything V2 Small (layered) ----------
def dav2(rgb,short=770):
 h,w=rgb.shape[:2];sc=short/min(h,w);H=int(round(h*sc/14))*14;W=int(round(w*sc/14))*14
 x=((cv2.resize(rgb,(W,H),interpolation=cv2.INTER_CUBIC)-MEAN)/STD).transpose(2,0,1)[None].astype('float32')
 pred=infer('depth_layered',{'pixel_values':x},['predicted_depth'])['predicted_depth'][0];lo,hi=np.quantile(pred,[.02,.98])
 return cv2.resize(np.clip((pred-lo)/max(float(hi-lo),1e-6),0,1),(w,h),interpolation=cv2.INTER_CUBIC).clip(0,1).astype('float32')
# ---------- asset helpers (same as scripts/phase5_assets.py) ----------
def field(q):return cv2.resize(np.float32(q),tuple(LB.RULES['grid'])).astype(np.float32)
def fill(q,mask):
 if not mask.any():return q.copy()
 _,ix=distance_transform_edt(~mask,return_indices=True);return q[ix[0],ix[1]]
def save(arr,name):Image.fromarray(np.uint8(np.clip(arr,0,1)*255+.5)).save(A/name)
def inpaint_subject(rgb,a):
 h,w=a.shape;k=max(3,round(h*25/1024)|1);hole=cv2.dilate((a>.02).astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))>0
 return LB.inpaint(rgb,hole,cubic=False)
# ---------- router ----------
def route(sem,fc,st):
 label=sem['label'];reason=[];warnings=[]
 if sem['margin']<rules['semantic_margin_warning']:warnings.append('语义类别接近，不能当作确定判断')
 if fc and label in ['portrait','person']:choice='subject_edge';reason.append('照片人物语义与人脸关键点同时成立')
 elif label in ['portrait','person','anime','animal']:choice='subject_edge';reason.append('检测到主体类内容；不依赖真人脸部重建')
 elif label in ['flower','vegetation']:
  if st['fractional_score_fraction']>=rules['layered_fractional_min'] and not st['separated_matte']:choice='layered';reason.append('花枝或植被的边界和深度交错，采用深度分层与逐层补洞')
  else:choice='regional_depth';reason.append('花卉或植被主体边界清楚，优先分割主体并保留区域内深度')
 elif label=='thin_pattern':choice='thin_layers';reason.append('细线或冰晶图案，优先保持图案整体稳定')
 elif label in ['landscape','architecture']:choice='continuous_depth';reason.append('场景类内容，先尝试连续深度')
 elif label=='graphic':choice='conservative';reason.append('平面图案，缺少可靠的空间主体')
 else:choice='layered';reason.append('未归入特定类别，按深度分层处理，运动检查不通过时回退')
 if choice in ['subject_edge','regional_depth','thin_layers'] and not rules['subject_area_min']<=st['foreground_fraction']<=rules['subject_area_max']:
  if choice=='regional_depth':warnings.append('分割主体面积不在可靠范围，改用深度分层');choice='layered'
  elif st['foreground_fraction']>rules['subject_area_max']:warnings.append('主体几乎占满画面，没有可分离的背景，改用整幅连续深度');choice='continuous_depth'
  else:warnings.append('主体过小，按场景处理');choice='continuous_depth'
 if choice=='continuous_depth' and st['valid_depth_fraction']<rules['depth_valid_min']:warnings.append('画面包含大面积天空或无限远区域，连续网格不可靠，改用深度分层');choice='layered'
 if choice=='continuous_depth' and st['depth_jump_fraction']>rules['occlusion_gradient_fraction']:warnings.append('深度断层密集，连续网格风险较高，改用深度分层');choice='layered'
 return choice,reason,warnings
TITLES={'subject_edge':'主体边界深度隔离','regional_depth':'分割主体 + 区域内深度','thin_layers':'细线图案分层'}

def separated_matte(alpha, depth, valid):
 # Compare confident depth samples on both sides. Sky has unknown depth, and
 # must not by itself count as evidence of a far surface.
 foreground = alpha > .95
 background = alpha < .05
 near = foreground & valid
 far = background & valid
 if near.mean() < .03 or far.mean() < .03 or near.sum() < .85 * foreground.sum():
  return False
 return np.quantile(depth[near], .10) - np.quantile(depth[far], .90) > .20

def process():
 name='scene';T={};t=time.perf_counter();src=Image.open(A/'input.png').convert('RGB')
 im=src.copy();im.thumbnail((1024,1024),Image.Resampling.LANCZOS);rgb=np.float32(im)/255;h,w=rgb.shape[:2]
 sem=semantic(src);T['semantic']=time.perf_counter()-t;t=time.perf_counter()
 fc=faces();T['faces']=time.perf_counter()-t;t=time.perf_counter()
 raw_label=sem['label']
 # A material face and a close photo-person score can resolve ambiguous crops.
 credible=[f for f in fc if (f['box'][2]-f['box'][0])*(f['box'][3]-f['box'][1])>=.006]
 if credible and raw_label=='other' and sem['scores']['other']-max(sem['scores']['person'],sem['scores']['portrait'])<rules['semantic_margin_warning']:
  sem['label']='person'
 kind='cutout_person' if sem['label'] in ['portrait','person'] else 'cutout_general'
 uses_matte=sem['label'] in ('portrait','person','anime','animal','flower','vegetation','thin_pattern')
 a=cutout(src,kind,(w,h)) if uses_matte else np.zeros((h,w),'float32')
 T['cutout']=time.perf_counter()-t;t=time.perf_counter()
 if uses_matte or sem['label'] in ('landscape','architecture'):
  q0,valid=moge(src,(w,h))
 else:
  q0=np.zeros((h,w),'float32');valid=np.zeros((h,w),bool)
 T['depth_subject']=time.perf_counter()-t
 small=cv2.resize(q0,(129,229));jump=np.maximum(abs(small-np.roll(small,1,0)),abs(small-np.roll(small,1,1)))
 count,components,cst,_=cv2.connectedComponentsWithStats((a>.02).astype('uint8'),8)
 st={'foreground_fraction':float((a>.5).mean()),'fractional_score_fraction':float(((a>.05)&(a<.95)).mean()),'support_regions':int(sum(s[4]>=w*h*rules['segmentation']['minimum_region_fraction'] for s in cst[1:])),'valid_depth_fraction':float(valid.mean()),'depth_jump_fraction':float((jump>.10).mean())}
 st['separated_matte']=sem['label'] in ('flower','vegetation') and separated_matte(a,q0,valid)
 choice,reason,warnings=route(sem,fc,st);origin=f'p8-{name}-original.png';save(rgb,origin)
 fallback={'id':'fallback','title':'保守整体视差','layers':[{'texture':origin,'q':field(np.full((h,w),.35))}]}
 fx=1.46;cfg={'label':name,'w':w,'h':h,'fx':fx,'fy':fx*w/h,'pivot':[.5,.5,.75],'variants':[]};q=fill(q0,valid);candidate=None
 subject_plan=None;subject_record=None;layer_depth=None
 if fc and sem['label'] in ['portrait','person']:
  face=max(fc,key=lambda f:(f['box'][2]-f['box'][0])*(f['box'][3]-f['box'][1]))
  center=np.median(face['landmarks'],axis=0).clip(0,1)
  if a[min(h-1,round(center[1]*(h-1))),min(w-1,round(center[0]*(w-1)))]>.5:
   cfg['faceBox']=face['box'];cfg['pivot'][:2]=center.tolist()
 t=time.perf_counter()
 if choice in ['subject_edge','regional_depth','thin_layers']:
  k=max(3,round(h*rules['segmentation']['core_erode_fraction_of_long_side'])|1);E=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
  # depth next to the model's invalid (sky / infinite) region is a mix of near and far, so the core keeps the same margin from it
  vcore=cv2.erode(valid.astype('uint8'),E)>0 if rules['segmentation'].get('core_valid_erode') else valid
  core=(cv2.erode((a>.995).astype('uint8'),E)>0)&vcore
  if core.sum()<16:core=(a>.95)&valid
  if not core.any():
   if choice=='regional_depth':warnings.append('缺少可靠内部深度核心，改用深度分层');choice='layered'
   else:warnings.append('缺少可靠内部深度核心，采用保守视差');choice='conservative'
  else:
   f=float(np.median(q0[core]));b=float(np.median(q0[(a<.02)&valid])) if ((a<.02)&valid).any() else .1
   if 'faceBox' in cfg:
    head=np.zeros((h,w),'uint8')
    cv2.fillConvexPoly(head,cv2.convexHull(np.int32(face['landmarks']*[w,h])),1)
    inside=(head>0)&core
    if inside.any():f=float(np.median(q0[inside]))
   elif choice=='subject_edge':
    yy,xx=np.nonzero(core);cfg['pivot'][:2]=[float(np.median(xx)/w),float(np.median(yy)/h)]
   if choice=='subject_edge':
    if f-b<.1:qq=np.clip(.75+(q-f)*.6,.25,1.2);warnings.append('模型前后顺序不足，显式采用主体在前的先验')
    else:qq=np.clip(.15+(q-b)*.6/(f-b),.08,1.2)
    qq=fill(qq,core)
   elif choice=='thin_layers':qq=np.full_like(q,.75)
   else:
    qq=np.clip(.15+(q-b)*.6/max(f-b,.1),.08,1.2);regional=fill(qq,core);kept=[i for i in range(1,count) if cst[i,4]>=w*h*rules['segmentation']['minimum_region_fraction']];seed=np.isin(components,kept);_,ix=distance_transform_edt(~seed,return_indices=True);lab=components[ix[0],ix[1]]
    for c in kept:
     region=lab==c;inside=core&region
     if not inside.any():inside=region&valid&(a>=min(.5,float(a[region].max())*.9))
     if inside.any():filled=fill(qq,inside);regional[region]=filled[region]
    qq=regional
   fg=f'p8-{name}-fg.png';bg=f'p8-{name}-bg.png'
   candidate={'id':'candidate','title':TITLES[choice],'layers':[{'texture':bg,'q':field(np.full((h,w),.15))},{'texture':fg,'q':field(qq)}]}
   if choice=='regional_depth' and st['separated_matte'] and st['fractional_score_fraction']>=rules['layered_fractional_min']:
    # Depth beside a fine twig can belong to the building behind it. Keep its RGB
    # and alpha at full resolution, and limit mesh slopes using only interior depths.
    far_depth=fill(q0,a<.02)
    candidate['layers'][0]['q']=cv2.GaussianBlur(field(.12+.20*far_depth),(0,0),2.0)
    low,high=np.quantile(qq[core],[.05,.95])
    candidate['layers'][1]['q']=cv2.GaussianBlur(field(np.clip(qq,low,high)),(0,0),1.5)
   # Reject only folds already inside an opaque core; the exact post-composite
   # visibility check remains below. This does not select a cheaper geometry.
   cfg['variants']=[candidate]
   rows,cols=candidate['layers'][0]['q'].shape
   certain=[np.ones((rows-1,cols-1),bool),core_cell_mask(a,cols,rows)]
   rejected=select_geometry(cfg,A,choice,.80,cell_masks=certain) is None
   st['preflight_rejected']=rejected
   if rejected:
    candidate=None
    if choice=='regional_depth':choice='layered'
   else:
    if choice=='regional_depth' and st['separated_matte'] and not credible:
     td=time.perf_counter();layer_depth=dav2(rgb);subject_plan=SL.prepare(a,layer_depth);T['depth_subject_layers']=time.perf_counter()-td
    F=LB.fg_est(rgb,a);B=inpaint_subject(rgb,a)
    if rules['segmentation'].get('foreground_from_composite'):
     # Preserve the same final alpha and colour equation as the baseline.
     sup=a>.02;diff=rgb-B;amin=np.where(diff>0,diff/np.maximum(1-B,1e-3),-diff/np.maximum(B,1e-3)).max(-1).clip(0,1)
     raised=sup&(amin>a+1e-3);st['alpha_raised_fraction']=float(raised.mean())
     a=np.where(sup,np.maximum(a,amin),a).astype('float32');a3=a[...,None]
     F=np.where(a3>.02,(rgb-(1-a3)*B)/np.maximum(a3,.02),F).clip(0,1).astype('float32')
    save(np.dstack([F,a]),fg);save(B,bg)
 elif choice=='continuous_depth':candidate={'id':'candidate','title':'场景连续深度','layers':[{'texture':origin,'q':field(.22+.5*q)}]}
 T['subject_assets']=time.perf_counter()-t
 gain=0.80
 geometry=None
 if candidate is not None:
  cfg['variants']=[candidate]
  geometry=select_geometry(cfg,A,choice,gain)
  if choice=='regional_depth' and geometry is not None and subject_plan is not None:
   ts=time.perf_counter();refined=SL.build(subject_plan,rgb,candidate,geometry,cfg,A,gain)
   T['subject_layers']=time.perf_counter()-ts
   if refined is not None:
    candidate,geometry,subject_record=refined;cfg['variants']=[candidate];choice='matte_depth_surface'
 if choice=='layered' or (choice=='regional_depth' and geometry is None):
  t=time.perf_counter()
  cfg,record=LB.build(name,rgb,layer_depth if layer_depth is not None else dav2(rgb))
  T['layered_assets']=time.perf_counter()-t
  choice='layered'
  if len(cfg['variants'][0]['layers'])<=12:
   geometry=select_geometry(cfg,A,choice,gain)
 if geometry is None:
  choice='conservative'
  warnings.append('缺少可靠分层或运动检查未通过')
  cfg={'w':w,'h':h,'fx':fx,'fy':fx*w/h,'pivot':[.5,.5,.75],'variants':[fallback]}
  geometry=select_geometry(cfg,A,choice,gain)
  if geometry is None:raise ValueError("运动范围无法覆盖画面")
 layers=cfg['variants'][0]['layers']
 fields,zoom,contrast=geometry
 out=A.parent
 # The lock-screen reader caps decoded pixels across all layers. Adjust texture size
 # after validation, preserving the shared normalized depth grid and camera.
 texture_scale=min(1., math.sqrt(12_000_000/(w*h*(len(layers)+2))))
 size=(max(2,int(w*texture_scale)), max(2,int(h*texture_scale)))
 def save_texture(src,dst):
  if size==(w,h):
   shutil.copyfile(src,dst)
  else:
   with Image.open(src) as image:image.resize(size,Image.Resampling.LANCZOS).save(dst)
 near=Image.new('RGBA',size)
 split=1 if choice=='matte_depth_surface' else (len(layers)+1)//2
 for i,layer in enumerate(layers):
  target=out/f'layer{i}.png'
  save_texture(A/layer['texture'],target)
  if i>=split:
   with Image.open(target) as texture:near.alpha_composite(texture.convert('RGBA'))
 near.save(out/'clock.png')
 save_texture(A/origin,out/'source.png')
 w,h=size
 np.stack(fields).astype('<f4').tofile(out/'orbit.f32')
 report=dict(generator='wp3d-android-v2.3' if subject_record else 'wp3d-android-v2.1',route=choice,title={**TITLES,'matte_depth_surface':'精细主体连续景深','layered':'遮挡分层','continuous_depth':'连续深度','conservative':'保守整体视差'}.get(choice,choice),semantic=raw_label,resolved=sem['label'],faceCount=len(fc),faceAnchor='faceBox' in cfg,pivot=cfg['pivot'],gain=gain,zoom=zoom,depthContrast=contrast,count=len(layers),split=split,width=w,height=h,coverage=float(np.asarray(near)[...,3].mean()/255),warnings=warnings,stageSeconds={k:round(v,2) for k,v in T.items()})
 if subject_record:report['subjectLayering']=subject_record
 return report

def generate(directory,runtime):
 global A,bridge
 A=LB.A=Path(directory);bridge=runtime;LB.infer=infer
 try:
  cv2.setNumThreads(2)
  LB.reset_inpaint_cache()
  report=process();report['reusedInpaintPredictions']=LB.inpaint_cache_hits
  return json.dumps(report,ensure_ascii=False,allow_nan=False)
 finally:
  LB.reset_inpaint_cache()
  bridge=None
