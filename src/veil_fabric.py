"""Matte woven veil on Lily's own Alpha1 atlas. UV cutouts are unchanged."""
import cv2
import numpy as np
from PIL import Image

PARAMS = dict(fabric="matte", seed=771870909, smoothness=[13, 29],
              threadPitch=[4.85, 5.65], foldContrast=.73, lift=[5., 5., 9.],
              highlightGuard=14, normalRelief=3.6, seamPad=20)

def islands(model, size):
    """Separate the shared hem, skirt and sash islands using PMX skin weights."""
    mat=model.materials[29]
    tri=model.tri[mat.start:mat.start+mat.count]
    ids=model.bone_ids[np.arange(len(model.pos)), np.argmax(model.weights,1)]
    if mat.name!='MI_Alpha1' or model.bones[35].name!='頭' or size!=(2048,2048):
        raise ValueError("Review Lily Alpha1 material and UV scale")
    selected=((ids[tri]>=771)&(ids[tri]<=944))|(ids[tri]==35)
    if np.any(selected.any(1)!=selected.all(1)):
        raise ValueError("Mixed garment island on Lily Alpha1")
    def raster(triangles):
        mask=np.zeros(size[::-1],np.uint8)
        for face in np.rint(model.uv[triangles]*size).astype(np.int32):
            cv2.fillConvexPoly(mask,face,255)
        return mask
    use=selected.all(1)
    veil,other=raster(tri[use]),raster(tri[~use])
    margin=cv2.distanceTransform(255-other,cv2.DIST_L2,5)[veil>0].min()
    if margin<2*PARAMS['seamPad'] or min(veil.sum(),other.sum())==0:
        raise ValueError("Review overlap between skirt and veil")
    return veil,other

def _yarn(shape):
    # A warp passes alternately above and below its neighbour. Slight spacing
    # variation keeps mipmaps free of regular bright and dark diagonal ripples.
    h,w=shape
    rng=np.random.default_rng(PARAMS['seed'])
    def noise(rows,cols):
        field=rng.standard_normal((rows,cols),dtype=np.float32)
        return cv2.resize(field,(w,h),interpolation=cv2.INTER_CUBIC)
    y,x=np.mgrid[:h,:w].astype(np.float32)
    a,b=PARAMS['threadPitch']
    u=(x+.063*y+1.3*noise(15,15)+.21*noise(44,233))/a
    v=(y-.063*x+1.1*noise(17,16)+.19*noise(198,47))/b
    over=.5+.43*np.cos(np.pi*u)*np.cos(np.pi*v)
    rib=over*np.cos(2*np.pi*u)+(1-over)*np.cos(2*np.pi*v)
    nap=.46*noise(51,302)+.26*noise(257,32)+.21*noise(72,97)
    return rib+.3*nap,nap

def _blur(x,radius):
    # Downsample broad kernels on the same texel centres.
    h,w=x.shape[:2]
    factor=max(1,int(radius/5))
    if factor==1:return cv2.GaussianBlur(x,(0,0),radius)
    reduced=cv2.resize(x,(w//factor,h//factor),interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(reduced,(0,0),radius/factor),
                      (w,h),interpolation=cv2.INTER_LINEAR)

def _image(a):
    return Image.fromarray(np.rint(a).clip(0,255).astype(np.uint8))

def dress(model,source,packed):
    """Retain isolated stars and lace. Feather changes only into empty UV gutters."""
    veil,other=islands(model,source.size)
    pad=PARAMS['seamPad']
    blend=np.clip((pad-cv2.distanceTransform(255-veil,cv2.DIST_L2,5))/5.,0.,1.)
    assert not blend[other!=0].any()
    rgb=np.asarray(source.convert('RGB'),np.float32)
    y=np.asarray(source.convert('L'),np.float32)
    rib,nap=_yarn(y.shape)
    # Suppress large painted satin highlights, not the colour ramp itself.
    # The high-frequency mask protects embroidered stars and pale scallops.
    base=_blur(y,3.)
    detail=np.abs(y-base)
    protected=np.clip((detail-2.)/PARAMS['highlightGuard'],0.,1.)
    dark=np.clip((99.-y)/90.,0.,1.)**1.3
    stripe=np.clip(base-_blur(y,26.),-21.,32.)
    thread=1.85*rib+1.25*nap
    delta=(PARAMS['foldContrast']-1.)*stripe + thread
    colour=delta[...,None]+dark[...,None]*np.asarray(PARAMS['lift'],np.float32)
    dye=rgb+colour*(blend*(1-protected))[...,None]
    # XY follows the physical thread relief and a small broad-fold component.
    # Keep ink and the bright motifs from being embossed like hard piping.
    dy,dx=np.gradient(rib)
    gy,gx=np.gradient(_blur(y,6.))
    r=PARAMS['normalRelief']
    b0,b1=PARAMS['smoothness']
    control=np.stack([128.-r*dx-np.clip(gx,-2.,2.),
                      128.+r*dy+np.clip(gy,-2.,2.),
                      b0+(b1-b0)*np.clip(.25+.36*y/255.+.32*protected+.08*nap,0,1)],2)
    old=np.asarray(packed,np.float32)
    return _image(dye),_image(old+blend[...,None]*(control-old))

