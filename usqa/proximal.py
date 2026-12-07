import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

class ArcError(Exception):
    pass

def clean_proximal_mask(mask,dx,dy):
    """Remove narrow attached annotations for geometry fitting only."""
    radius=1.5
    ry,rx=int(np.ceil(radius/dy)),int(np.ceil(radius/dx))
    y,x=np.ogrid[-ry:ry+1,-rx:rx+1]
    disk=(x*dx)**2+(y*dy)**2<=radius**2
    padded=np.pad(mask,((ry,ry),(rx,rx)),mode="edge")
    opened=ndi.binary_opening(padded,structure=disk)[ry:-ry,rx:-rx]
    labels,n=ndi.label(opened)
    if not n:
        return mask
    counts=np.bincount(labels.ravel()); counts[0]=0
    largest=labels==counts.argmax()
    return largest if largest.sum()>=.9*mask.sum() else mask

def continuous_inliers(inlier,p,gap):
    """Keep the longest connected arc, allowing short pixel-scale gaps."""
    idx=np.flatnonzero(inlier)
    if not len(idx):
        return inlier
    runs=np.split(idx,np.flatnonzero(np.diff(p[idx,0])>gap)+1)
    result=np.zeros_like(inlier)
    result[max(runs,key=len)]=True
    return result

def proximal_parameters(mask,dx,dy,cfg):
    """Fit the proximal arc, then measure the superficial angular aperture."""
    h,w=mask.shape
    cols=np.flatnonzero(mask.any(axis=0))
    if len(cols)<24:
        raise ArcError('insufficient contour')
    top=np.argmax(mask[:,cols],axis=0)
    keep=(top>0)&(cols>0)&(cols<w-1)
    p=np.column_stack((cols[keep]*dx,top[keep]*dy))
    if len(p)<24:
        raise ArcError('missing proximal contour')
    p=p[np.linspace(0,len(p)-1,min(240,len(p)),dtype=int)]
    gap=max(2.,3*np.median(np.diff(p[:,0])))
    tol=cfg['surface_fit_tolerance_mm']
    rng=np.random.default_rng(0)
    best=None
    for _ in range(192):
        a,b,c=p[rng.choice(len(p),3,replace=False)]
        mat=2*np.stack((b-a,c-a))
        try:
            centre=np.linalg.solve(mat,np.array([np.dot(b,b)-np.dot(a,a),np.dot(c,c)-np.dot(a,a)]))
        except np.linalg.LinAlgError:
            continue
        radius=np.linalg.norm(a-centre)
        if not np.isfinite(radius) or not 2*max(dx,dy)<radius<2*max(h*dy,w*dx):
            continue
        residual=abs(np.linalg.norm(p-centre,axis=1)-radius)
        inlier=(residual<=tol)&(p[:,1]>centre[1])
        if inlier.sum()<12:
            continue
        inlier=continuous_inliers(inlier,p,gap)
        if inlier.sum()<12:
            continue
        ang=np.arctan2(p[inlier,0]-centre[0],p[inlier,1]-centre[1])
        if np.ptp(ang)<np.radians(20):
            continue
        score=(inlier.sum(),-float(np.median(residual[inlier])))
        if best is None or score>best[0]:
            best=(score,inlier,centre,radius)
    if best is None:
        raise ArcError('no proximal circle')
    _,keep,c,r=best
    q=least_squares(lambda q: np.linalg.norm(p[keep]-q[:2],axis=1)-q[2], [*c,r],loss='soft_l1',f_scale=tol/2).x
    cx,cy,rad=map(float,q)
    if not 2*max(dx,dy)<rad<2*max(h*dy,w*dx):
        raise ArcError('invalid proximal radius')
    mid=float(np.median(np.arctan2(p[keep,0]-cx,p[keep,1]-cy)))
    return measure_arc(mask,dx,dy,cfg,cx,cy,rad,mid)

def measure_arc(mask,dx,dy,cfg,cx,cy,rad,mid_angle):
    """Observe superficial angular edges and proximal transition."""
    h,w=mask.shape
    tol=cfg['surface_fit_tolerance_mm']
    theta=np.radians(np.arange(-110,110.01,.5))
    step=min(dx,dy)/2
    offsets=np.arange(-max(2*tol,2*max(dx,dy)),max(8.,2*tol)+step,step)
    if len(offsets)>2000:
        raise ArcError('excessive grid')
    rr=rad+offsets[:,None]
    xx=(cx+rr*np.sin(theta))/dx; yy=(cy+rr*np.cos(theta))/dy
    inside=(xx>=0)&(xx<=w-1)&(yy>=0)&(yy<=h-1)
    hits=ndi.map_coordinates(mask.astype(np.uint8),[yy,xx],order=0,mode='constant',cval=0).astype(bool)
    mid=int(np.argmin(abs(theta-mid_angle)))
    edges=[]
    for depth in (2.,4.,6.):
        j=int(np.argmin(abs(offsets-depth)))
        if not hits[j,mid]:
            raise ArcError('missing central ray')
        l=r=mid
        while l>0 and hits[j,l-1]: l-=1
        while r<len(theta)-1 and hits[j,r+1]: r+=1
        if l==0 or r==len(theta)-1 or not (inside[j,l-1] and inside[j,r+1]):
            raise ArcError('clipped lateral aperture')
        edges.append((theta[l]-.5*np.radians(.5),theta[r]+.5*np.radians(.5)))
    edges=np.asarray(edges)
    if np.max(np.ptp(edges,axis=0))>np.radians(cfg['aperture_angle_tolerance_deg']):
        raise ArcError('inconsistent shallow angular edges')
    left,right=np.median(edges,axis=0)
    if not np.radians(15)<=right-left<=np.radians(210):
        raise ArcError('invalid sector angle')
    central=(theta>=left+.05*(right-left))&(theta<=right-.05*(right-left))
    idx=np.flatnonzero(central)
    first=np.argmax(hits[:,idx],axis=0)
    if not np.all(hits[:,idx].any(axis=0)) or np.any(first==0):
        raise ArcError('proximal arc not observed')
    # Need a genuine transition from background, not simply crop boundary.
    before=np.maximum(0,first-1)
    if np.mean(inside[before,idx])<.98:
        raise ArcError('clipped proximal surface')
    error=float(np.quantile(abs(offsets[first]),.9))
    if error>tol:
        raise ArcError('proximal residual too large')
    return cx,cy,rad,float(left),float(right),error

def refine_arc(im,mask,dx,dy,cfg,cx,cy,rad,left,right,error):
    """Refine a mask-derived circle using the original pixel transition."""
    raw=(im>0).astype(np.uint8)
    h,w=raw.shape
    tol=cfg["surface_fit_tolerance_mm"]
    step=min(dx,dy)/3
    span=2*tol
    window=max(2,int(np.ceil(.6/step)))
    offsets=np.arange(-span-window*step,span+(window+1)*step,step)
    theta=np.linspace(left+.05*(right-left),right-.05*(right-left),121)
    rr=rad+offsets[:,None]
    xx=(cx+rr*np.sin(theta))/dx
    yy=(cy+rr*np.cos(theta))/dy
    inside=(xx>=0)&(xx<=w-1)&(yy>=0)&(yy<=h-1)
    hits=ndi.map_coordinates(raw,[yy,xx],order=0,mode="constant",cval=0)
    # Suppress isolated signal and text with a local angular majority.
    hits=ndi.median_filter(hits,size=(1,3),mode="nearest")
    j=np.arange(window,len(offsets)-window+1)
    off=offsets[j]-step/2
    counts=np.vstack((np.zeros(len(theta)),np.cumsum(hits,axis=0)))
    outside=np.vstack((np.zeros(len(theta)),np.cumsum(~inside,axis=0)))
    before=(counts[j]-counts[j-window])/window
    after=(counts[j+window]-counts[j])/window
    valid=(before<=.25)&(after>=.75)&(outside[j+window]==outside[j-window])
    distance=np.where(valid&(abs(off[:,None])<=span),abs(off[:,None]),np.inf)
    best=np.argmin(distance,axis=0)
    found=np.isfinite(distance.min(axis=0))
    # Require broad, observed transition support, not a few bright points.
    if found.mean()>=.8:
        ang,off=theta[found],off[best[found]]
        if np.ptp(ang)>=.8*np.ptp(theta):
            r=rad+off
            pts=np.column_stack((cx+r*np.sin(ang),cy+r*np.cos(ang)))
            q=least_squares(lambda q:np.linalg.norm(pts-q[:2],axis=1)-q[2],
                            [cx,cy,rad],loss="soft_l1",f_scale=max(step,.15)).x
            new_error=np.median(abs(np.linalg.norm(pts-q[:2],axis=1)-q[2]))
            old_error=np.median(abs(off))
            # Limit displacement of the actual visible curve, not the
            # poorly conditioned circle centre, and keep existing checks.
            test=np.column_stack((cx+rad*np.sin(theta),cy+rad*np.cos(theta)))
            shift=np.max(abs(np.linalg.norm(test-q[:2],axis=1)-q[2]))
            if q[2]>2*max(dx,dy) and new_error<old_error and shift<=span:
                mid=float(np.median(np.arctan2(pts[:,0]-q[0],pts[:,1]-q[1])))
                try:
                    cx,cy,rad,left,right,error=measure_arc(
                        mask,dx,dy,cfg,*map(float,q),mid)
                except ArcError:
                    pass
    return cx,cy,rad,left,right,error
