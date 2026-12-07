from dataclasses import dataclass, asdict
import numpy as np
from scipy import ndimage as ndi
from .metadata import Reject
from .analysis import lateral_columns
from .proximal import proximal_parameters, refine_arc, clean_proximal_mask, ArcError

@dataclass
class Geometry:
    kind: str
    width: float
    radius: float
    angle: float
    steer: float
    cx: float
    cy: float
    left: float
    right: float
    surface: float
    error: float
    source: str
    verified: bool=False
    reference_mismatch: bool=False

def largest(mask):
    labels,n=ndi.label(mask)
    if not n:
        raise Reject("EmptyImagingArea")
    counts=np.bincount(labels.ravel()); counts[0]=0
    return labels==counts.argmax()

def mask_from_pixels(im,dx,dy):
    # Infer exterior only. Fill interior holes, including possible dropout.
    # A missing complete edge can still bias inference; flag all such fits.
    mask=im>0
    # Remove thin disconnected screen text and links before filling the field.
    # Only the mask is changed, never the sampled intensity image.
    oy=max(1,int(round(.35/dy))); ox=max(1,int(round(.35/dx)))
    kernel=np.ones((2*oy+1,2*ox+1),bool)
    padded=np.pad(mask,((oy,oy),(ox,ox)),mode="edge")
    opened=ndi.binary_opening(padded,structure=kernel)[oy:-oy,ox:-ox]
    if opened.any():
        mask=opened
    ry=max(1,int(round(0.8/dy))); rx=max(1,int(round(0.8/dx)))
    mask=ndi.binary_closing(np.pad(mask,((ry,ry),(rx,rx)),mode="edge"),structure=np.ones((2*ry+1,2*rx+1)))[ry:-ry,rx:-rx]
    mask=ndi.binary_fill_holes(largest(mask))
    return mask

def robust_line(y,x,tol):
    keep=np.ones(len(y),bool)
    for _ in range(4):
        if keep.sum()<8:
            raise Reject("UnreliableSideFit")
        a,b=np.polyfit(y[keep],x[keep],1)
        residual=np.abs(x-(a*y+b))
        med=np.median(residual[keep])
        keep=residual<=max(tol,3*med)
    if keep.mean()<0.7:
        raise Reject("UnreliableSideFit")
    return float(a),float(b),float(np.median(residual[keep]))

def flat_surface(mask,dx,dy,left,right,cfg):
    # A shallow horizontal face must be observed over most of its width,
    # rather than inferred from the edge of a crop.
    mid=np.arange(max(0,int(np.ceil((left+.1*(right-left))/dx))),
                  min(mask.shape[1],int(np.floor((right-.1*(right-left))/dx))+1))
    top=np.array([np.flatnonzero(mask[:,x])[0]*dy for x in mid if mask[:,x].any()])
    if len(top)<5 or len(top)<.85*len(mid):
        raise Reject("UnreliableSurface")
    y0=float(np.median(top))
    error=float(np.quantile(abs(top-y0),.9))
    if error>cfg["geometry_fit_tolerance_mm"] or y0<dy:
        raise Reject("UnreliableSurface")
    return y0,error

def check_flat_edges(mask,dx,dy,y0,a,b,c,d,tol):
    # Verify that the extrapolated face endpoints agree with observed shallow
    # lateral margins. A good central line alone does not establish aperture.
    first=int(np.ceil((y0+.5)/dy))
    last=min(mask.shape[0],int(np.floor((y0+3.)/dy))+1)
    errors=[]
    for row in range(first,last):
        x=np.flatnonzero(mask[row])
        if len(x):
            y=row*dy
            errors.append(max(abs(x[0]*dx-(a*y+b)),abs(x[-1]*dx-(c*y+d))))
    if not errors or np.median(errors)>tol:
        raise Reject("UnreliableSurface")

def _fit_sides(mask,dx,dy,cfg,source="pixels",reference=None,zoom=None,expected=None):
    ys,xs=np.nonzero(mask)
    if len(xs)<100:
        raise Reject("EmptyImagingArea")
    ymin,ymax=ys.min(),ys.max()
    if (ymax-ymin)*dy<cfg["analysis_depth_mm"]:
        raise Reject("InsufficientDepth")
    rows=np.arange(ymin,ymax+1)
    widths=np.array([np.count_nonzero(mask[y]) for y in rows])
    # Estimate the face from columns within the shallow field. Do not use
    # distal boundaries: anatomy, shadows and display cropping distort them.
    shallow=mask[ymin:min(mask.shape[0],ymin+int(np.ceil(cfg["analysis_depth_mm"]/dy))+1)]
    cols=np.flatnonzero(shallow.any(axis=0))
    if len(cols)<8:
        raise Reject("UnreliableSurface")
    middle=cols[int(.3*len(cols)):max(int(.7*len(cols)),1)]
    top=ymin+np.argmax(shallow[:,middle],axis=0)
    start=float(np.median(top))*dy
    rows=rows[(rows*dy>=start+2)&(rows*dy<=start+cfg["analysis_depth_mm"])&(widths>0)]
    if len(rows)<8:
        raise Reject("UnreliableSideFit")
    lo=np.array([np.flatnonzero(mask[y])[0] for y in rows])*dx
    hi=np.array([np.flatnonzero(mask[y])[-1] for y in rows])*dx
    if source!="overlay":
        observed=(lo>0)&(hi<(mask.shape[1]-1)*dx)
        if observed.mean()<.7:
            raise Reject("UnreliableSideFit")
        rows,lo,hi=rows[observed],lo[observed],hi[observed]
    a,b,e1=robust_line(rows*dy,lo,cfg["geometry_fit_tolerance_mm"])
    c,d,e2=robust_line(rows*dy,hi,cfg["geometry_fit_tolerance_mm"])
    if max(e1,e2)>cfg["geometry_fit_tolerance_mm"]:
        raise Reject("UnreliableSideFit")
    # Parallel sides: rectangular or steered parallelogram.
    if abs(c-a)<0.06:
        slope=(a+c)/2
        # Use only the central shallow field, not the distal image width.
        left=a*start+b; right=c*start+d
        y0,error=flat_surface(mask,dx,dy,left,right,cfg)
        check_flat_edges(mask,dx,dy,y0,a,b,c,d,cfg["geometry_fit_tolerance_mm"])
        left=a*y0+b; right=c*y0+d
        if right-left<5:
            raise Reject("InvalidWidth")
        g=Geometry("linear",right-left,0.,0.,float(np.degrees(np.arctan(slope))),0.,0.,left,right,y0,error,source)
        centre=((left+right)/2,y0)
    else:
        if c-a<=0:
            raise Reject("UnsupportedConvergingGeometry")
        cy=(b-d)/(c-a); cx=a*cy+b
        t0,t1=np.arctan(a),np.arctan(c)
        angle=float(np.degrees(t1-t0))
        if not 10<=angle<=165 or cy>ymin*dy+cfg["geometry_fit_tolerance_mm"]:
            raise Reject("UnreliableSector")
        # A known phased array can have a finite flat face above its virtual
        # apex. Sample each ray from its intersection with that visible face.
        if expected=="sector":
            left=a*start+b; right=c*start+d
            y0,error=flat_surface(mask,dx,dy,left,right,cfg)
            check_flat_edges(mask,dx,dy,y0,a,b,c,d,cfg["geometry_fit_tolerance_mm"])
            if y0<cy:
                raise Reject("UnreliableSector")
            left=a*y0+b; right=c*y0+d
            mid=(t0+t1)/2
            g=Geometry("sector",right-left,y0-cy,angle,float(np.degrees(mid)),
                       cx,cy,float(t0),float(t1),y0,error,source+"_flat")
            centre=((left+right)/2,y0)
            if reference is not None:
                g.reference_mismatch=bool(np.linalg.norm(np.asarray(centre)-reference)>cfg["geometry_fit_tolerance_mm"])
            g.verified=reference is not None and not g.reference_mismatch and source=="overlay" and zoom is False
            return g
        # Estimate the inner radius using angular bins, not a bounding rectangle.
        near=(ys*dy<=start+cfg["analysis_depth_mm"])
        theta=np.arctan2(xs[near]*dx-cx,ys[near]*dy-cy)
        rad=np.hypot(xs[near]*dx-cx,ys[near]*dy-cy)
        q=np.linspace(t0+.15*(t1-t0),t1-.15*(t1-t0),24)
        half=(q[1]-q[0])/2
        vals=np.array([rad[abs(theta-t)<=half].min() if np.any(abs(theta-t)<=half) else np.nan for t in q])
        if np.isfinite(vals).sum()<20:
            raise Reject("UnreliableInnerArc")
        radius=float(np.nanmedian(vals))
        error=float(np.nanquantile(abs(vals-radius),.9))
        if error>cfg["geometry_fit_tolerance_mm"]:
            raise Reject("UnreliableInnerArc")
        # A phased-array apex is resolution limited; use zero radius only if
        # within a small pixel-scale tolerance of the fitted ray intersection.
        if radius<2*max(dx,dy):
            if cy<dy or abs(cy-ymin*dy)>cfg["geometry_fit_tolerance_mm"]:
                raise Reject("UnreliableSurface")
            radius=0.
        mid=(t0+t1)/2
        g=Geometry("sector" if radius==0 else "curved",radius*(t1-t0),radius,angle,float(np.degrees(mid)),cx,cy,float(t0),float(t1),radius,error,source)
        centre=(cx+radius*np.sin(mid),cy+radius*np.cos(mid))
    if reference is not None:
        g.reference_mismatch=bool(np.linalg.norm(np.asarray(centre)-reference)>cfg["geometry_fit_tolerance_mm"])
    if zoom:
        raise Reject("ExplicitZoom")
    # Reference and overlay improve confidence but cannot prove full lateral coverage.
    g.verified=reference is not None and not g.reference_mismatch and source=="overlay" and zoom is False
    return g

def fit(mask,dx,dy,cfg,source="pixels",reference=None,zoom=None,expected=None,im=None):
    if zoom:
        raise Reject("ExplicitZoom")
    # Curved models must not be accepted as rectangular fields. First
    # estimate the proximal arc directly, independent of the distal boundary.
    if expected not in ("linear","sector"):
        fit_mask=clean_proximal_mask(mask,dx,dy) if source=="pixels" else mask
        try:
            cx,cy,radius,left,right,error=proximal_parameters(fit_mask,dx,dy,cfg)
        except ArcError:
            if expected=="curved":
                raise Reject("UnreliableInnerArc")
            pass
        else:
            if source=="pixels" and im is not None:
                cx,cy,radius,left,right,error=refine_arc(im,fit_mask,dx,dy,cfg,cx,cy,radius,left,right,error)
            mid=(left+right)/2
            centre=(cx+radius*np.sin(mid),cy+radius*np.cos(mid))
            # The DICOM reference is an advisory calibration origin, not
            # necessarily the physical face centre. Keep independent surface checks.
            mismatch=reference is not None and bool(np.linalg.norm(np.asarray(centre)-reference)>cfg["geometry_fit_tolerance_mm"])
            return Geometry("curved",radius*(right-left),radius,float(np.degrees(right-left)),
                            float(np.degrees(mid)),cx,cy,left,right,radius,error,
                            source+"_proximal",False,mismatch)
    g=_fit_sides(mask,dx,dy,cfg,source,reference,zoom,expected)
    if expected and g.kind!=expected:
        raise Reject("ProbeGeometryMismatch")
    if g.kind=="curved":
        # A side-derived circle is not sufficient evidence of the complete face.
        raise Reject("UnreliableInnerArc")
    return g

def check_curved_surface(mask,g,dx,dy,cfg):
    # Independent proximal transition check. A cropped flat top can appear
    # to have a plausible radius when fitted from the distal sides.
    # No trimming of the fit to make a clipped or dark edge appear valid.
    ends=np.linspace(g.left,g.right,101)
    sx=g.cx+g.radius*np.sin(ends)
    sy=g.cy+g.radius*np.cos(ends)
    if np.any((sx<0)|(sx>(mask.shape[1]-1)*dx)|(sy<0)|(sy>(mask.shape[0]-1)*dy)):
        raise Reject("UnobservedCurvedSurface")
    theta=np.linspace(g.left+.02*(g.right-g.left),g.right-.02*(g.right-g.left),101)
    d=cfg["surface_transition_check_distance_mm"]
    if g.radius<=d:
        raise Reject("UnobservedCurvedSurface")
    radius=np.array([g.radius-d,g.radius+d])[:,None]
    xx=(g.cx+radius*np.sin(theta))/dx
    yy=(g.cy+radius*np.cos(theta))/dy
    inside=(xx>=0)&(xx<=mask.shape[1]-1)&(yy>=0)&(yy<=mask.shape[0]-1)
    values=ndi.map_coordinates(mask.astype(np.uint8),[yy,xx],order=0,mode="constant",cval=0).astype(bool)
    supported=inside.all(axis=0)&(~values[0])&values[1]
    if supported.mean()<cfg["minimum_curved_surface_support_fraction"]:
        raise Reject("UnobservedCurvedSurface")

def sample(im,mask,g,dx,dy,cfg):
    if g.kind=="curved":
        check_curved_surface(mask,g,dx,dy,cfg)
    depth=(np.arange(int(np.floor(cfg["analysis_depth_mm"]/cfg["axial_sample_spacing_mm"])))+.5)*cfg["axial_sample_spacing_mm"]
    columns=lateral_columns(cfg,g.kind,g.width)
    t=(np.arange(columns)+.5)/columns
    lateral=g.left+(g.right-g.left)*t
    if g.kind=="linear":
        slope=np.tan(np.radians(g.steer))
        # Physical distance along the steered beam.
        yy=g.surface+depth[:,None]/np.sqrt(1+slope*slope)+np.zeros_like(t)
        xx=lateral[None,:]+slope*(yy-g.surface)
    else:
        surface=(g.surface-g.cy)/np.cos(lateral) if g.kind=="sector" and g.source.endswith("_flat") else g.radius
        rr=surface+depth[:,None]
        xx=g.cx+rr*np.sin(lateral)[None,:]
        yy=g.cy+rr*np.cos(lateral)[None,:]
    coords=np.stack((yy/dy,xx/dx))
    # An explicit overlay describes the acquired field. A pixel-derived mask
    # only describes detected signal: dark anatomy and dropout must not be
    # treated as missing data inside the independently fitted aperture.
    support=mask if g.source.startswith("overlay") else np.ones_like(mask)
    coverage=ndi.map_coordinates(support.astype(np.float32),coords,order=1,mode="constant",cval=0)
    weighted=ndi.map_coordinates(np.where(support,im,0).astype(np.float32),coords,order=1,mode="constant",cval=0)
    # Normalise the nearly complete interpolation footprint, preserving
    # actual zero-valued pixels inside the field while removing exterior bias.
    z=np.full_like(weighted,np.nan)
    np.divide(weighted,coverage,out=z,where=coverage>=.999)
    # A global coverage percentage can conceal missing entire lateral strips
    # or an incorrectly curved superficial boundary. Check the central
    # aperture and proximal band separately before intensity normalisation.
    edge=int(np.ceil(columns*cfg["geometry_coverage_edge_exclusion_fraction"]))
    core=np.isfinite(z[:,edge:columns-edge])
    proximal=core[:max(1,int(np.ceil(2/cfg["axial_sample_spacing_mm"])))]
    if np.quantile(core.mean(axis=0),.05)<cfg["minimum_sampling_coverage_fraction"] or proximal.mean()<cfg["minimum_proximal_coverage_fraction"]:
        raise Reject("IncompleteSuperficialCoverage")
    if np.isfinite(z).mean()<cfg["minimum_sampling_coverage_fraction"]:
        raise Reject("IncompleteSuperficialCoverage")
    m=np.nanmedian(z)
    if not np.isfinite(m) or m<=0:
        raise Reject("ZeroMedian")
    return z/m,xx,yy
