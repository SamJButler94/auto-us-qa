import warnings
import numpy as np
from scipy.ndimage import gaussian_filter1d

def statistics(stack,shape,budget_mb):
    n=stack.shape[0]
    out=np.full(stack.shape[1],np.nan,dtype=np.float32)
    # Pixel blocks bound memory including temporary median arrays.
    block=max(1,int(budget_mb*1024**2/(max(n,1)*32)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        for start in range(0,stack.shape[1],block):
            stop=min(start+block,stack.shape[1])
            a=np.asarray(stack[:,start:stop])
            count=np.isfinite(a).sum(axis=0)
            keep=count>=min(n,max(2,int(np.ceil(.9*n))))
            out[start:stop]=np.where(keep,np.nanmedian(a,axis=0),np.nan)
    return out.reshape(shape)

def trace_surface_loss(bands,gap_bands=1,threshold_pct=1.,onset_rows=None,min_width=1):
    """Trace signed loss at fixed lateral positions with a minimum row width.

    Only adjacent eligible columns meeting the intensity threshold and width
    criterion extend a trace. Short gaps in either criterion may reconnect;
    missing data terminates a trace. Signed loss includes internal gap values.
    """
    nz,nx=bands.shape
    if onset_rows is None:
        onset_rows=gap_bands
    finite=np.isfinite(bands)
    surface_valid=finite[0]
    continuous=surface_valid.copy()
    start=np.full(nx,-1,dtype=int)
    end=np.full(nx,-1,dtype=int)
    evidence=np.zeros(bands.shape,bool)
    for z in range(nz):
        continuous &= finite[z]
        eligible=((start<0)&(z<=onset_rows))|((start>=0)&(z-end-1<=gap_bands))
        candidates=np.flatnonzero(continuous&eligible&(bands[z]>0)&(bands[z]>=threshold_pct))
        for run in np.split(candidates,np.flatnonzero(np.diff(candidates)!=1)+1):
            if len(run)<min_width:
                continue
            new=run[start[run]<0]
            start[new]=z
            end[run]=z
            evidence[z,run]=True
    region=np.where(finite&surface_valid[None,:],0.,np.nan)
    bridged=np.zeros(bands.shape,bool)
    profile=np.where(surface_valid,0.,np.nan)
    for x in np.flatnonzero(start>=0):
        stop=end[x]+1
        magnitude=max(0.,float(bands[:stop,x].mean()))
        profile[x]=magnitude*stop/nz
        region[start[x]:stop,x]=magnitude
        bridged[start[x]:stop,x]=~evidence[start[x]:stop,x]
    return region,bridged,profile

def lateral_columns(cfg,kind,aperture_mm):
    """Sample near the target pitch fraction, rounding column count down."""
    if kind not in ("linear","curved") or not np.isfinite(aperture_mm) or aperture_mm<=0:
        raise ValueError("Unsupported probe geometry or aperture")
    pitch=cfg["reference_probe_design"][kind]["element_pitch_mm"]
    return max(16,int(np.floor(aperture_mm*cfg["lateral_samples_per_element_pitch"]/pitch+1e-9)))

def resample_lateral(im,columns):
    """Align cell-centred fractional aperture positions before aggregation.

    Clamp only at the original outermost sample centres; do not interpolate
    across missing data. This changes the grid, not the physical resolution.
    """
    im=np.asarray(im,dtype=np.float32)
    n=im.shape[1]
    if n==columns:
        return im
    x=np.clip((np.arange(columns)+.5)*n/columns-.5,0,n-1)
    left=np.floor(x).astype(int)
    right=np.minimum(left+1,n-1)
    weight=x-left
    return np.where(weight==0,im[:,left],
                    (1-weight)*im[:,left]+weight*im[:,right]).astype(np.float32)

def depth_normalise(im,cfg):
    """Divide by a smoothed depth-dependent median, never a lateral filter.
    A floor limits amplification of dark depth bands.
    """
    a=np.asarray(im,dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        rows=np.nanmedian(a,axis=1)
        global_median=float(np.nanmedian(a))
    valid=np.isfinite(rows)&(rows>0)
    if not valid.any() or not np.isfinite(global_median) or global_median<=0:
        return a.copy()
    indices=np.arange(len(rows))
    bg=np.interp(indices,indices[valid],rows[valid])
    bg=gaussian_filter1d(bg,sigma=max(.01,cfg["depth_normalisation_smoothing_sigma_mm"]/cfg["axial_sample_spacing_mm"]),mode="nearest")
    bg=np.maximum(bg,global_median*cfg["depth_normalisation_floor_fraction"])
    return (a/bg[:,None]).astype(np.float32)

def mean_samples(arrays,shape,cfg,normalise=False):
    """Streaming mean of the valid pixels of one examination."""
    total=np.zeros(shape,dtype=np.float64)
    count=np.zeros(shape,dtype=np.int32)
    n=0
    for a in arrays:
        a=np.asarray(a,dtype=np.float32).reshape(shape)
        if normalise:
            a=depth_normalise(a,cfg)
        valid=np.isfinite(a)
        total+=np.where(valid,a,0)
        count+=valid
        n+=1
    out=np.full(shape,np.nan,dtype=np.float32)
    np.divide(total,count,out=out,where=count>=max(1,int(np.ceil(.9*n))))
    return out
