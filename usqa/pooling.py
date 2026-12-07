"""Select the dominant compatible aperture, not one folder per noisy fit."""
from bisect import bisect_right
import numpy as np

def widest_window(rows,key,tolerance):
    ordered=sorted(rows,key=key)
    if not ordered:
        return []
    values=[key(r) for r in ordered]
    best=(0,1); l=0
    for r,value in enumerate(values):
        while value-values[l]>tolerance(values[l]):
            l+=1
        if r+1-l>best[1]-best[0]:
            best=(l,r+1)
    return ordered[best[0]:best[1]]

def dominant_aperture(rows,cfg):
    """Each row has a geometry dictionary. Use bounded width and steering
    intervals; no transitive chaining or separate clusters by radius/depth.
    Select a dominant configuration; smaller apertures may be cropped.
    This is provisional until physical aperture coverage is validated.
    """
    best=[]
    for kind in ("linear","curved"):
        candidates=[r for r in rows if r["geom"]["kind"]==kind]
        if not candidates:
            continue
        ordered=sorted(candidates,key=lambda r:r["geom"]["steer"])
        angles=[r["geom"]["steer"] for r in ordered]
        axis="width"
        def aperture_tolerance(value):
            return max(cfg["aperture_width_tolerance_mm"],value*cfg["aperture_width_tolerance_fraction"])
        # Every feasible group has an observed minimum steering angle.
        # Skip contained windows and windows too small to improve the result.
        left=previous_stop=0
        while left<len(ordered):
            stop=bisect_right(angles,angles[left]+cfg["pooling_steering_tolerance_deg"])
            if stop>previous_stop and stop-left>len(best):
                selected=widest_window(ordered[left:stop],lambda r:r["geom"][axis],aperture_tolerance)
                if len(selected)>len(best):
                    best=selected
            previous_stop=stop
            left=bisect_right(angles,angles[left])
    if not best:
        return [],None,{}
    fields=("width","radius","angle","steer","error")
    ranges={}
    for field in fields:
        a=np.array([r["geom"][field] for r in best],dtype=float)
        ranges[field]={"min":float(a.min()),"median":float(np.median(a)),"max":float(a.max())}
    axis="width"
    centre=ranges[axis]["median"]
    ref=min(best,key=lambda r:abs(r["geom"][axis]-centre))["geom"]
    return best,ref,ranges

def examination_groups(rows,mode):
    """Never count missing StudyInstanceUIDs as independent examinations."""
    studies={}
    for row in rows:
        if row["study"]:
            studies.setdefault(row["study"],[]).append(row["id"])
    n=len(studies)
    if mode=="study" and n>=1:
        return list(studies.values()),n,"study",sum(len(x) for x in studies.values())
    # Direct median, including missing study UIDs; fallback when none are known.
    return [[r["id"]] for r in rows],n,"image",len(rows)

