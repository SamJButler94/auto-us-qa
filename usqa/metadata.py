import re
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from openpyxl import load_workbook
from pydicom.tag import Tag

class Reject(Exception):
    """Expected exclusion with a non-identifying reason."""

def ident(x):
    s = str(x or "").strip().upper()
    return s if re.fullmatch(r"[A-Z0-9][A-Z0-9 ._/-]{0,79}", s) and s not in {"UNKNOWN","NONE","N/A","NA","0"} else ""

def model_key(x, cfg):
    s = re.sub(r"[^A-Z0-9]", "", str(x).upper())
    aliases = {re.sub(r"[^A-Z0-9]", "", k.upper()): re.sub(r"[^A-Z0-9]", "", v.upper()) for k,v in cfg["probe_model_aliases"].items()}
    return aliases.get(s,s)

def manufacturer(ds):
    x = str(ds.get("Manufacturer","")).upper()
    for name, terms in {"GE":("GENERAL ELECTRIC","GE HEALTHCARE","GE MEDICAL","GE VINGMED"),"SIEMENS":("SIEMENS","ACUSON"),"PHILIPS":("PHILIPS",),"CANON":("CANON","TOSHIBA"),"MINDRAY":("MINDRAY",),"SAMSUNG":("SAMSUNG","MEDISON")}.items():
        if x == name or any(t in x for t in terms):
            return name
    return ident(x) or "UNKNOWN"

def inventory(path,cfg):
    result={}
    if path is None:
        return result
    wb=load_workbook(path, read_only=True, data_only=True)
    try:
        rows=iter(wb.active.values)
        head=[re.sub(r"[^a-z0-9]","",str(x).lower()) for x in next(rows)]
        cols=[head.index(x) for x in ("scannerserialnumber","probemodel","probeserialnumber")]
        for row in rows:
            if all(x is None for x in row):
                continue
            if any(isinstance(row[i], (int,float)) for i in (cols[0],cols[2])):
                raise ValueError("Inventory serial numbers must be Excel text cells")
            scanner,model,serial=[ident(row[i]) for i in cols]
            if not all((scanner,model,serial)):
                raise ValueError("Incomplete inventory row")
            result.setdefault(scanner,{}).setdefault(model_key(model,cfg),set()).add(serial)
        return result
    finally:
        wb.close()

def rule_for(ds,cfg):
    for rule in cfg["vendor_identification_rules"]:
        if rule.get("manufacturer","").upper()==manufacturer(ds) and rule.get("scanner_model","").upper()==str(ds.get("ManufacturerModelName","")).upper():
            return rule
    return {}

def mapped(ds,rule,field):
    spec=rule.get(field)
    if not spec:
        return ""
    # Private tags are addressed by creator + offset, not unstable absolute element.
    if isinstance(spec,dict):
        try:
            block=ds.private_block(int(spec["group"],16),spec["creator"])
            return ds[block.get_tag(int(spec["offset"],16))].value
        except (KeyError,ValueError):
            return ""
    return ds.get(spec,"")

def tokens(ds):
    v=ds.get("TransducerData",[])
    if isinstance(v,str):
        return v.split("\\")
    try:
        return [str(x) for x in v]
    except TypeError:
        return [str(v)]

@lru_cache(maxsize=1)
def probe_catalogue():
    return json.loads(Path(__file__).with_name("probe_models.json").read_text(encoding="utf-8"))

def candidate_models(maker, models, cfg):
    # Catalogue supplements (never replaces) the local inventory.
    return set(models) | {model_key(m,cfg) for m in probe_catalogue().get(maker,[])}

@lru_cache(maxsize=2048)
def model_pattern(name):
    return re.compile(r"(?<![A-Z0-9])"+r"[ \t_-]*".join(map(re.escape,name))+r"(?![A-Z0-9]|[-_][A-Z0-9])")

def matched_models(text, models, cfg):
    # Match full model labels, including explicitly configured aliases.
    # If both a short and a longer model match the same text, retain the
    # longer label. Distinct matches remain ambiguous.
    s=str(text).upper()
    matches=[]
    for name in set(models)|set(cfg["probe_model_aliases"]):
        key=model_key(name,cfg)
        spelling=re.sub(r"[^A-Z0-9]", "", str(name).upper())
        if key not in models or not spelling:
            continue
        for hit in model_pattern(spelling).finditer(s):
            matches.append((hit.start(),hit.end(),key))
    return {key for l,r,key in matches
            if not any(a<=l and b>=r and (a<l or b>r) for a,b,_ in matches)}

def identity(ds,inv,cfg,ocr_text=""):
    maker=manufacturer(ds)
    scanner=ident(ds.get("DeviceSerialNumber",""))
    scanner_model=ident(ds.get("ManufacturerModelName","")) or "UNKNOWN"
    if not scanner:
        if maker=="UNKNOWN" or scanner_model=="UNKNOWN":
            raise Reject("UnknownScanner")
        scanner="UNKNOWN"
    models=inv.get(scanner,{}) if scanner!="UNKNOWN" else {}
    scanner_warning="Physical scanner serial unknown; same-model scanners may be pooled" if scanner=="UNKNOWN" else ""
    def result(probe_serial,probe_model,origin,warning=""):
        return maker,scanner,probe_serial,probe_model,origin,"; ".join(filter(None,(scanner_warning,warning))),scanner_model
    rule=rule_for(ds,cfg)
    seq=ds.get("TransducerIdentificationSequence",[])
    if len(seq)>1:
        raise Reject("MultipleTransducerIdentities")
    item=seq[0] if seq else {}
    serial=ident(item.get("DeviceSerialNumber",""))
    model=ident(item.get("ManufacturerModelName",""))
    private_serial=ident(mapped(ds,rule,"probe_serial"))
    private_model=ident(mapped(ds,rule,"probe_model"))
    parts=tokens(ds)
    ge_serial=""
    if maker=="GE" and str(ds.get("ManufacturerModelName","")).strip().upper()=="LOGIQ E10" and len(parts)>=3:
        ge_serial=ident(parts[2])
    candidates={x for x in (serial,private_serial,ge_serial) if x}
    if len(candidates)>1:
        raise Reject("ConflictingDICOMProbeSerial")
    serial=next(iter(candidates),"")
    if model and private_model and model_key(model,cfg)!=model_key(private_model,cfg):
        raise Reject("ConflictingDICOMProbeModel")
    model=model or private_model
    candidates=candidate_models(maker,models,cfg)
    hits=matched_models("\n".join(parts),candidates,cfg)
    if not hits and ocr_text:
        hits=matched_models(ocr_text,candidates,cfg)
    if model:
        key=model_key(model,cfg)
        if hits and key not in hits:
            raise Reject("ConflictingProbeModel")
    else:
        key=next(iter(hits)) if len(hits)==1 else ""
    if serial:
        known={m for m,ss in models.items() if serial in ss}
        if not key and len(known)==1:
            key=next(iter(known))
        warning=""
        if models and (not known or (key and key not in known)):
            warning="DICOM serial disagrees with inventory"
        return result(serial,key or "UNKNOWN","DICOM",warning)
    if not key:
        raise Reject("AmbiguousProbeModel" if len(hits)>1 else "UnknownProbeModel")
    matches=models.get(key,set())
    if len(matches)==1:
        return result(next(iter(matches)),key,"Inventory")
    # Do not assign ambiguous images to a physical probe. Retain separate
    # provisional group so operator can inspect it, not silently discard it.
    if len(matches)>1:
        return result("AMBIGUOUS_"+key,key,"Ambiguous","Multiple inventory probes: "+", ".join(sorted(matches)))
    return result("UNKNOWN",key,"ModelOnly","Physical probe serial unknown; same-model probes may be pooled")

def region(ds):
    if str(ds.get("Modality","")).upper()!="US":
        raise Reject("NotUltrasound")
    if int(ds.get("NumberOfFrames",1))<1:
        raise Reject("InvalidFrameCount")
    seq=ds.get("SequenceOfUltrasoundRegions",[])
    # PS3.3 C.8.5.6.1.1: Image Type value 4 is a hexadecimal mode bitmap.
    image_type=ds.get("ImageType") or []
    if isinstance(image_type,str):
        image_type=image_type.split("\\")
    if len(image_type)>=4 and re.fullmatch(r"[0-9A-Fa-f]{4}",str(image_type[3])):
        doppler_bits=0x0004 | 0x0008 | 0x0010 | 0x0020 | 0x0100
        if int(image_type[3],16) & doppler_bits:
            raise Reject("DopplerMode")
    # Region and pixel-component codes distinguish flow, spectra and Doppler
    # traces from tissue, colour bars and non-Doppler waveforms.
    if any(item.get("RegionDataType") in range(2,8)
           or item.get("PixelComponentDataType") in range(2,6) for item in seq):
        raise Reject("DopplerMode")
    if len(seq)==1:
        r=seq[0]
    else:
        # Retain a single tissue panel alongside separate M-mode, spectral
        # or waveform panels only if their inclusive rectangles are disjoint.
        tissue=[item for item in seq if item.get("RegionSpatialFormat")==1 and item.get("RegionDataType")==1]
        if len(tissue)!=1:
            raise Reject("MissingOrMultipleRegions")
        r=tissue[0]
        try:
            def bounds(item):
                return tuple(int(item[key].value) for key in (
                    "RegionLocationMinX0","RegionLocationMinY0","RegionLocationMaxX1","RegionLocationMaxY1"))
            left,top,right,bottom=bounds(r)
            for item in seq:
                if item is r:
                    continue
                x0,y0,x1,y1=bounds(item)
                if (item.get("RegionSpatialFormat") not in (2,3,4)
                        or not (0<=x0<=x1<=int(ds.Columns) and 0<=y0<=y1<=int(ds.Rows))
                        or not (x1<left or right<x0 or y1<top or bottom<y0)):
                    raise Reject("MissingOrMultipleRegions")
        except (KeyError,TypeError,ValueError):
            raise Reject("MissingOrMultipleRegions")
    if int(r.get("RegionSpatialFormat",0))!=1 or int(r.get("RegionDataType",0))!=1:
        raise Reject("Not2DTissue")
    if int(r.get("PhysicalUnitsXDirection",0))!=3 or int(r.get("PhysicalUnitsYDirection",0))!=3:
        raise Reject("MissingSpatialCalibration")
    try:
        x0,y0,x1,y1=[int(r[k].value) for k in ("RegionLocationMinX0","RegionLocationMinY0","RegionLocationMaxX1","RegionLocationMaxY1")]
        dx,dy=10*float(r.PhysicalDeltaX),10*float(r.PhysicalDeltaY)
    except (KeyError,ValueError,AttributeError):
        raise Reject("InvalidSpatialCalibration")
    cols,rows=int(ds.Columns),int(ds.Rows)
    # DICOM maxima are inclusive pixel indices. Some exports instead
    # give the image dimension at the outer edge. Tolerate only that
    # one-pixel boundary discrepancy, independently of manufacturer.
    if x1==cols:
        x1=cols-1
    if y1==rows:
        y1=rows-1
    if not (0<=x0<x1<cols and 0<=y0<y1<rows and np.isfinite([dx,dy]).all() and dx>0 and dy>0):
        raise Reject("InvalidGeometry")
    return r,(x0,y0,x1+1,y1+1),dx,dy

def surface_reference(r,dx,dy,ds=None):
    # A reference coinciding with the absolute region origin, with zero
    # physical values and the observed nonstandard outer-boundary convention,
    # is ambiguous. Do not assume it is the transducer face for any vendor.
    if ds is not None:
        try:
            outer_boundary=(int(r.RegionLocationMaxX1)==int(ds.Columns)
                            or int(r.RegionLocationMaxY1)==int(ds.Rows))
            if (outer_boundary
                    and int(r.ReferencePixelX0)==int(r.RegionLocationMinX0)
                    and int(r.ReferencePixelY0)==int(r.RegionLocationMinY0)
                    and float(r.ReferencePixelPhysicalValueX)==0
                    and float(r.ReferencePixelPhysicalValueY)==0):
                return None
        except (AttributeError,TypeError,ValueError):
            pass
    try:
        # Reference offsets are relative to the region, not whole image.
        x=float(r.ReferencePixelX0)*dx-10*float(r.ReferencePixelPhysicalValueX)
        y=float(r.ReferencePixelY0)*dy-10*float(r.ReferencePixelPhysicalValueY)
        if np.isfinite([x,y]).all():
            return x,y
    except (AttributeError,ValueError,TypeError):
        pass
    return None

def active_overlay(ds,r,box,frame_index=0):
    group=r.get("ActiveImageAreaOverlayGroup")
    if group is None:
        return None
    try:
        g=int(group)
        subtype=str(ds[Tag(g,0x0045)].value).strip().upper()
        kind=str(ds[Tag(g,0x0040)].value).strip().upper()
        origin=list(ds[Tag(g,0x0050)].value)
        a=ds.overlay_array(g).astype(bool)
        if int(ds.get("NumberOfFrames",1))>1:
            # Overlay frame origin is one-based. Do not use a single-frame
            # overlay on other cine frames; infer their mask from pixels.
            first=int(ds[Tag(g,0x0051)].value) if Tag(g,0x0051) in ds else 1
            offset=frame_index-(first-1)
            if a.ndim==3:
                if not 0<=offset<a.shape[0]:
                    return None
                a=a[offset]
            elif offset!=0:
                return None
        x0,y0,x1,y1=box
        if subtype!="ACTIVE 2D/BMODE IMAGE AREA" or kind!="R" or len(origin)!=2 or a.ndim!=2:
            raise Reject("InvalidActiveAreaOverlay")
        # Overlay origin is one-based (row, column). A full-frame overlay
        # can cover a smaller calibrated tissue region.
        row=int(origin[0])-1
        col=int(origin[1])-1
        if not (col<=x0<x1<=col+a.shape[1] and row<=y0<y1<=row+a.shape[0]):
            raise Reject("InvalidActiveAreaOverlay")
        mask=a[y0-row:y1-row,x0-col:x1-col]
        if not mask.any():
            raise Reject("InvalidActiveAreaOverlay")
        return mask
    except (KeyError,ValueError,AttributeError,TypeError):
        raise Reject("InvalidActiveAreaOverlay")

def zoom_flag(ds,rule):
    value=mapped(ds,rule,"zoom")
    if value is None or str(value)=="":
        value=ds.get("ZoomFactor")
    if value is None:
        return None
    try:
        a=np.asarray(value if not isinstance(value,str) else value.split("\\"),dtype=float)
        if not a.size or not np.isfinite(a).all():
            return None
        return bool(np.any(np.abs(a-1)>0.02))
    except (TypeError,ValueError):
        return None

