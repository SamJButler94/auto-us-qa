from collections import OrderedDict
import hashlib
import numpy as np
from pydicom.pixels import apply_color_lut, pixel_array
from scipy import ndimage as ndi
from PIL import Image
from .metadata import Reject, region, active_overlay, rule_for, surface_reference, zoom_flag
from .geometry import mask_from_pixels, fit, sample

def frame_indices(ds,all_frames=False):
    """Return frame indices, starting with the middle; batch processing uses all."""
    n=int(ds.get("NumberOfFrames",1))
    if n<1:
        raise Reject("InvalidFrameCount")
    indices=np.rint(np.linspace(0,n-1,n if all_frames else min(n,5))).astype(int).tolist()
    return sorted(indices,key=lambda j:(abs(j-(n-1)/2),j))

def original_pixels(ds,frame_index=None):
    """Decode the original colour or monochrome frame, independent of region eligibility."""
    n=int(ds.get("NumberOfFrames",1))
    if n>1:
        frame_index=frame_indices(ds)[0] if frame_index is None else frame_index
        a=pixel_array(ds,index=frame_index)
    else:
        a=ds.pixel_array
    photo=str(ds.get("PhotometricInterpretation",""))
    if photo=="PALETTE COLOR":
        a=apply_color_lut(a,ds)
    return a

def pixels(ds,box,frame_index=None):
    a=original_pixels(ds,frame_index)
    photo=str(ds.get("PhotometricInterpretation",""))
    x0,y0,x1,y1=box
    if a.ndim==3 and a.shape[-1]==3:
        rgb=a.astype(np.float32)
        # Displayed luma, not acoustic amplitude or inverse colour-map recovery.
        gray=.299*rgb[:,:,0]+.587*rgb[:,:,1]+.114*rgb[:,:,2]
    elif a.ndim==2 and photo in ("MONOCHROME1","MONOCHROME2"):
        gray=a.astype(np.float32)
        if photo=="MONOCHROME1":
            if int(ds.get("PixelRepresentation",0)):
                raise Reject("SignedMonochrome1")
            gray=(2**int(ds.BitsStored)-1)-gray
    else:
        raise Reject("UnsupportedPixelEncoding")
    if gray.shape!=(int(ds.Rows),int(ds.Columns)) or not np.isfinite(gray).all() or gray.min()<0:
        raise Reject("InvalidPixelData")
    return gray,gray[y0:y1,x0:x1]

_ocr_cache=OrderedDict()
_OCR_CACHE_SIZE=512


def ocr_outside(gray,box,cfg,rule,mask=None):
    if not cfg["enable_ocr_fallback"]:
        return ""
    import pytesseract
    x0,y0,x1,y1=box
    parts=[]
    rois=rule.get("ocr_rois",[])+[[0,0,gray.shape[1],y0],[0,y1,gray.shape[1],gray.shape[0]],[0,y0,x0,y1],[x1,y0,gray.shape[1],y1]]
    candidates=[]
    for l,t,r,b in rois:
        if min(r-l,b-t)<8 or l<0 or t<0 or r>gray.shape[1] or b>gray.shape[0]:
            continue
        candidates.append(gray[t:b,l:r])
    if mask is not None and mask.shape==(y1-y0,x1-x0):
        # The calibration rectangle may include text beside the beam field.
        # Exclude the inferred field, with a small safety margin, before OCR.
        outside=gray[y0:y1,x0:x1].copy()
        outside[ndi.binary_dilation(mask,iterations=3)]=0
        candidates.append(outside)
    for im in candidates:
        lo,hi=im.min(),im.max()
        if hi<=lo:
            continue
        im=((im-lo)*255/(hi-lo)).astype(np.uint8)
        # Reuse only byte-identical normalised OCR crops and the same confidence threshold.
        # Text remains in this worker's bounded RAM cache; never persist or print it.
        key=(im.shape,hashlib.sha256(im.tobytes()).digest(),cfg["minimum_ocr_word_confidence"])
        if key in _ocr_cache:
            _ocr_cache.move_to_end(key)
            parts.append(_ocr_cache[key])
            continue
        try:
            data=pytesseract.image_to_data(Image.fromarray(im).resize((im.shape[1]*2,im.shape[0]*2),Image.Resampling.BICUBIC),config="--psm 11",output_type=pytesseract.Output.DICT)
        except (pytesseract.TesseractError,pytesseract.TesseractNotFoundError):
            return ""
        words=" ".join(str(w) if float(c)>=cfg["minimum_ocr_word_confidence"] else "#" for w,c in zip(data["text"],data["conf"]))
        _ocr_cache[key]=words
        if len(_ocr_cache)>_OCR_CACHE_SIZE:
            _ocr_cache.popitem(last=False)
        parts.append(words)
    # Never persist or print raw OCR; it may contain identifiers.
    return "\n".join(parts)

def prepare(ds,cfg,frame_index=None):
    r,box,dx,dy=region(ds)
    frame_index=frame_indices(ds)[0] if frame_index is None else frame_index
    gray,im=pixels(ds,box,frame_index)
    rule=rule_for(ds,cfg)
    overlay=active_overlay(ds,r,box,frame_index)
    mask=overlay if overlay is not None else mask_from_pixels(im,dx,dy)
    source="overlay" if overlay is not None else "pixels"
    ref=surface_reference(r,dx,dy,ds)
    zoom=zoom_flag(ds,rule)
    return gray,im,mask,box,dx,dy,source,ref,zoom

def check_probe_design(ds,expected=None):
    """Exclude sector/phased designs, not electronic steering in linear arrays."""
    kind=str(ds.get("TransducerType","")).strip().upper()
    if expected=="sector" or kind in {"SECTOR_PHASED","IV_PHASED","ENDOCAV_PA","VECTOR_PHASED"}:
        raise Reject("PhasedArrayExcluded")
    if kind in {"SECTOR_MECH","SECTOR_ANNULAR","SINGLE CRYSTAL","SPLIT XTAL CWD","IV_ROT XTAL","IV_ROT MIRROR","ENDOCAV_MECH","ENDOCAV_AA"}:
        raise Reject("UnsupportedProbeDesign")
    for item in ds.get("TransducerGeometryCodeSequence",[]):
        if str(item.get("CodingSchemeDesignator",""))=="DCM":
            code=str(item.get("CodeValue",""))
            if code=="125254":
                raise Reject("PhasedArrayExcluded")
            if code in {"125251","125255","125256"}:
                raise Reject("UnsupportedProbeDesign")

def process(ds,cfg,prepared=None,expected=None):
    check_probe_design(ds,expected)
    gray,im,mask,box,dx,dy,source,ref,zoom=prepared if prepared is not None else prepare(ds,cfg)
    g=fit(mask,dx,dy,cfg,source,ref,zoom,expected=expected,im=im)
    if g.kind not in ("linear","curved"):
        raise Reject("PhasedArrayExcluded")
    if not g.verified and not cfg["allow_unverified_geometry"]:
        raise Reject("UnverifiedGeometry")
    z,xx,yy=sample(im,mask,g,dx,dy,cfg)
    return gray,im,mask,g,z,xx,yy,box,dx,dy
