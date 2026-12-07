import collections
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import re
import sqlite3
import tempfile
import sys
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
from .metadata import Reject, identity, inventory, rule_for, manufacturer, ident
from .images import prepare, process, ocr_outside, frame_indices, original_pixels
from .analysis import lateral_columns
from .pooling import dominant_aperture, examination_groups

def identify(ds,p,inv,cfg,timings=None):
    try:
        return identity(ds,inv,cfg)
    except Reject as e:
        if str(e) not in ("UnknownProbeModel","AmbiguousProbeModel"):
            raise
    started=time.perf_counter()
    try:
        text=ocr_outside(p[0],p[3],cfg,rule_for(ds,cfg),mask=p[2])
    finally:
        if timings is not None:
            timings["ocr_subset"]=time.perf_counter()-started
    try:
        return identity(ds,inv,cfg,text)
    except Reject as e:
        if str(e)!="UnknownProbeModel":
            raise
        return (manufacturer(ds),ident(ds.get("DeviceSerialNumber","")) or "UNKNOWN",
                "UNKNOWN","UNKNOWN","ResearchUnknownProbe",
                "Research-only: physical probe identity unknown; do not attribute dropout to a device",
                ident(ds.get("ManufacturerModelName","")) or "UNKNOWN")

def expected_geometry(i,cfg):
    return cfg.get("probe_geometry",{}).get(i[0],{}).get(i[3])

def analyse_file(path,inv,cfg,signature):
    """Process one file; the parent alone determines duplicates and writes SQLite."""
    uid=ident=geom=data=study=None
    reason="Accepted"
    timings={}
    failed_frames={}
    stage="dicom_read"
    started=time.perf_counter()

    def advance(next_stage):
        nonlocal stage,started
        now=time.perf_counter()
        timings[stage]=timings.get(stage,0)+now-started
        stage,started=next_stage,now

    try:
        ds=pydicom.dcmread(path)
        candidate=str(ds.get("SOPInstanceUID",""))
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+",candidate) or len(candidate)>64:
            raise Reject("InvalidUID")
        uid=candidate
        advance("prepare")
        indices=frame_indices(ds,all_frames=True)
        failures=collections.Counter()
        candidates=[]
        i=None
        for frame in indices:
            # Only one decoded frame is held at a time. Identify once per
            # DICOM object, and apply the same geometry checks to every frame.
            try:
                prepared=prepare(ds,cfg,frame)
            except Reject as e:
                failures[str(e)]+=1
                failed_frames.setdefault(str(e),frame)
                continue
            if i is None:
                advance("identity_including_ocr")
                i=identify(ds,prepared,inv,cfg,timings)
                ident=json.dumps(i)
            advance("geometry_and_sampling")
            try:
                p=process(ds,cfg,prepared,expected_geometry(i,cfg))
                candidates.append({"geom":asdict(p[3]),"data":np.asarray(p[4],dtype=np.float32),"frame":frame})
                del p
            except Reject as e:
                failures[str(e)]+=1
                failed_frames.setdefault(str(e),frame)
            advance("prepare")
            del prepared
        if not candidates:
            raise Reject(failures.most_common(1)[0][0] if failures else "EmptyImagingArea")
        advance("pack_result")
        # Keep each accepted frame and its own geometry; select the dominant
        # compatible aperture across the whole scanner/probe group later.
        geom=json.dumps({"frames":[r["geom"] for r in candidates],
                         "frames_total":len(indices),"frame_indices":[r["frame"] for r in candidates]})
        data=b"".join(r["data"].tobytes() for r in candidates)
        study_uid=str(ds.get("StudyInstanceUID",""))
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)+",study_uid) and len(study_uid)<=64:
            study=hashlib.sha256((signature+study_uid).encode()).hexdigest()
    except InvalidDicomError:
        reason="NotDICOM"
    except Reject as e:
        reason=str(e)
    except Exception as e:
        reason="ReadOrProcessingError_"+type(e).__name__
    finally:
        timings[stage]=timings.get(stage,0)+time.perf_counter()-started
    if reason!="Accepted":
        geom=json.dumps({"representative_frame":failed_frames.get(reason)})
        data=study=None
    # Retain a valid UID even on rejection until the parent applies duplicate
    # precedence, matching the original ordered loop.
    return reason,uid,ident,geom,data,study,timings

_worker_context=None

def init_worker(inv,cfg,signature):
    global _worker_context
    _worker_context=(inv,cfg,signature)
    # Tesseract is a subprocess; avoid multiplying its OpenMP threads
    # by the number of simultaneous image workers.
    os.environ["OMP_THREAD_LIMIT"]="1"
    os.environ["OMP_NUM_THREADS"]="1"

def worker(path):
    return analyse_file(path,*_worker_context)

