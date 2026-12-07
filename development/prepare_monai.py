"""Download every indexed study once, process stills in memory, export median batches."""
import argparse
import io
import json
import sqlite3
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from urllib.request import urlopen
from zipfile import ZipFile
import multiprocessing as mp
import subprocess
import sys
import time
from collections import Counter

import pydicom
from development.source import BASE, studies
from usqa.config import load_settings
from usqa.pipeline import init_worker, worker
from development.cache import SCHEMA, INSERT, digest, cache_protocol, write_json


def download(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def process_bytes(raw):
    return worker(io.BytesIO(raw))


def members(z, subject, con):
    for member in z.infolist():
        if not member.filename.lower().endswith(".dcm"):
            continue
        key = digest(subject + "/" + member.filename)
        if con.execute("select 1 from done where filekey=?", (key,)).fetchone():
            continue
        raw = z.read(member)
        try:
            ds = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True)
            if ds.get("Modality") != "US" or int(ds.get("NumberOfFrames",1)) != 1:
                con.execute(INSERT,(key,"NotSingleFrameUS",None,None,None,None,None))
                continue
        except (ValueError, TypeError, pydicom.errors.InvalidDicomError):
            con.execute(INSERT,(key,"InvalidHeader",None,None,None,None,None))
            continue
        yield key, raw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accept-noncommercial",action="store_true")
    p.add_argument("--cache",type=Path,default=Path("../monai-cache"))
    p.add_argument("--output",type=Path,default=Path("development/medians"))
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if not a.accept_noncommercial or not 1<=a.workers<=61:
        p.error("Accept CC BY-NC 4.0 and choose 1–61 workers")
    if (a.output/"Complete.json").is_file():
        print("Median export already complete; reuse it or choose a new output directory.")
        return
    cfg=load_settings(Path("settings.json"))
    protocol=cache_protocol(cfg)
    protocol["streaming_version"]=1
    a.cache.mkdir(parents=True,exist_ok=True)
    protocol_path=a.cache/"Protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        p.error("Cache belongs to another protocol; use a fresh cache")
    write_json(protocol_path,protocol)
    index=download(BASE+"download.html")
    candidates=list(studies(index.decode("utf-8"),42,0))
    if not candidates:
        raise RuntimeError("No studies found")
    with sqlite3.connect(a.cache/"_working.sqlite") as con:
        con.execute(SCHEMA)
        con.execute("create table if not exists completed (archive text primary key)")
        con.commit()
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn"),
                initializer=init_worker,initargs=({},cfg,protocol["signature"])) as pool:
            for i,(subject,archive,maker) in enumerate(candidates,1):
                if con.execute("select 1 from completed where archive=?",(archive,)).fetchone():
                    continue
                start=time.perf_counter()
                raw_archive=download(BASE+archive)
                download_time=time.perf_counter()-start
                timing=Counter()
                files=0
                with ZipFile(io.BytesIO(raw_archive)) as z:
                    jobs=members(z,subject,con)
                    while chunk:=list(islice(jobs,2*a.workers)):
                        for (key,_), result in zip(chunk,pool.map(process_bytes,[raw for _,raw in chunk])):
                            reason,uid,identity,geometry,data,study,elapsed=result
                            timing.update(elapsed)
                            files+=1
                            uid=digest(uid) if uid and reason=="Accepted" else None
                            if uid and con.execute("select 1 from done where uid=?",(uid,)).fetchone():
                                reason,uid,data="DuplicateUID",None,None
                            con.execute(INSERT,(key,reason,uid,identity,geometry,data,digest("MONAI:"+subject)))
                        con.commit()
                del raw_archive
                con.execute("insert into completed values (?)",(archive,))
                con.commit()
                print(f"Study {i}/{len(candidates)} complete | {files} analysed | "
                      f"wall {time.perf_counter()-start:.1f}s | download {download_time:.1f}s | "
                      f"OCR {timing['ocr_subset']:.1f}s | geometry {timing['geometry_and_sampling']:.1f}s | "
                      f"prepare {timing['prepare']:.1f}s (summed worker time)",flush=True)
        counts=dict(con.execute("select reason,count(*) from done group by reason"))
    write_json(a.cache/"AcquisitionSummary.json",{"studies":len(candidates),"counts":counts})
    subprocess.run([sys.executable,"-m","development.reconstruct_monai_medians","--cache",str(a.cache),"--output",str(a.output)],check=True)
    write_json(a.output/"Complete.json",{"studies":len(candidates),"counts":counts})
    print("Median export complete. Retain only reviewed median exports; local cache can now be removed manually.")


if __name__=="__main__":
    main()
