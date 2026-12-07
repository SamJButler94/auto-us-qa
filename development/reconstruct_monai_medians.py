"""Reconstruct independent 100-image median batches from MONAI acquisition cache."""
import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
import numpy as np
from usqa.analysis import depth_normalise, lateral_columns, resample_lateral, statistics
from usqa.config import load_settings
from usqa.pooling import dominant_aperture
from PIL import Image


def save_median_png(path, image, cfg):
    values=np.nan_to_num(image,nan=0)
    Image.fromarray(np.rint(65535*np.clip(values/cfg['median_png_max_intensity'],0,1)).astype(np.uint16)).save(path)

N=100

def seed_for(seed, *parts):
    b = json.dumps([seed, *parts], sort_keys=True).encode()
    return int.from_bytes(hashlib.sha256(b).digest()[:8], "little")


def groups(con, cfg):
    rows = defaultdict(list)
    for rowid, ident, geometry, study in con.execute(
            "select rowid,ident,geom,study from done where reason='Accepted' order by rowid"):
        maker, scanner, serial, model, origin, warning, scanner_model = json.loads(ident)
        record = json.loads(geometry)
        if record["frames_total"] != 1 or len(record["frames"]) != 1:
            continue
        g = record["frames"][0]
        key = (maker, scanner_model, scanner,
               "UNKNOWN_"+model if serial == "UNKNOWN" else serial+"_"+model)
        rows[key].append({"id": (rowid, 0), "geom": g, "study": study})
    for key, entries in sorted(rows.items()):
        selected, ref, ranges = dominant_aperture(entries, cfg)
        if selected:
            yield key, selected, ref["kind"], ranges["width"]["median"]


def batches(rows, seed):
    order = np.random.default_rng(seed).permutation(len(rows))
    for start in range(0, len(rows)-N+1, N):
        yield [rows[i] for i in order[start:start+N]]


def load_stack(con, rows, cfg, shape):
    result = np.empty((len(rows), *shape), dtype=np.float32)
    for i, row in enumerate(rows):
        columns = lateral_columns(cfg, row["geom"]["kind"], row["geom"]["width"])
        blob = con.execute("select data from done where rowid=?",
                           (row["id"][0],)).fetchone()[0]
        result[i] = resample_lateral(
            np.frombuffer(blob, dtype=np.float32).reshape(shape[0], columns), shape[1])
    return result


def median(stack, cfg, transmission=None):
    work = np.empty_like(stack)
    for i, im in enumerate(stack):
        a = im if transmission is None else im*transmission
        work[i] = depth_normalise(a, cfg) if cfg["enable_depth_normalisation"] else a
    return statistics(work.reshape(len(work), -1), work.shape[1:],
                      cfg["median_calculation_memory_mb"])



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    cfg=load_settings(Path("settings.json"))
    protocol=json.loads((a.cache/"Protocol.json").read_text())
    if protocol["settings"] != cfg:
        p.error("Cache settings differ from settings.json")
    a.output.mkdir(parents=True,exist_ok=True)
    manifest=a.output/"Protocol.json"
    if manifest.exists() and json.loads(manifest.read_text())!=protocol:
        p.error("Output belongs to a different acquisition protocol")
    if not manifest.exists() and any(a.output.iterdir()):
        p.error("Use an empty median output folder")
    manifest.write_text(json.dumps(protocol,indent=2))
    if not (a.cache/"_working.sqlite").is_file():
        p.error("Acquisition cache missing")
    n=0
    with sqlite3.connect((a.cache/"_working.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as con:
        for key,rows,kind,width in groups(con,cfg):
            physical=dict(probe_geometry=kind,fitted_aperture_mm=width,
                          surface_column_spacing_mm=width/lateral_columns(cfg,kind,width),
                          reference_element_pitch_mm=cfg['reference_probe_design'][kind]['element_pitch_mm'])
            shape=(int(cfg["analysis_depth_mm"]/cfg["axial_sample_spacing_mm"]),lateral_columns(cfg,kind,width))
            for i,batch in enumerate(batches(rows,seed_for(42,*key))):
                image=median(load_stack(con,batch,cfg,shape),cfg)
                folder=a.output / seed_for(42,*key).__str__() / str(i)
                folder.mkdir(parents=True,exist_ok=True)
                save_median_png(folder/"Median.png",image,cfg)
                np.savez_compressed(folder/"Median.npz", image=image)
                (folder/"Geometry.json").write_text(json.dumps({"group":key,"images":len(batch),"studies":sorted({r["study"] for r in batch if r["study"]}),"physical_dropout_settings":physical,"axial_spacing_mm":cfg["axial_sample_spacing_mm"]},indent=2))
                n+=1
    print(f"Created {n} median batches")
    if not n:
        raise SystemExit("No groups with 100 compatible images")
if __name__=="__main__":
    main()
