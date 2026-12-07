"""Explicit migration for the performance-only morphology/OCR optimisation.

Run with the original source revision available in git. Does not modify the
SQLite database. The calling notebook pins the optimised revision.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from usqa.config import load_settings
from development.cache import cache_protocol, write_json

LEGACY_REV="65cf7e72647f2c36c3ff70ba200a69f9ac1a79b4"


def legacy_protocol(cfg):
    names=subprocess.check_output(
        ["git","ls-tree","--name-only","-r",LEGACY_REV,"--","usqa"],
        text=True).splitlines()
    paths=sorted(p for p in names if Path(p).parent==Path("usqa") and p.endswith(".py"))
    paths+=["usqa/probe_models.json","development/cache.py",
            "development/prepare_monai.py","development/source.py"]
    h=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode())
    for path in paths:
        h.update(subprocess.check_output(["git","show",f"{LEGACY_REV}:{path}"]))
    return {"signature":h.hexdigest(),"settings":cfg,"streaming_version":1}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    a=p.parse_args()
    protocol=a.cache/"Protocol.json"
    if not protocol.exists():
        return
    cfg=load_settings(Path("settings.json"))
    old=json.loads(protocol.read_text())
    new=cache_protocol(cfg)
    new["streaming_version"]=1
    if old==new:
        return
    if old!=legacy_protocol(cfg):
        p.error("Cache is not from the supported legacy revision with identical settings; do not overwrite it.")
    if not (a.cache/"_working.sqlite").is_file():
        p.error("Legacy acquisition database missing")
    write_json(a.cache/"Protocol.legacy.json",old)
    write_json(protocol,new)
    print("Migrated compatible legacy cache; existing image arrays and completed studies retained.",flush=True)


if __name__=="__main__":
    main()
