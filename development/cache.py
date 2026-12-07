import hashlib
import json
from pathlib import Path

SCHEMA = """create table if not exists done (
    filekey text primary key, reason text, uid text unique,
    ident text, geom text, data blob, study text)"""
INSERT = "insert or ignore into done values (?,?,?,?,?,?,?)"


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write_json(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2),encoding="utf-8")
    tmp.replace(path)


def cache_protocol(cfg):
    h=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode())
    for path in sorted(Path("usqa").glob("*.py"))+[Path("usqa/probe_models.json"),Path(__file__),Path(__file__).with_name("prepare_monai.py"),Path(__file__).with_name("source.py")]:
        h.update(path.read_bytes())
    return {"signature":h.hexdigest(),"settings":cfg}


