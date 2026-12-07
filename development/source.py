"""MONAI per-study archive index."""
import random
import re
from html import unescape

BASE = "https://clinical-ultrasound-image-repository.s3.amazonaws.com/"

def studies(html, seed, max_archive_mb=0):
    # Enumerate all archive links, independently of manufacturer or size metadata.
    paths=sorted(set(re.findall(r"archives/per-study/[\w.-]+\.zip", unescape(html), re.I)))
    if not paths:
        raise RuntimeError("No MONAI study archives found in provider index")
    subjects={}
    for row in re.split(r'<tr[^>]*>',html,flags=re.I):
        subject=re.search(r'<td[^>]*>\s*([ACO]\d+)(?:&nbsp;|\s|<)',row,re.I)
        if subject:
            for path in re.findall(r'archives/per-study/[\w.-]+\.zip',row,re.I):
                subjects[path]=subject.group(1).upper()
    rng=random.Random(seed)
    rng.shuffle(paths)
    for path in paths:
        subject=subjects.get(path)
        if subject is None:
            match=re.search(r'[ACO]\d+',path,re.I)
            if match is None:
                raise RuntimeError(f'Cannot establish study identity: {path}')
            subject=match.group().upper()
        yield subject,path,'UNKNOWN'
