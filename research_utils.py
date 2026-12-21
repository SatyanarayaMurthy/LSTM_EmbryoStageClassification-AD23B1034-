"""Small, testable utilities shared with notebook experiments."""
import os,re
from pathlib import Path
import numpy as np

def dataset_dir(env,local,kaggle):
    candidate=os.getenv(env) or (kaggle if Path(kaggle).is_dir() else local)
    path=Path(candidate).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Set {env} to the dataset directory; not found: {path}")
    return str(path)

def natural_key(name):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)",str(name))]

def assert_disjoint(*groups):
    sets=[set(g) for g in groups]
    if any(not x for x in sets): raise ValueError("Empty split")
    if any(sets[i]&sets[j] for i in range(len(sets)) for j in range(i)): raise ValueError("Group leakage across splits")

def class_weights_for(labels,n_classes):
    labels=np.asarray(labels,dtype=int)
    if not len(labels) or np.any(labels<0) or np.any(labels>=n_classes): raise ValueError("Invalid training labels")
    count=np.bincount(labels,minlength=n_classes)
    w=np.ones(n_classes,dtype=float)
    present=count>0
    w[present]=len(labels)/(present.sum()*count[present])
    return w

def paired_files(image_dir,mask_dir):
    """Match exact subject stem, removing common mask suffix; fail rather than guess."""
    extensions={".jpg",".jpeg",".png",".tif",".tiff",".bmp",".gif"}
    def indexed(directory,is_mask):
        out={}
        for path in sorted(Path(directory).iterdir()):
            if path.suffix.lower() not in extensions: continue
            key=path.stem.casefold()
            if is_mask:key=re.sub(r"[_-](mask|seg|label|gt)$","",key)
            if key in out: raise ValueError(f"Duplicate pairing key: {key}")
            out[key]=path.name
        return out
    a,b=indexed(image_dir,False),indexed(mask_dir,True)
    if not a or set(a)!=set(b): raise ValueError("Image and mask stems don't match; verify dataset naming and adjust pairing explicitly.")
    return [(a[k],b[k]) for k in sorted(a)]

def mask_scores(actual,pred):
    a,b=np.asarray(actual)>0,np.asarray(pred)>0
    if a.shape!=b.shape: raise ValueError("Mask shape mismatch")
    inter=np.count_nonzero(a&b);total=np.count_nonzero(a)+np.count_nonzero(b);union=np.count_nonzero(a|b)
    return (2*inter/total if total else 1.,inter/union if union else 1.)
