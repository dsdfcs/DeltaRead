"""Original dataset readers, author split, same-prompt batching and metrics."""
import csv, hashlib, json, os, tempfile, math, re
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
import numpy as np
from scipy.stats import pearsonr, spearmanr
from openpyxl import load_workbook

@contextmanager
def atomic_file(path, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {} if mode == "wb" else {"encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(mode=mode, prefix=f".{path.name}.", dir=path.parent,
                                     delete=False, **kwargs) as stream:
        pending = stream.name
        try:
            yield stream
            stream.close()
            os.replace(pending, path)
        finally:
            if os.path.exists(pending):
                os.unlink(pending)


def dump_json(path, value):
    with atomic_file(path) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_csv(path, fields, rows):
    with atomic_file(path) as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()

def correlations(y, p):
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return 0.0, 0.0
    return float(pearsonr(y, p)[0]), float(spearmanr(y, p)[0])


def scores(y, p, groups):
    plcc, srcc = correlations(y, p)
    sets = {}
    for i, group in enumerate(groups):
        sets.setdefault(group, []).append(i)
    by_group, count = [], 0
    for indices in sets.values():
        local_y, local_p = y[indices], p[indices]
        a, b = np.triu_indices(len(indices), 1)
        true_gap, predicted_gap = local_y[a] - local_y[b], local_p[a] - local_p[b]
        present = true_gap != 0
        if present.any():
            agree = (predicted_gap[present] * true_gap[present]) > 0
            by_group.append(float(np.mean(agree + 0.5 * (predicted_gap[present] == 0))))
            count += int(present.sum())
    return {"plcc": plcc, "srcc": srcc, "acc": float(np.mean(by_group)) if by_group else None,
            "acc_pairs": count, "acc_prompts": len(by_group), "n": len(y)}
DATASETS = {
    "AIGCIQA2023": (("model", "image_name"), "mosz3", "mosz1"),
    "AGIQA-3k": (("name",), "mos_align", "mos_quality"),
    "PKU-AIGIQA": (("Generated_image",), "MOS_c", "MOS_q"),
}


def labels(path, name, task):
    cols, match, quality = DATASETS[name]
    label_col = match if task == "alignment" else quality
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set((*cols, label_col)) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            key = "/".join(row[col].strip().replace("\\", "/") for col in cols).casefold()
            score = float(row[label_col])
            if key in scores or not np.isfinite(score):
                raise ValueError(f"{path}: invalid/duplicate label for {key}")
            scores[key] = score
    return scores
def data_rows(root):
    root=Path(root)
    labels_dir=root/"Database/AIGCIQA2023"
    data_dir=root/"Data/AIGCIQA2023"
    orig=labels(labels_dir/"full.csv","AIGCIQA2023","alignment")
    if len(orig)!=2400: raise ValueError(f"Expected 2400 MOS entries, got {len(orig)}")
    prompts={}
    with (labels_dir/"full.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            key="/".join(r[k].strip().replace("\\","/") for k in ("model","image_name")).casefold()
            prompt=r["prompt"].strip()
            if not prompt or key in prompts: raise ValueError(f"Empty prompt or duplicate key: {key}")
            prompts[key]=prompt
    if set(prompts)!=set(orig):raise ValueError("Prompt/label ID mismatch")
    wb=load_workbook(data_dir/"pic-index.xlsx",read_only=True,data_only=True)
    try: ix=list(wb.worksheets[0].values)
    finally: wb.close()
    while ix and all(v is None for v in ix[-1]):ix.pop()
    if any(len(r)<2 or r[0] is None or r[1] is None or any(v is not None for v in r[2:]) for r in ix):
        raise ValueError("Expected headerless two-column pic-index.xlsx")
    ids=["/".join(str(v).strip().casefold() for v in r[:2]) for r in ix]
    if len(ids)!=2400 or len(set(ids))!=2400 or set(ids)!=set(orig):raise ValueError("Image index labels mismatch")
    images={}
    for p in (data_dir/"allimg").iterdir():
        if p.is_file() and p.suffix.casefold()==".png":
            if not p.stem.isdecimal() or int(p.stem) in images:raise ValueError(f"Invalid/duplicate image number: {p}")
            images[int(p.stem)]=str(p.resolve())
    starts=[i for i in (0,1) if set(images)==set(range(i,i+len(ids)))]
    if len(starts)!=1:raise ValueError(f"Images need 2400 unique index numbers, found {len(images)}")
    mapping={k:images[i+starts[0]] for i,k in enumerate(ids)}
    rows=[dict(id=k,image=mapping[k],text=prompts[k],group=" ".join(prompts[k].casefold().split()),mos=orig[k]) for k in sorted(orig)]
    author=[]
    for name in ("train.csv","val.csv"):
        part=labels(labels_dir/"1"/name,"AIGCIQA2023","alignment")
        if any(k not in orig or not np.isclose(orig[k],v,rtol=1e-7,atol=1e-8) for k,v in part.items()):raise ValueError(f"Fold label mismatch: {name}")
        author.append(set(part))
    if author[0]&author[1] or author[0]|author[1]!=set(orig):raise ValueError("Original author fold is not partition")
    print(f"Image mapping verified: {len(mapping)}/2400; numeric start={starts[0]}",flush=True)
    print(f"lafite/042-2.png -> {mapping.get('lafite/042-2.png')}",flush=True)
    return rows,author

def split_rows(rows,author,seed,protocol):
    rng=np.random.default_rng(seed)
    def split(idx,frac):
        groups=defaultdict(list)
        for i in idx:groups[rows[i]["group"]].append(i)
        keys=sorted(groups);rng.shuffle(keys)
        if len(keys)<3:raise ValueError("Need enough caption groups")
        dev=[];goal=round(frac*len(idx))
        for k in keys[:-1]:
            dev.extend(groups[k])
            if len(dev)>=goal:break
        return sorted(set(idx)-set(dev)),sorted(dev)
    if protocol=="author":
        pool=[i for i,r in enumerate(rows) if r["id"] in author[0]]
        test=[i for i,r in enumerate(rows) if r["id"] in author[1]]
    else:
        pool,test=split(list(range(len(rows))),.2)
    fit,dev=split(pool,.2)
    gs=[{rows[i]["group"] for i in z} for z in (fit,dev,test)]
    if gs[0]&gs[1] or protocol=="prompt-disjoint" and (gs[0]&gs[2] or gs[1]&gs[2]):raise RuntimeError("Invalid prompt split")
    print(f"split={protocol}: fit/dev/test={len(fit)}/{len(dev)}/{len(test)}, shared fitting/test captions={len((gs[0]|gs[1])&gs[2])}",flush=True)
    return dict(fit=fit,dev=dev,test=test,shared_train_test_prompts=len((gs[0]|gs[1])&gs[2]))

def batches(rows,ids,batch,seed,epoch):
    groups=defaultdict(list)
    for i in ids:groups[rows[i]["group"]].append(i)
    rng=np.random.default_rng([seed,epoch]);chunks=[]
    for indices in groups.values():
        rng.shuffle(indices)
        chunks.extend(indices[i:i+batch] for i in range(0,len(indices),batch))
    rng.shuffle(chunks)
    return chunks
DATASET = "PKU-I2IQA"
IMAGE_COUNT = 1600
TRAIN_COUNT = 1280
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
HEADERS = {
    "id": {"generated_image", "generated_image_name", "image_name", "filename", "image", "img_name"},
    "text": {"text_prompt", "prompt", "text", "caption", "text_description", "text_prompts"},
    "quality": {"mos_q", "quality_mos", "mos_quality", "quality", "visual_quality"},
    "alignment": {"mos_c", "correspondence_mos", "mos_correspondence", "consistency_mos",
                  "mos_consistency", "mos_align", "consistency", "correspondence", "alignment"},
}
def filename(value):
    return str(value or "").strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def index_images(directory):
    paths = {}
    for path in sorted(directory.iterdir()):
        if path.suffix.casefold() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        key = path.name.casefold()
        if key in paths:
            raise ValueError(f"Duplicate generated-image filename: {path.name}")
        paths[key] = path.absolute()
    if len(paths) != IMAGE_COUNT:
        raise ValueError(f"{directory}: found {len(paths)} images, expected {IMAGE_COUNT}")
    return paths
AIG,AGI,I2I="AIGCIQA2023","AGIQA-3K","PKU-I2IQA"
NAMES=(AIG,AGI,I2I)
EXT={".png",".jpg",".jpeg",".webp",".bmp"}
TEXT_FIELDS=("prompt","prompts","caption","text","description","text_prompt","positive_prompt","text_prompts")

def normalized(x):return re.sub(r"[^a-z0-9]","",str(x).casefold())
def group(x):return " ".join(x.casefold().split())
def walk(root,depth=6):
    root=Path(root)
    if not root.is_dir():return
    seen=set()
    for directory,dirs,files in os.walk(root,followlinks=True):
        p=Path(directory);real=p.resolve()
        if real in seen:dirs.clear();continue
        seen.add(real)
        if len(p.relative_to(root).parts)>=depth:dirs.clear()
        dirs[:]=[d for d in dirs if not d.startswith((".","work_")) and d not in ("models","miniconda3","anaconda3","envs","__pycache__","checkpoints","features")]
        yield p,dirs,files

def csvrows(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:
        return [{str(k).strip().casefold():v for k,v in r.items() if k is not None} for r in csv.DictReader(f)]

def unique_dir(root,name):
    dirs=[p for p in Path(root).iterdir() if p.is_dir() and normalized(p.name)==normalized(name)]
    if len(dirs)!=1:raise FileNotFoundError(f"Expected one {name} in {root}: {dirs}")
    return dirs[0]

def agi_rows(root):
    # AGI convention used by actual previous successful run.
    raw=unique_dir(root/"Database",AGI);imgs=unique_dir(root/"Data",AGI)
    orig=labels(raw/"full.csv","AGIQA-3k","alignment")
    if len(orig)!=2982:raise ValueError(f"AGIQA expected 2982 labels, got {len(orig)}")
    def prompts(p):
        out={}
        for row in csvrows(p):
            k=str(row.get("name") or "").strip().replace("\\","/").casefold()
            text=next((str(row.get(f) or "").strip() for f in TEXT_FIELDS if str(row.get(f) or "").strip()),"")
            if k and text:
                if k in out and out[k]!=text:raise ValueError(f"Conflicting prompts {k}")
                out[k]=text
        return out
    pt=prompts(raw/"full.csv")
    if set(pt)!=set(orig):
        full=[]
        for folder in (raw,imgs):
            for p,_,fs in walk(folder):
                for fn in fs:
                    if Path(fn).suffix.casefold()!=".csv":continue
                    try:r=prompts(p/fn)
                    except (OSError,UnicodeError,ValueError):continue
                    if set(r)==set(orig):full.append(r)
        if not full or any(x!=full[0] for x in full[1:]):raise ValueError("AGI prompt mapping missing or ambiguous")
        pt=full[0]
    by=defaultdict(set);names={Path(k).name for k in orig}
    for p,_,fs in walk(imgs):
        for f in fs:
            if f.casefold() in names and Path(f).suffix.casefold() in EXT:by[f.casefold()].add((p/f).resolve())
    rows=[]
    for k,y in sorted(orig.items()):
        cand=by[Path(k).name]
        if len(cand)!=1:raise ValueError(f"AGI image ID {k}: {len(cand)} exact matches in {imgs}")
        rows.append(dict(id=k,image=str(next(iter(cand))),text=pt[k],group=group(pt[k]),mos=y))
    parts=[]
    for fn in ("train.csv","val.csv"):
        part=labels(raw/"1"/fn,"AGIQA-3k","alignment")
        if any(k not in orig or not np.isclose(orig[k],v,rtol=1e-7,atol=1e-8) for k,v in part.items()):raise ValueError(f"AGI fold labels mismatch: {fn}")
        parts.append(set(part))
    if parts[0]&parts[1] or parts[0]|parts[1]!=set(orig):raise ValueError("Invalid AGI author partition")
    print(f"AGIQA-3K: verified {len(rows)}/2982 labels, prompts, images and author fold",flush=True)
    return rows,parts

ALIASES={k:{normalized(a) for a in HEADERS[k]} for k in ("id","text","alignment")}
def image_candidates(root,explicit):
    if explicit:
        p=Path(explicit).expanduser()
        preferred=[p,p/"All",p/"Generated_image"/"All",p/"I2I"/"Generated_image"/"All"]
        roots=[x for x in preferred if x.is_dir()]
        if p.is_dir():roots.extend(d for d,_,_ in walk(p))
    else:
        roots=[]
        for base in (root/"Data",root/"Database"):
            for p,_,_ in walk(base):
                low="/".join(p.parts).casefold()
                if "i2i" in low or p.name.casefold()=="all" and p.parent.name.casefold()=="generated_image":roots.append(p)
    # Some prior installations put the unpacked I2I dataset outside DeltaRead/Data.
    # Search only paired Generated_image/All structure, not historical work folders.
    if not explicit:
        for base in (root,root.parent):
            for p,ds,_ in walk(base,depth=5):
                if p.name.casefold()=="generated_image":
                    roots.extend(p/d for d in ds if d.casefold()=="all")
    found={}
    for p in dict.fromkeys(roots):
        try:
            if not explicit and p.name.casefold() in ("reference","reference_image","ref","input_image"):continue
            xs=index_images(p)
            found[p.resolve()]=xs
        except (OSError,ValueError):continue
    if len(found)!=1:raise ValueError(f"I2I image folder not unique: {[str(x) for x in found]} (expected 1600 exact generated images; supply --i2i-data)")
    return next(iter(found.items()))

def annotation_records(path,images):
    path=Path(path)
    def sheets():
        if path.suffix.casefold()==".csv":
            with path.open(encoding="utf-8-sig",newline="") as f:yield ("CSV",list(csv.reader(f)))
        else:
            wb=load_workbook(path,read_only=True,data_only=True)
            try:
                for sh in wb:yield (sh.title,list(sh.values))
            finally:wb.close()
    combined={}
    for name,rows in sheets():
        for idx,header in enumerate(rows[:12]):
            norm=[normalized(x) for x in header]
            matches={k:[i for i,n in enumerate(norm) if n in aliases] for k,aliases in ALIASES.items()}
            if not all(len(v)==1 for v in matches.values()):continue
            cols={k:v[0] for k,v in matches.items()}
            mapping={}
            for row in rows[idx+1:]:
                if len(row)<=max(cols.values()):continue
                k=filename(row[cols["id"]])
                if k not in images:continue
                text=row[cols["text"]]
                if not isinstance(text,str) or not text.strip():raise ValueError(f"Missing I2I text prompt {k}")
                score=float(row[cols["alignment"]])
                if not math.isfinite(score):raise ValueError(f"Invalid I2I MOS_c {k}")
                entry=(text.strip(),score)
                if k in mapping and mapping[k]!=entry:raise ValueError(f"Conflicting I2I MOS/prompt {k}")
                mapping[k]=entry
            for key,entry in mapping.items():
                if key in combined and combined[key]!=entry:
                    raise ValueError(f"{path}: conflicting I2I annotation across sheets for {key}")
                combined[key]=entry
            break
    if set(combined)!=set(images):
        raise ValueError(f"{path}: matched {len(combined)}/{len(images)} I2I annotations (generated image, text prompt and MOS_c)")
    return combined

def i2i_rows(root,path=None,annotation=None,split_file=None,seed=31):
    directory,images=image_candidates(root,path)
    if annotation:candidates=[Path(annotation).expanduser()]
    else:
        candidates=[]
        # Use nearby dataset annotation files and dedicated I2I folders; avoid feature/results folders.
        bases=[directory.parent,directory.parent.parent]
        for base in (root/"Data",root/"Database"):
            if base.is_dir():bases.extend(p for p in base.iterdir() if p.is_dir() and "pku" in p.name.casefold())
        for base in dict.fromkeys(bases):
            if base.resolve()==root.resolve():continue
            for p,_,fs in walk(base,depth=3):
                candidates.extend(p/f for f in fs if Path(f).suffix.casefold() in {".csv",".xlsx",".xlsm"} and not f.startswith("~$"))
    valid=[]
    for p in dict.fromkeys(candidates):
        try:r=annotation_records(p,images);valid.append((p,r))
        except (OSError,ValueError,KeyError,TypeError,UnicodeError,IndexError):continue
        except Exception as e:print(f"I2I annotation ignored {p}: {e}",flush=True)
    if not valid or any(x[1]!=valid[0][1] for x in valid[1:]):
        raise ValueError(f"I2I no identical complete annotation map (image folder={directory}, matched files={[str(x[0]) for x in valid]}, candidates={[str(p) for p in list(dict.fromkeys(candidates))[:25]]}); supply --annotations")
    source,ann=valid[0]
    rows=[dict(id=k,image=str(images[k]),text=ann[k][0],group=group(ann[k][0]),mos=ann[k][1]) for k in sorted(images)]
    if len(rows)!=1600:raise ValueError("I2I count must match 1600")
    if split_file:
        old=load_json(Path(split_file))
        if old.get("seed")!=seed:raise ValueError("I2I split seed mismatch")
        parts=[]
        for name,count in (("train",1280),("test",320)):
            items=old[name]
            if len(items)!=count:raise ValueError("I2I split count mismatch")
            ids=[]
            for entry in items:
                k=entry["id"] if isinstance(entry,dict) else entry
                if k not in ann:raise ValueError(f"I2I invalid split ID {k}")
                if isinstance(entry,dict):
                    if "text" in entry and entry["text"]!=ann[k][0] or "alignment" in entry and not np.isclose(entry["alignment"],ann[k][1]):raise ValueError("I2I split annotation mismatch")
                ids.append(k)
            if len(set(ids))!=count:raise ValueError("I2I repeated IDs")
            parts.append(set(ids))
    else:
        order=np.random.default_rng(seed).permutation(len(rows));parts=[{rows[i]["id"] for i in order[:1280]},{rows[i]["id"] for i in order[1280:]}]
    if parts[0]&parts[1] or parts[0]|parts[1]!=set(images):raise ValueError("I2I split invalid")
    print(f"PKU-I2IQA: verified {len(rows)}/1600 generated images and prompt/MOS_c | image directory={directory} | annotation={source}",flush=True)
    return rows,parts

def make_plan(args,name):
    root=Path(args.root).expanduser().resolve()
    if name==AIG:rows,parts=data_rows(root)
    elif name==AGI:rows,parts=agi_rows(root)
    elif name==I2I:rows,parts=i2i_rows(root,args.i2i_data,args.annotations,args.i2i_split,args.seed)
    else:raise ValueError(f"Unknown dataset: {name}")
    split=split_rows(rows,parts,args.seed,args.split)
    print(f"{name}: fit/dev/test {len(split['fit'])}/{len(split['dev'])}/{len(split['test'])}",flush=True)
    records=[(row,Path(row["image"]).stat().st_size,Path(row["image"]).stat().st_mtime_ns) for row in rows]
    return dict(name=name,rows=rows,split=split,signature=digest([records,split]),seed=args.seed,protocol=args.split)
