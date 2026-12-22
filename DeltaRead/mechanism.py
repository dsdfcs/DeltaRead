"""Five mechanism experiments: concentration, low-rank readout, same-prompt gaps,
signed feature-source attribution, and the frozen original MLP attribution."""
import argparse, csv, hashlib, itertools, json, os, tempfile, gc
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata
from scipy.special import ndtr
from backbone import aligned_caption_length
import torch

SCOPES=("L18","L36","L18+L36")
KINDS=("direct","ours")
KS=(8,16,32,64,128,256)
KSET=(8,16,32,64,128)
ALPHAS=(0.,1e-6,1e-4,1e-3,1e-2,.1,1.,10.,100.)
EPS=1e-12
BLOCKS=("L18-T","L18-V","L18-D","L36-T","L36-V","L36-D")

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def stamp(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def atomic(p,fn,mode="w"):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode,dir=p.parent,delete=False,**({"encoding":"utf-8"} if mode=="w" else {})) as f:
        tmp=Path(f.name)
        try:fn(f);f.flush();os.fsync(f.fileno())
        except BaseException:tmp.unlink(missing_ok=True);raise
    os.replace(tmp,p)
def save(p,x):atomic(p,lambda f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False))
def progress(out,stage,**kw):
    save(out/"progress.json",dict(stage=stage,**kw))
    print("[PROGRESS]",stage,kw,flush=True)
def pear(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    a=a-a.mean();b=b-b.mean();d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d) if d else 0.
def corr(a,b):return [pear(a,b),pear(rankdata(a),rankdata(b))]
def norm(x):
    x=np.asarray(x,dtype=np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),EPS)
def load_kernels(out,plan,expect,paths,identity):
    p=out/"kernels.npz"
    if p.exists():
        with np.load(p,allow_pickle=False) as f:
            if str(f["identity"])!=identity:raise ValueError("Kernel identity mismatch; use a different output directory")
            return {(s,k):f[s+"_"+k] for s,k in itertools.product(SCOPES,KINDS)}
    chunks=[];n=len(plan["rows"])
    for path,off,end in paths:
        with np.load(path,allow_pickle=False) as f:
            if str(f["identity"])!=expect or not np.array_equal(f["ids"],np.arange(off,end)):
                raise ValueError(f"Bank ID mismatch: {path}")
            b=f["bank"]
            if b.shape!=(end-off,2,3,4096) or not np.isfinite(b[:,:,:3]).all():raise ValueError(f"Bad feature cache: {path}")
            chunks.append(b[:,:,:3].copy())
    bank=np.concatenate(chunks);del chunks
    ks={}
    for li,scope in enumerate(SCOPES[:2]):
        progress(out,"kernel",layer=scope)
        t,v,t0=(bank[:,li,i] for i in range(3))
        # Match original independent block L2 normalization, difference BEFORE normalization.
        u=norm(t);common=u@u.T;del u
        u=norm(v);common+=u@u.T;del u
        u=norm(t0);ks[(scope,"direct")]=common+u@u.T;del u
        u=norm(t-t0);ks[(scope,"ours")]=common+u@u.T;del u,common
    del bank
    for k in KINDS:ks[("L18+L36",k)]=ks[("L18",k)]+ks[("L36",k)]
    atomic(p,lambda f:np.savez(f,identity=np.array(identity),**{s+"_"+k:v for (s,k),v in ks.items()}),"wb")
    return ks

def pca(K,fit):
    """Dual PCA of centered FIT feature matrix; project all rows using FIT only."""
    fit=np.asarray(fit);ff=K[np.ix_(fit,fit)]
    mu=ff.mean(0);grand=float(mu.mean());ff=ff-mu[None,:]-mu[:,None]+grand
    eig,u=eigh((ff+ff.T)*.5,check_finite=True)
    order=np.argsort(eig)[::-1];eig=eig[order];u=u[:,order]
    keep=eig>max(float(eig[0])*1e-10,1e-12)
    s=np.sqrt(eig[keep]);u=u[:,keep]
    if len(s)<2:raise ValueError("Too few valid spectral modes")
    cross=K[:,fit];cross=cross-cross.mean(axis=1,keepdims=True)-mu[None,:]+grand
    z=(cross@u)/s
    err=np.max(np.abs(z[fit]-u*s))
    if err>max(1e-7,2e-6*s[0]):raise RuntimeError(f"FIT PCA reconstruction error {err}")
    return dict(s=s,u=u,z=z,error=float(err))

def alignment(model,yfit,k):
    y=yfit-yfit.mean();total=float(y@y)
    a=(model["u"][:,:k].T@y)**2/max(total,EPS)
    return a
def spectral_summary(m,yfit,rank):
    a=alignment(m,yfit,rank);e=m["s"][:rank]**2;e=e/e.sum()
    c=np.cumsum(a);v=np.cumsum(e)
    k50=np.flatnonzero(c>=.5);k80=np.flatnonzero(c>=.8)
    points={str(k):dict(label=float(c[k-1]),variance=float(v[k-1]),null=k/(len(yfit)-1))
        for k in sorted(set([min(rank,k) for k in KS]+[max(1,int(np.ceil(rank*f))) for f in (.1,.25,.5)]+[rank]))}
    return dict(rank=rank,native_rank=len(m["s"]),points=points,k50=int(k50[0]+1) if len(k50) else None,
        k80=int(k80[0]+1) if len(k80) else None,
        effective_label_rank=float(a.sum()**2/max(float(a@a),EPS)),alignment=a.tolist(),
        feature_variance=e.tolist(),fit_reconstruction_error=m["error"])

def coords(direction,spectrum,rank,white=False):
    # Standardize total FIT projected energy to one. Original scores in native directions.
    # Only singular values change in the factorial intervention, never mode ordering or U.
    s=direction["s"][:rank]
    donor=np.ones(rank) if white else spectrum["s"][:rank]
    scale=donor/np.linalg.norm(donor)*np.sqrt(len(direction["u"]))
    return direction["z"][:,:rank]/s[None,:]*scale[None,:]

def ridge(z,fit,dev,test,y):
    x=z[fit];yy=y[fit]-y[fit].mean()
    diag=(x*x).sum(0)/len(fit);b=x.T@yy/len(fit);scale=max(float(diag.mean()),EPS)
    # FIT PCA columns are orthogonal, even after spectrum swapping.
    best=None
    for a in ALPHAS:
        w=b/(diag+a*scale);pv=z[dev]@w+y[fit].mean();m=corr(y[dev],pv)
        val=(sum(m)/2,a)
        if best is None or val>best[0]:best=(val,w,m)
    val,w,m=best;p=z[test]@w+y[fit].mean()
    return dict(metric=corr(y[test],p),dev=m,alpha=val[1],pred=p.tolist())
def full_stage(ks,fit,dev,test,y,scope):
    models={k:pca(ks[(scope,k)],fit) for k in KINDS};r=min(len(m["s"]) for m in models.values())
    ans=dict(rank=r,n_fit=len(fit),scope=scope,alignment={k:spectral_summary(m,y[fit],r) for k,m in models.items()},ridge={})
    for k,m in models.items():
        ans["ridge"][k]={}
        for kind in ("native","white"):
            ans["ridge"][k][kind]={str(j):ridge(coords(m,m,j,white=kind=="white"),fit,dev,test,y) for j in sorted(set([v for v in KS if v<=r]+[r]))}
    return ans
def pairs(rows,test,high_low=False):
    """All unordered same-prompt pairs. Lexical ID orientation or MOS high/low."""
    groups={}
    for j,i in enumerate(test):groups.setdefault(rows[i]["group"],[]).append(j)
    a=[];b=[];g=[];y=np.asarray([rows[i]["mos"] for i in test],dtype=float)
    for name,idx in sorted(groups.items()):
        ordered=sorted(idx,key=lambda j:str(rows[test[j]]["id"]))
        for i,j in itertools.combinations(ordered,2):
            if high_low:
                if y[i]==y[j]:continue
                if y[i]<y[j]:i,j=j,i
            a.append(i);b.append(j);g.append(str(name))
    if not a:raise ValueError("No same-prompt TEST pairs")
    return dict(a=np.array(a,dtype=int),b=np.array(b,dtype=int),group=np.array(g),y=y,npairs=len(a))
def symcorr(y,p):
    """Mirror signs so the arbitrary ordering of unordered pairs cannot change correlations."""
    return corr(np.r_[y,-y],np.r_[p,-p])
def pair_delta(v,p):return np.asarray(v)[p["a"]]-np.asarray(v)[p["b"]]
def pmetrics(y,p):
    r=symcorr(y,p);nonzero=np.abs(y)>0
    acc=float(np.mean((y[nonzero]*p[nonzero]>0)+.5*(p[nonzero]==0))) if nonzero.any() else None
    return dict(plcc=r[0],srcc=r[1],accuracy=acc)
def group_draws(g,n=500):
    clusters=[np.flatnonzero(g==k) for k in np.unique(g)]
    rng=np.random.default_rng(904)
    return [np.concatenate([clusters[k] for k in rng.integers(len(clusters),size=len(clusters))]) for _ in range(n)]
def interval(v):
    a=np.asarray([x for x in v if x is not None],dtype=float)
    return np.percentile(a,[2.5,97.5],axis=0).T.tolist() if len(a) else None
def share(y,components):
    dots=np.asarray(components).T@y;den=float(dots.sum())
    return dots/den if abs(den)>1e-12 else None
def safe_ratio(n,d):return float(n/d) if abs(d)>1e-12 else None
def signed_share(y,main,total):return safe_ratio(float(y@main),float(y@total))

def load_blocks(plan,expect,paths):
    parts=[[] for _ in BLOCKS]
    for path,off,end in paths:
        with np.load(path,allow_pickle=False) as f:
            if str(f["identity"])!=expect or not np.array_equal(f["ids"],np.arange(off,end)):raise ValueError("Cache identity/IDs changed")
            b=f["bank"]
            if b.shape!=(end-off,2,3,4096) or not np.isfinite(b[:,:,:3]).all():raise ValueError("Invalid bank")
            for j in range(2):
                for l,source in enumerate((b[:,j,0],b[:,j,1],b[:,j,0]-b[:,j,2])):
                    parts[3*j+l].append(norm(source))
    return [np.concatenate(q,axis=0) for q in parts]

def s6(full,plan,test,p,out):
    rows=plan["rows"];yd=pair_delta(p["y"],p);draws=group_draws(p["group"])
    ans={}
    for k in sorted(map(int,full["ridge"]["ours"]["native"])):
        # Include the 256/full-rank boundary from S2 too, not just previously favorable k.
        pred={m:np.asarray(full["ridge"][m]["native"][str(k)]["pred"]) for m in KINDS}
        for m,v in pred.items():
            if len(v)!=len(test) or not np.allclose(corr(p["y"],v),full["ridge"][m]["native"][str(k)]["metric"],atol=1e-7):
                raise ValueError("Saved S2 prediction does not reproduce recorded metric")
        dd={m:pair_delta(v,p) for m,v in pred.items()}
        obs={m:pmetrics(yd,v) for m,v in dd.items()}
        diff=np.array(symcorr(yd,dd["ours"]))-np.array(symcorr(yd,dd["direct"]))
        bs=[np.array(symcorr(yd[j],dd["ours"][j]))-np.array(symcorr(yd[j],dd["direct"][j])) for j in draws]
        ans[str(k)]=dict(metrics=obs,delta=diff.tolist(),ci=interval(bs))
        print(f"[S6] k={k}: direct={obs['direct']['plcc']:.4f} ours={obs['ours']['plcc']:.4f}",flush=True)
    save(out/"S6.json",dict(n_pairs=p["npairs"],n_prompts=len(np.unique(p["group"])),n_ties=int((yd==0).sum()),results=ans))
    def store(f):
        w=csv.writer(f);w.writerow(["group","id_a","id_b","mos_difference"])
        w.writerows((g,rows[test[i]]["id"],rows[test[j]]["id"],v) for i,j,g,v in zip(p["a"],p["b"],p["group"],yd))
    atomic(out/"S6_pairs.csv",store)

def basis(blocks,fit,pc,indices):
    """Recover exact right singular directions in original six-block input coordinates."""
    indices=np.asarray(indices,dtype=int);u=pc["u"][:,indices];s=pc["s"][indices]
    vs=[];zbs=[];means=[]
    for x in blocks:
        mu=x[fit].mean(0);v=(x[fit]-mu).T@u/s
        vs.append(v);zbs.append((x-mu)@v);means.append(mu)
    z=sum(zbs)
    orth=sum(v.T@v for v in vs)
    err=float(np.max(np.abs(z-pc["z"][:,indices])))
    if not np.allclose(orth,np.eye(len(indices)),atol=3e-6,rtol=3e-6) or err>1e-5:
        raise RuntimeError(f"Right-basis recovery failed: max score error {err}")
    return dict(vs=vs,zbs=zbs,z=z,means=means,indices=indices,reconstruction_error=err)

def s7(full,pc,bs,fit,dev,test,y,p,out,ks):
    dy=pair_delta(y[test],p);draws=group_draws(p["group"]);ans={}
    for k in ks:
        original=full["ridge"]["ours"]["native"][str(k)]
        # S2 native scales retained PCA scores by this common scalar.
        scale=np.sqrt(len(fit))/np.linalg.norm(pc["s"][:k])
        z=bs["z"][:,:k]*scale
        x=z[fit];yy=y[fit]-y[fit].mean();d=(x*x).mean(0);a=original["alpha"]
        w=(x.T@yy/len(fit))/(d+a*d.mean())
        vals=np.stack([z_b[:,:k]@(scale*w) for z_b in bs["zbs"]],axis=1)
        pred=vals.sum(1)+y[fit].mean();err=float(np.max(np.abs(pred[test]-np.asarray(original["pred"]))))
        if err>2e-5:raise RuntimeError(f"S7 reconstruction of saved S2 prediction fails at k={k}: {err}")
        dv=vals[test][p["a"]]-vals[test][p["b"]]
        shares=share(dy,dv)
        if shares is None:raise RuntimeError("No positive/negative covariance denominator")
        if not np.isclose(shares.sum(),1):raise RuntimeError("Additive covariance shares do not sum to one")
        ci=interval([share(dy[j],dv[j]) for j in draws])
        combined=interval([signed_share(dy[j],dv[j,2]+dv[j,5],dv[j].sum(1)) for j in draws])
        ans[str(k)]=dict(reconstruction_error=err,total=pmetrics(dy,dv.sum(1)),
            blocks={name:dict(metric=symcorr(dy,dv[:,j]),signed_cov_share=float(shares[j]),ci95=ci[j] if ci else None) for j,name in enumerate(BLOCKS)},
            delta_total_share=float(shares[2]+shares[5]),delta_total_ci95=combined)
        atomic(out/"S7_pairs"/f"k{k}.npz",lambda f:np.savez(f,ids_a=test[p["a"]],ids_b=test[p["b"]],y=dy,contrib=dv),"wb")
        print(f"[S7] k={k}: delta covariance share={shares[2]+shares[5]:.4f}, reconstruction MAE bound={err:.3g}",flush=True)
    save(out/"S7.json",ans)

class FrozenHead:
    def __init__(self,source,plan,blocks,fit,test,out):
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","4")))
        ck=torch.load(source/"best_adapter_and_head.pt",map_location="cpu",weights_only=True)["head"]
        if set(ck)!=set(("net.0.weight","net.0.bias","net.2.weight","net.2.bias")):raise ValueError("Unexpected original MLP keys")
        w=ck["net.0.weight"].double().numpy();self.b=ck["net.0.bias"].double().numpy()
        self.w2=ck["net.2.weight"].double().numpy().reshape(-1);self.b2=float(ck["net.2.bias"].item())
        dim=[x.shape[1] for x in blocks]
        if w.shape!=(len(self.b),sum(dim)) or len(self.w2)!=len(self.b):raise ValueError("Original head dimensions differ")
        self.w=np.split(w,np.cumsum(dim)[:-1],axis=1)
        settings=read(source/"settings.json");self.mu=float(settings["mos_mean"]);self.sd=float(settings["mos_std"])
        y=np.array([r["mos"] for r in plan["rows"]])
        if not np.isclose(self.mu,y[fit].mean(),atol=1e-5) or not np.isclose(self.sd,y[fit].std(),atol=1e-5):
            raise ValueError("Original score standardization differs")
        if self.sd<=0:raise ValueError("Invalid MOS scaling")
        self.parts=[x@wb.T for x,wb in zip(blocks,self.w)]
        self.pre=sum(self.parts)+self.b
        self.pred=self.score(self.pre)
        # The true original head must reproduce its saved independent TEST predictions.
        with (source/"test_predictions.csv").open(encoding="utf-8",newline="") as f:r=list(csv.DictReader(f))
        if len(r)!=len(test):raise ValueError("Source predictions have wrong length")
        for i,v in zip(test,r):
            if str(plan["rows"][i]["id"])!=v["id"] or not np.isclose(y[i],float(v["mos"]),atol=1e-7):raise ValueError("Source TEST IDs/MOS changed")
        ref=np.array([float(v["prediction"]) for v in r]);err=(self.pred[test]-ref)/self.sd
        orig=corr(y[test],ref);now=corr(y[test],self.pred[test])
        passed=bool(np.sqrt(np.mean(err**2))<=.02 and np.max(np.abs(err))<=.10 and np.max(np.abs(np.subtract(orig,now)))<=.01)
        check=dict(passed=passed,normalized_rmse=float(np.sqrt(np.mean(err**2))),max_normalized_error=float(np.max(np.abs(err))),original=orig,from_bank=now)
        save(out/"S8_head_check.json",check)
        print("[S8 ORIGINAL HEAD CHECK]",check,flush=True)
        if not passed:raise RuntimeError("Original head predictions do not match cached features closely enough; S6/S7 preserved, S8 blocked")
    def score(self,pre):return (pre*ndtr(pre))@self.w2*self.sd+self.b2*self.sd+self.mu
def head_slope(pre,delta):
    """Exact mean GELU gradient along affine path (stable near zero)."""
    g=lambda x:x*ndtr(x)
    phi=np.exp(-pre**2/2)/np.sqrt(2*np.pi)
    slope=ndtr(pre)+pre*phi
    np.divide(g(pre+delta)-g(pre),delta,out=slope,where=np.abs(delta)>1e-7)
    return slope

def split_path(head,pre,updates):
    """Contribution of each of the six blocks along the SAME linear path."""
    delta=sum(updates)
    w=head_slope(pre,delta)*head.w2[None,:]*head.sd
    vals=np.column_stack([np.sum(u*w,axis=1) for u in updates])
    change=head.score(pre+delta)-head.score(pre)
    err=float(np.max(np.abs(vals.sum(1)-change)))
    if err>1e-7:raise RuntimeError(f"Integrated contribution does not reconstruct head change: {err}")
    return vals,change,err

def projected_updates(head,bs,a,b,indices):
    indices=np.array(indices,dtype=int)
    coeff=bs["z"][a][:,indices]-bs["z"][b][:,indices]
    v=[x[:,indices] for x in bs["vs"]]
    wv=[x.T@w.T for x,w in zip(v,head.w)]
    return coeff,v,wv
def s10_numeric(head,bs,blocks,test,p,ks=KSET,chunk=256):
    """Integrated gradients for S8 projected movement in both contexts; full natural path too."""
    a=test[p["a"]];b=test[p["b"]]
    gap=head.pred[a]-head.pred[b]
    for k in list(ks)+["full"]:
        vals=[];main=[];errors=[]
        for off in range(0,len(a),chunk):
            end=min(off+chunk,len(a));ii=a[off:end];jj=b[off:end]
            if k=="full":
                up=[h[ii]-h[jj] for h in head.parts]
            else:
                co,_,wv=projected_updates(head,bs,ii,jj,np.arange(k))
                up=[co@w for w in wv]
            d=sum(up)
            low,dl,el=split_path(head,head.pre[jj],up)
            high,dh,eh=split_path(head,head.pre[ii]-d,up)
            val=.5*(low+high);expected=.5*(dl+dh)
            # S8 exact finite-difference formula evaluated independently.
            ref=.5*((head.score(head.pre[jj]+d)-head.pred[jj])+
                    (head.pred[ii]-head.score(head.pre[ii]-d)))
            err=max(el,eh,float(np.max(np.abs(val.sum(1)-ref))))
            if err>1e-7:raise RuntimeError(f"S10 {k}: path mismatch {err}")
            if k=="full" and np.max(np.abs(ref-gap[off:end]))>1e-7:raise RuntimeError("Full path does not reconstruct natural score gap")
            vals.append(val);main.append(ref);errors.append(err)
        yield str(k),np.concatenate(vals),np.concatenate(main),gap,max(errors)
def report_ci(v):return interval(v) if v else None
def s10(head,bs,blocks,test,p,out):
    dy=pair_delta(p["y"],p);draws=group_draws(p["group"]) if len(np.unique(p["group"]))>=2 else []
    rows={}
    for k,c,main,gap,err in s10_numeric(head,bs,blocks,test,p):
        ss=share(dy,c)
        ci=report_ci([s for j in draws if (s:=share(dy[j],c[j])) is not None])
        d=c[:,2]+c[:,5]
        combined=signed_share(dy,d,main)
        delta_ci=report_ci([v for j in draws if (v:=signed_share(dy[j],d[j],main[j])) is not None])
        total=signed_share(dy,main,gap)
        total_ci=report_ci([v for j in draws if (v:=signed_share(dy[j],main[j],gap[j])) is not None])
        rows[k]=dict(reconstruction_error=err,main_metrics=pmetrics(dy,main),original_metrics=pmetrics(dy,gap),
           main_share_of_original=total,main_share_ci95=total_ci,delta_share=combined,delta_ci95=delta_ci,
           blocks={name:dict(mean_score_change=float(c[:,i].mean()),signed_cov_share=float(ss[i]) if ss is not None else None,
                         ci95=ci[i] if ci is not None else None,metrics=pmetrics(dy,c[:,i])) for i,name in enumerate(BLOCKS)})
        if ss is not None and abs(float(ss.sum())-1)>1e-8:raise RuntimeError("S10 covariance sum mismatch")
        print(f"[S10] k={k} reconstruction={err:.2g} delta_share={combined} original_share={total}",flush=True)
        atomic(out/"S10_pairs"/f"k{k}.npz",lambda f:np.savez(f,ids_high=test[p["a"]],ids_low=test[p["b"]],mos_gap=dy,group=p["group"],
                   contributions=c,projected_effect=main,original_gap=gap),"wb")
    save(out/"S10.json",dict(n_pairs=len(dy),n_prompts=len(np.unique(p["group"])),results=rows))

def prepare_tokens(enc,caps,images=None):
    if hasattr(enc,"prepare_view"):
        inputs,pos,ids=enc.prepare_view(caps,images)
        return inputs.to(enc.device),pos,ids
    inputs=enc.processor(text=[enc.render(c,images is not None) for c in caps],
                         padding=True,return_tensors="pt",**({"images":images} if images is not None else {})).to(enc.device)
    pos=[];words=[]
    for ids in inputs["input_ids"].tolist():
        start=max(i for i,v in enumerate(ids) if v==enc.system_markers["<|im_start|>"])
        end=next(i for i in range(start+1,len(ids)) if ids[i]==enc.system_markers["<|im_end|>"])
        left=start+1
        if images is not None:left=max(i for i in range(left,end) if ids[i]==enc.system_markers["<|vision_end|>"])+1
        pos.append(list(range(left,end)));words.append(ids[left:end])
    return inputs,pos,words
def read_tokens(enc,inputs,pos,visual):
    mid=[]
    def hook(_m,_i,o):mid.append(o[0] if isinstance(o,tuple) else o)
    h=enc.model.language_model.layers[enc.mid_layer-1].register_forward_hook(hook)
    try:
        output=enc.model(**inputs,use_cache=False,return_dict=True)
    finally:h.remove()
    if len(mid)!=1:raise RuntimeError("Expected original middle-layer forward once")
    states=[mid[0],output.last_hidden_state]
    tokens=[torch.stack([s[i,p].float() for s in states]) for i,p in enumerate(pos)]
    vis=[torch.stack([s[i,inputs["input_ids"][i]==enc.image_id].float().mean(0) for s in states]) for i in range(len(pos))] if visual else None
    if vis is not None and not all(torch.isfinite(v).all() for v in vis):raise RuntimeError("Missing visual tokens")
    return tokens,vis

def extract_tokens(enc,caps,imgs):
    j,jp,ji=prepare_tokens(enc,caps,imgs);p,pp,pi=prepare_tokens(enc,caps)
    ns=[aligned_caption_length(c,x,y) for c,x,y in zip(caps,ji,pi)]
    jp=[x[-n:] for x,n in zip(jp,ns)];pp=[x[-n:] for x,n in zip(pp,ns)];ids=[x[-n:] for x,n in zip(ji,ns)]
    text,vis=read_tokens(enc,j,jp,True);pure,_=read_tokens(enc,p,pp,False)
    pooled=torch.stack([torch.stack([t.mean(1),v,t0.mean(1),t.mean(1)-t0.mean(1)],dim=1) for t,v,t0 in zip(text,vis,pure)])
    # order [B,2,4,D] = T,V,T0,delta. Raw differences computed before normalization.
    return pooled,text,pure,ids


def extract_bank(plan,cfg,info,source,out,batch):
    import torch
    import torch.nn.functional as F
    from train import setup,view
    from model import load_state,features
    from backbone import aligned_caption_length
    rows=plan["rows"];n=len(rows);bank_dir=out/"bank";bank_dir.mkdir(parents=True,exist_ok=True)
    identity=stamp(dict(plan=plan,config=cfg,model=info,checkpoint_sha=sha(source/"best_adapter_and_head.pt"),
        extractor=sha(Path(__file__)),batch=batch))
    idfile=out/"bank_identity.json"
    if idfile.exists() and read(idfile)!=dict(identity=identity,batch=batch):raise RuntimeError("Bank identity changed; use a new output")
    save(idfile,dict(identity=identity,batch=batch))
    paths=[];enc=None
    for off in range(0,n,batch):
        end=min(n,off+batch);ix=list(range(off,end));path=bank_dir/f"{off:06d}.npz"
        if not path.exists():
            if enc is None:
                enc,adapters,head,_,_=setup(info,cfg,"ours")
                load_state(adapters,head,torch.load(source/"best_adapter_and_head.pt",map_location="cpu",weights_only=True))
                enc.model.eval().requires_grad_(False);head.eval()
            with torch.no_grad():
                caps,images=view(rows,ix,enc)
                pooled,hs,hs0,tokenids=extract_tokens(enc,caps,images)
                blocks=[]
                for j,(h,h0,ids) in enumerate(zip(hs,hs0,tokenids)):
                    if h.shape!=h0.shape or len(ids)!=h.shape[1]:raise RuntimeError("Token alignment mismatch")
                    decoded=enc.processor.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    if " ".join(decoded.split())!=" ".join(caps[j].split()):raise RuntimeError("Incomplete caption alignment")
                    # Original bank's first three channels; the unused token hybrids are omitted.
                    t,t0=h.float().mean(1),h0.float().mean(1)
                    if not torch.allclose(torch.stack((t,t0),1),pooled[j][:,[0,2],:],atol=3e-5,rtol=3e-3):raise RuntimeError("Token mean mismatch")
                    blocks.append(torch.stack([t,pooled[j,:,1],t0],dim=1))
                b=torch.stack(blocks)
                if off==0 or not (out/"readout_check.json").exists():
                    expected=features(enc,caps,images,"ours")
                    got=F.normalize(torch.stack([b[:,:,0],b[:,:,1],b[:,:,0]-b[:,:,2]],dim=2).flatten(1,2).float(),dim=-1,eps=1e-12)
                    if not torch.allclose(expected,got,atol=3e-5,rtol=3e-3):raise RuntimeError("Feature readout differs from original checkpoint")
                    save(out/"readout_check.json",dict(checked=True,max_error=float((expected-got).abs().max()),layers=[18,36]))
                b=b.cpu().numpy()
                if not np.isfinite(b).all():raise RuntimeError("Nonfinite features")
                atomic(path,lambda f:np.savez(f,identity=np.array(identity),ids=np.array(ix),bank=b),"wb")
        with np.load(path,allow_pickle=False) as f:
            if str(f["identity"])!=identity or f["ids"].tolist()!=ix or f["bank"].shape!=(end-off,2,3,4096):
                raise RuntimeError(f"Invalid bank chunk: {path}")
        paths.append((path,off,end))
        if off==0 or off//batch%20==0 or end==n:print(f"[BANK] {end}/{n}",flush=True)
    if not read(out/"readout_check.json").get("checked"):raise RuntimeError("Missing readout verification")
    if enc is not None:del enc,adapters,head
    gc.collect();torch.cuda.empty_cache()
    return identity,paths

def main():
    from backbone import model_info,detect_family
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True,help="Seed31 Qwen8B Ours training directory")
    p.add_argument("--plan",type=Path,help="Original split (default: source/plan.json)")
    p.add_argument("--config",type=Path,help="Original config (default: source/config.json or packaged config)")
    p.add_argument("--model",type=Path,help="Override local model path")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch",type=int,default=4,help="Feature extraction batch size")
    a=p.parse_args();source=a.source;out=a.out;out.mkdir(parents=True,exist_ok=True)
    settings=read(source/"settings.json")
    plan=read(a.plan or source/"plan.json")
    cfg=read(a.config or (source/"config.json" if (source/"config.json").exists() else Path(__file__).with_name("config.json")))
    cfg=cfg.get("training",cfg)
    model=a.model or Path(settings["model"])
    info=model_info(model,detect_family(model))
    if cfg["seed"]!=31 or settings.get("seed")!=31 or settings.get("variant","ours")!="ours" or info["family"]!="qwen" or (info["depth"],info["width"])!=(36,4096):
        raise ValueError("Five mechanism tables use Qwen3-VL-8B, Seed31, Ours")
    if settings.get("data_signature")!=plan["signature"] or settings.get("dataset")!=plan["name"]:
        raise ValueError("Source experiment and plan mismatch")
    if settings.get("model_info") and settings["model_info"]["stamp"]!=info["stamp"]:raise ValueError("Source backbone stamp mismatch")
    if any(settings.get(k)!=v for k,v in cfg.items() if k in read(Path(__file__).with_name("config.json"))):raise ValueError("Source training configuration differs")
    fit,dev,test=(np.array(plan["split"][k],dtype=int) for k in ("fit","dev","test"))
    if not np.array_equal(np.sort(np.concatenate((fit,dev,test))),np.arange(len(plan["rows"]))):raise ValueError("Invalid data partition")
    for f in ("fit","dev","test"):
        if read(source/"split.json")[f]!=[plan["rows"][i]["id"] for i in plan["split"][f]]:raise ValueError("Historical split IDs differ")
    if a.batch<1:raise ValueError("Batch must be positive")
    y=np.array([r["mos"] for r in plan["rows"]],dtype=float)
    expect,paths=extract_bank(plan,cfg,info,source,out,a.batch)
    identity=stamp(dict(bank=expect,files=[(path.name,sha(path)) for path,_,_ in paths]))
    ks=load_kernels(out,plan,expect,paths,identity)
    full=None
    for scope in SCOPES:
        full=full_stage(ks,fit,dev,test,y,scope)
        save(out/("spectral_"+scope+".json"),full)
        print(scope,{m:full["alignment"][m]["k50"] for m in KINDS},flush=True)
    # full is now the fused representation. All ranks, including unfavorable ones,
    # are retained in S1/S2 and S6; the attribution protocol uses fixed k<=128.
    save(out/"S1.json",{scope:read(out/("spectral_"+scope+".json"))["alignment"] for scope in SCOPES})
    save(out/"S2.json",full["ridge"])
    p0=pairs(plan["rows"],test);ph=pairs(plan["rows"],test,True)
    if ph["npairs"]<4 or len(np.unique(ph["group"]))<2:raise ValueError("Too few same-prompt pairs; S1/S2 retained")
    s6(full,plan,test,p0,out)
    blocks=load_blocks(plan,expect,paths)
    pc=pca(ks[("L18+L36","ours")],fit)
    if full["rank"]<max(KSET):raise ValueError("Insufficient rank for attribution")
    bs=basis(blocks,fit,pc,np.arange(max(KSET)))
    s7(full,pc,bs,fit,dev,test,y,p0,out,KSET)
    head=FrozenHead(source,plan,blocks,fit,test,out)
    s10(head,bs,blocks,test,ph,out)
    print("Five mechanism experiments complete (S1, S2, S6, S7, S10).",flush=True)

if __name__=="__main__":main()
