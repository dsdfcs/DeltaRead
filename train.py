"""Train DeltaRead, or evaluate a source checkpoint on another dataset."""
import argparse, os, random
from pathlib import Path
import numpy as np
import torch
from data import batches, make_plan, NAMES
from backbone import load_encoder, model_info, detect_family
from model import attach_adapters, disabled, features, ScoreHead, losses, adapter_state, load_state, VARIANTS, weights, is_frozen
from data import dump_json, dump_csv, load_json
from data import scores
from types import SimpleNamespace

def view(rows, ids, enc):
    items=[rows[i] for i in ids]
    return [r["text"] for r in items], enc.images_for(items)

def compute_batch(rows, ids, enc, adapters, head, target, beta, variant,cfg=None):
    caps,images=view(rows,ids,enc)
    if len({rows[i]["group"] for i in ids})!=1:raise RuntimeError("Gap loss requires same-description batch")
    with torch.no_grad(), disabled(adapters):
        z0=features(enc,caps,images,variant)
    z=features(enc,caps,images,variant)
    return losses(z,z0,head(z),target[ids],beta=beta,gap_weight=weights(variant,cfg)[0],anchor_weight=weights(variant,cfg)[1])

@torch.no_grad()
def evaluate(rows, ids, enc, head, mu, sigma, batch, variant):
    head.eval();preds=[]
    for off in range(0,len(ids),batch):
        caps,images=view(rows,ids[off:off+batch],enc)
        preds.extend((head(features(enc,caps,images,variant))*sigma+mu).cpu().tolist())
        if off and off//batch%50==0:print(f"Evaluation {off}/{len(ids)}",flush=True)
    y=np.array([rows[i]["mos"] for i in ids],np.float64);pred=np.array(preds,np.float64)
    if not np.isfinite(pred).all():raise ValueError("Nonfinite predictions")
    return scores(y,pred,[rows[i]["group"] for i in ids]),pred

def save_state(state,path):
    tmp=path.with_suffix(".tmp");torch.save(state,tmp);os.replace(tmp,path)

def save_metrics(out, rows, ids, metrics, pred, meta):
    dump_csv(out/"test_predictions.csv",["id","group","mos","prediction"],
        ((rows[i]["id"],rows[i]["group"],rows[i]["mos"],float(p)) for i,p in zip(ids,pred)))
    dump_json(out/"test_metrics.json",{**meta,**metrics})
    print(f"TEST: PLCC={metrics['plcc']:.4f} SRCC={metrics['srcc']:.4f} | n={metrics['n']} | {meta}",flush=True)
    print("COMPLETE",flush=True)

def setup(info,cfg,variant):
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"]);np.random.seed(cfg["seed"]);random.seed(cfg["seed"])
    enc,observed=load_encoder(info,"cuda",cfg["side"],cfg)
    adapters=attach_adapters(enc,rank=cfg.get("lora_rank",8),alpha=cfg["alpha"],last_layers=cfg.get("lora_last_layers",4))
    head=ScoreHead(enc.hidden_size,variant,hidden=cfg.get("head_hidden",128)).to("cuda")
    trainable=[p for p in enc.model.parameters() if p.requires_grad]
    if len(adapters)!=2*cfg.get("lora_last_layers",4) or len(trainable)!=4*cfg.get("lora_last_layers",4):raise RuntimeError("Unexpected trainable backbone parameters")
    if is_frozen(variant):
        for a in adapters.values():
            a.requires_grad_(False);a.enabled=False
        trainable=[]
    print(f"Middle={enc.mid_layer}, final={info['depth']}, variant={variant}, adapters={list(adapters)}",flush=True)
    print(f"Trainable LoRA={sum(p.numel() for p in trainable):,}, head={sum(p.numel() for p in head.parameters()):,}",flush=True)
    return enc,adapters,head,trainable,observed

def train(plan,info,cfg,variant,out):
    rows,split=plan["rows"],plan["split"]
    enc,adapters,head,params,observed=setup(info,cfg,variant)
    opt=torch.optim.AdamW([{"params":params,"lr":cfg["lora_lr"]},{"params":head.parameters(),"lr":cfg["head_lr"]}],weight_decay=cfg.get("weight_decay",.01))
    y=torch.tensor([r["mos"] for r in rows],device="cuda",dtype=torch.float32)
    mu=y[split["fit"]].mean();sigma=y[split["fit"]].std(unbiased=False).clamp_min(1e-6)
    target=(y-mu)/sigma
    # Validate real gradients on the first actual training step, not a separate
    # forward which might change RNG or initialization.
    settings=dict(cfg,model=info["requested"],family=info["family"],dataset=plan["name"],variant=variant,
        data_signature=plan["signature"],model_info=observed,mid_layer=enc.mid_layer,last_layer=info["depth"],
        lora_rank=cfg.get("lora_rank",8),lora_modules=list(adapters),gap_weight=weights(variant,cfg)[0],anchor_weight=weights(variant,cfg)[1],weight_decay=cfg.get("weight_decay",.01),
        mos_mean=float(mu),mos_std=float(sigma),actual_split_protocol=plan.get("protocol",cfg["split"]))
    dump_json(out/"settings.json",settings)
    dump_json(out/"split.json",{**{k:[rows[i]["id"] for i in split[k]] for k in ("fit","dev","test")},
        "shared_train_test_prompts":split["shared_train_test_prompts"]})
    best=-float("inf");best_epoch=0;curve=[];start=0
    resume_file=out/"epoch_resume.pt"
    if resume_file.is_file():
        resume=torch.load(resume_file,map_location="cpu",weights_only=False)
        if resume["signature"]!=plan["signature"] or resume["model_stamp"]!=info["stamp"] or resume["cfg"]!=cfg or resume["variant"]!=variant:
            raise RuntimeError("Resume configuration changed")
        load_state(adapters,head,resume["state"]);opt.load_state_dict(resume["optimizer"])
        start=resume["epoch"];best=resume["best"];best_epoch=resume["best_epoch"];curve=resume["curve"];save_state(resume["best_state"],out/"best_adapter_and_head.pt");dump_json(out/"validation_curve.json",curve)
        torch.set_rng_state(resume["torch_rng"]);torch.cuda.set_rng_state(resume["cuda_rng"])
        random.setstate(resume["python_rng"]);np.random.set_state(resume["numpy_rng"])
        print(f"Resuming at epoch {start+1}",flush=True)
    for epoch in range(start,cfg["epochs"]):
        head.train();total=np.zeros(4,np.float64);seen=0
        chunks=batches(rows,split["fit"],cfg["batch"],cfg["seed"],epoch)
        for step,ids in enumerate(chunks,1):
            opt.zero_grad(set_to_none=True)
            loss,parts=compute_batch(rows,ids,enc,adapters,head,target,cfg["beta"],variant,cfg)
            if not bool(torch.isfinite(loss)):raise RuntimeError("Nonfinite training loss")
            loss.backward()
            if epoch==0 and step==1 and not is_frozen(variant):
                bn=sum(float(a.B.grad.norm()) for a in adapters.values() if a.B.grad is not None)
                if not np.isfinite(bn) or bn<=0:raise RuntimeError("No effective LoRA gradient in selected feature path")
                print(f"Real-weight gradient check PASSED | LoRA B grad norm={bn:.6g}",flush=True)
            torch.nn.utils.clip_grad_norm_(params+list(head.parameters()),cfg.get("grad_clip",1.),error_if_nonfinite=True)
            opt.step()
            total+=len(ids)*np.array([float(loss.detach()),float(parts["score"].detach()),
                      float(parts["gap"].detach()),float(parts["anchor"].detach())]);seen+=len(ids)
            if step%20==0 or step==len(chunks):
                print(f"epoch {epoch+1}/{cfg['epochs']} | batch {step}/{len(chunks)} | loss={total[0]/seen:.5f}",flush=True)
        dev,_=evaluate(rows,split["dev"],enc,head,mu,sigma,cfg["eval_batch"],variant)
        obj=(dev["plcc"]+dev["srcc"])/2
        curve.append(dict(epoch=epoch+1,loss=total[0]/seen,score_loss=total[1]/seen,gap_loss=total[2]/seen,
                          anchor_loss=total[3]/seen,dev_plcc=dev["plcc"],dev_srcc=dev["srcc"]))
        dump_json(out/"validation_curve.json",curve)
        if obj>best:
            best=obj;best_epoch=epoch+1
            save_state(adapter_state(adapters,head),out/"best_adapter_and_head.pt")
        save_state(dict(signature=plan["signature"],model_stamp=info["stamp"],cfg=cfg,variant=variant,
            epoch=epoch+1,best=best,best_epoch=best_epoch,curve=curve,state=adapter_state(adapters,head),
            best_state=torch.load(out/"best_adapter_and_head.pt",map_location="cpu",weights_only=True),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            python_rng=random.getstate(),numpy_rng=np.random.get_state()),resume_file)
        print(f"epoch {epoch+1} DEV: PLCC={dev['plcc']:.4f} SRCC={dev['srcc']:.4f} best_epoch={best_epoch}",flush=True)
    load_state(adapters,head,torch.load(out/"best_adapter_and_head.pt",map_location="cpu",weights_only=True))
    test,pred=evaluate(rows,split["test"],enc,head,mu,sigma,cfg["eval_batch"],variant)
    save_metrics(out,rows,split["test"],test,pred,dict(best_epoch=best_epoch))
    resume_file.unlink(missing_ok=True)

def cross(plan,info,cfg,out,source):
    s=load_json(source/"settings.json");m=load_json(source/"test_metrics.json")
    if s.get("variant","ours")!="ours":raise RuntimeError("Cross transfer requires Ours source")
    # Original completed Qwen has no model_info; parent verifies original model path.
    if s.get("model_info") and s["model_info"]["stamp"]!=info["stamp"]:raise RuntimeError("Source checkpoint backbone changed")
    if Path(s["model"]).resolve()!=Path(info["requested"]).resolve():raise RuntimeError("Source model mismatch")
    for k in cfg:
        if s[k]!=cfg[k]:raise RuntimeError(f"Source config mismatch {k}")
    enc,adapters,head,_,observed=setup(info,cfg,"ours")
    ckpt=source/"best_adapter_and_head.pt"
    load_state(adapters,head,torch.load(ckpt,map_location="cpu",weights_only=True))
    if s["mid_layer"]!=enc.mid_layer or s["last_layer"]!=info["depth"]:raise RuntimeError("Source depth mismatch")
    enc.model.eval();head.eval()
    mu=float(s["mos_mean"]);sigma=float(s["mos_std"])
    rows=plan["rows"];ids=list(range(len(rows)))
    dump_json(out/"settings.json",dict(family=info["family"],dataset=plan["name"],variant="ours",mode="cross",
        source=str(source),source_checkpoint=str(ckpt),source_epoch=m["best_epoch"],target_signature=plan["signature"],
        model_info=observed,mos_mean=mu,mos_std=sigma,target_policy="all images; no target training, calibration or epoch selection"))
    test,pred=evaluate(rows,ids,enc,head,mu,sigma,cfg["eval_batch"],"ours")
    save_metrics(out,rows,ids,test,pred,dict(source_epoch=m["best_epoch"]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True,help="Local model directory")
    p.add_argument("--dataset",choices=NAMES)
    p.add_argument("--root",type=Path,default=Path("."),help="Parent of Data and Database")
    p.add_argument("--plan",type=Path,help="Optional original fixed split plan JSON")
    p.add_argument("--config",type=Path,default=Path(__file__).with_name("config.json"))
    p.add_argument("--seed",type=int,help="Training seed only; dataset split remains fixed at 31")
    p.add_argument("--variant",choices=VARIANTS,default="ours")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source",type=Path,help="Source Ours run for cross-dataset evaluation")
    p.add_argument("--i2i-data",type=Path)
    p.add_argument("--annotations",type=Path)
    p.add_argument("--i2i-split",type=Path)
    a=p.parse_args()
    cfg=load_json(a.config)
    cfg=cfg.get("training",cfg)
    if a.seed is not None:cfg["seed"]=a.seed
    if not a.dataset and not a.plan:p.error("Specify --dataset or --plan")
    if a.plan:
        plan=load_json(a.plan)
        if a.dataset and a.dataset!=plan["name"]:p.error("Dataset does not match plan")
        if plan.get("seed",31)!=31:p.error("Expected fixed split seed 31")
    else:
        plan=make_plan(SimpleNamespace(root=a.root,seed=31,split=cfg["split"],
            i2i_data=a.i2i_data,annotations=a.annotations,i2i_split=a.i2i_split),a.dataset)
    info=model_info(a.model,detect_family(a.model))
    if a.source and a.variant!="ours":p.error("Cross-dataset evaluation uses Ours")
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"test_metrics.json").exists():
        raise FileExistsError("Output already complete; use another output directory")
    for name,value in [("plan.json",plan),("model_info.json",info),("config.json",cfg)]:
        path=a.out/name
        if path.exists() and load_json(path)!=value:raise ValueError(f"Existing output input mismatch: {path}")
        dump_json(path,value)
    if a.source:cross(plan,info,cfg,a.out,a.source)
    else:train(plan,info,cfg,a.variant,a.out)

if __name__=="__main__":main()
