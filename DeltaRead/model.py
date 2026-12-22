"""DeltaRead: Q/V LoRA, normalized dual-view difference, MLP and joint loss."""
from contextlib import contextmanager
import math
import torch
from torch import nn
import torch.nn.functional as F
from backbone import aligned_caption_length

class QVLoRA(nn.Module):
    def __init__(self,base,rank=8,alpha=16):
        super().__init__()
        self.base=base.requires_grad_(False)
        self.A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.scale=alpha/rank
        self.enabled=True

    def forward(self,x):
        y=self.base(x)
        if not self.enabled:return y
        # Adapter weights are kept FP32; operations follow the original activation dtype.
        return y+(F.linear(F.linear(x,self.A.to(x.dtype)),self.B.to(x.dtype))*self.scale).to(y.dtype)
def attach_adapters(encoder,rank=8,alpha=16,last_layers=4):
    model=encoder.model
    model.requires_grad_(False).eval()
    if hasattr(encoder, "adapter_layers"):
        layers=encoder.adapter_layers()
    else:
        decoder=getattr(model,"language_model",model)
        layers=decoder.layers
    if not 1<=last_layers<=len(layers):raise ValueError("Invalid number of LoRA decoder blocks")
    adapters={}
    for i in range(len(layers)-last_layers,len(layers)):
        attention=layers[i].self_attn
        if hasattr(attention,"q_proj") and hasattr(attention,"v_proj"):
            for name in ("q_proj","v_proj"):
                base=getattr(attention,name)
                if not isinstance(base,nn.Linear):raise TypeError(f"Expected torch Linear: layer {i+1} {name}")
                module=QVLoRA(base,rank,alpha)
                setattr(attention,name,module)
                adapters[f"layers.{i}.{name}"]=module
        else:
            raise TypeError(f"No supported Q/V projection at decoder layer {i+1}")
    return adapters

@contextmanager
def disabled(adapters):
    previous=[a.enabled for a in adapters.values()]
    try:
        for a in adapters.values():a.enabled=False
        yield
    finally:
        for a,enabled in zip(adapters.values(),previous):a.enabled=enabled

VARIANTS = {
    "ours": ("joint", "visual", "raw"),
    "no_text": ("visual", "raw"),
    "no_visual": ("joint", "raw"),
    "no_delta": ("joint", "visual"),
    "concat_text": ("joint", "visual", "pure"),
    "only_t0": ("pure",),
    "only_t": ("joint",),
    "only_v": ("visual",),
    "only_delta": ("raw",),
    **{k:("joint","visual","raw") for k in
       ("freeze_lora","no_gap","no_anchor","score_only","mid_only","final_only")},
}

def feature_mask(z,variant):
    if variant=="mid_only":
        return torch.cat([z[:,:z.shape[1]//2],torch.zeros_like(z[:,z.shape[1]//2:])],dim=1)
    if variant=="final_only":
        return torch.cat([torch.zeros_like(z[:,:z.shape[1]//2]),z[:,z.shape[1]//2:]],dim=1)
    return z

def weights(variant,cfg=None):
    cfg=cfg or {}
    return (0. if variant in ("no_gap","score_only") else cfg.get("gap_weight",.25),
            0. if variant in ("no_anchor","score_only") else cfg.get("anchor_weight",.5))

def is_frozen(variant):
    return variant in ("freeze_lora","mid_only")

def features(encoder,captions,images,variant="ours"):
    channels=VARIANTS[variant]
    if hasattr(encoder,"study_features"):
        ordered=(encoder.mid_layer,len(encoder.model.language_model.layers))
        r=encoder.study_features(captions,images,ordered,include_gray=False)
        # Each feature tensor [B,2,D]; exact T,V,T-T0 order within each layer.
        z=torch.stack([r[k] for k in channels],dim=2).flatten(1,2)
        return feature_mask(F.normalize(z.float(),dim=-1,eps=1e-12),variant)
    joint=encoder.activate_tensors(captions,images)
    plain=encoder.activate_tensors(captions)
    rows=[]
    for caption,(ji,jw,v),(pi,pw,_) in zip(captions,joint,plain):
        n=aligned_caption_length(caption,ji,pi)
        blocks=[]
        for t,t0,vis in zip(jw,pw,v):
            t=t[-n:].mean(0)
            t0=t0[-n:].mean(0)
            values=dict(joint=t,visual=vis,raw=t-t0,pure=t0)
            blocks.extend(values[k] for k in channels)
        rows.append(torch.stack(blocks))
    # [B,6,D] with T_m,V_m,D_m,T_f,V_f,D_f, normalized independently.
    return feature_mask(F.normalize(torch.stack(rows).float(),dim=-1,eps=1e-12),variant)

class ScoreHead(nn.Module):
    def __init__(self,width,variant="ours",hidden=128):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2*len(VARIANTS[variant])*width,hidden),nn.GELU(),nn.Linear(hidden,1))
    def forward(self,z):
        return self.net(z.flatten(1)).flatten()

def losses(z,z0,pred,target,beta=1.0,gap_weight=.25,anchor_weight=.5):
    residual=pred-target
    zero=torch.zeros_like(residual)
    score=F.smooth_l1_loss(residual,zero,beta=beta)
    gap=F.smooth_l1_loss(residual-residual.mean(),zero,beta=beta)
    # Sum across feature dimensions, mean across six blocks and examples.
    anchor=(z-z0.detach()).square().sum(dim=-1).mean()
    total=score+gap_weight*gap+anchor_weight*anchor
    return total,dict(score=score,gap=gap,anchor=anchor)

def adapter_state(adapters,head):
    return dict(adapter={n:dict(A=a.A.detach().cpu().clone(),B=a.B.detach().cpu().clone()) for n,a in adapters.items()},
                head={n:w.detach().cpu().clone() for n,w in head.state_dict().items()})

def load_state(adapters,head,state):
    if set(state["adapter"])!=set(adapters):raise ValueError("Adapter modules differ")
    with torch.no_grad():
        for n,a in adapters.items():
            a.A.copy_(state["adapter"][n]["A"])
            a.B.copy_(state["adapter"][n]["B"])
    head.load_state_dict(state["head"])
