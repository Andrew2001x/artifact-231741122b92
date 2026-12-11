"""Whole-graph symbolic terms with tensor protocols explicitly shape-indexed."""
from collections import Counter
from pathlib import Path
import numpy as np
from .io import read
from .ledger import operator_cost
from .architecture import blocks
from .model import stage


def graph_boundary(cfg,row):
    root=Path(cfg["run_dir"])
    reg=read(root/"architecture_registry.json")
    found=[v for v in reg if v["width"]==row["width"] and v["depth"]==row["depth"] and v["drop"]==row["drop"]]
    if not found: raise ValueError("untraced frozen architecture")
    traced=read(root/"architecture"/found[0]["name"]/"profile.json")
    events=traced["operator_instances"]; tensors=traced["tensor_calls_per_step"]
    steps=len(row["schedule"]); wh=28*28; d=row["depth"]
    calls=Counter()
    for t in tensors:
        tag=(t["operator"],str(t["lhs"]),str(t["rhs"]),str(t["out"]))
        calls[tag]+=steps
    # Tensor raw products are typed protocol invocations. Each output is then shifted once.
    output_shifts=sum(t["output_elements"] for t in tensors)*steps
    qk_scales=sum(int(np.prod(v["shape"][1:])) for v in events.values() if v["family"]=="softmax")*steps
    projected=sum(v["shape"][-1] for k,v in events.items() if k.endswith("/act_out"))
    additional={"sampling_Lf":2*wh*steps,"sampling_Lr":4*wh*steps,"sampling_Lc":2*wh*steps,
                "qk_public_scaling_Lr":qk_scales,"tensor_output_Lr":output_shifts,
                "private_class_embedding_Lf":10*projected*steps,"private_label_comparisons":10}
    n=row["counts"]
    charged={"Lf":n["Lf"]+additional["sampling_Lf"]+additional["private_class_embedding_Lf"],
             "Lr":n["Lr"]+additional["sampling_Lr"]+qk_scales+output_shifts,
             "Lc":n["Lc"]+additional["sampling_Lc"]+10}
    def critical(p):
        def h(path):
            v=events[path]; family=v["family"]; shape=v["shape"][1:]; policy=p.get(stage(path),p.get("*"))
            if family=="silu": a,b,c=1,int(np.prod(shape)),policy["silu"]
            elif family=="softmax": a,b,c=int(np.prod(shape[:-1])),shape[-1],(policy["exp"],policy["recip"])
            else: a,b,c=8,int(np.prod(shape))//8,policy["norm"]
            return operator_cost(family,c,a,b,cfg["group_epsilon"],cfg["variance_upper"]).depth
        tensor=2 # one abstract raw tensor primitive plus its rescaling
        te=tensor+h("act_time_mlp")+tensor
        def residual(key,inp):
            a=inp+h(key+"/GroupNorm_0/groupnorm")+h(key+"/act_in")+tensor
            cond=te+h(key+"/act_time")+tensor
            b=max(a,cond,2)+h(key+"/GroupNorm_1/groupnorm")+h(key+"/act_out")+tensor
            # Projection is independent of the two-convolution main path.
            v=max(inp+tensor,b)
            att=key+"/AttentionBlock_0/"
            if att+"softmax" in events:
                v+=h(att+"norm/groupnorm")+tensor+tensor+1+h(att+"softmax")+tensor+tensor
            return v
        x=tensor; skips=[x]; names=blocks(d)
        for key,kind in names.items():
            if key.startswith("downs_"):
                x=residual(key,x) if kind[0]=="down" else x+tensor
                skips.append(x)
        x=residual("mid_1",residual("mid_0",x))
        for key,kind in names.items():
            if key.startswith("ups_"):
                x=residual(key,max(x,skips.pop())) if kind[0]=="up" else x+tensor
        return x+h("out_norm/groupnorm")+h("act_final")+tensor+5
    return {"typed_tensor_multiplies":[dict(kind=k[0],lhs=k[1],rhs=k[2],out=k[3],count=v) for k,v in sorted(calls.items())],
            "nonlinear_counts":n,"additional_scalar_terms":additional,"scalar_terms_plus_typed_tensors":charged,
            "serial_gate_layer_upper_bound":sum(critical(p) for p in row["schedule"]),
            "critical_path_assumption":"one raw tensor product layer followed by a shift; public schedules; no overlap between denoising steps; primitive-internal and authentication rounds are unpriced",
            "private_time_weights":"public sinusoidal features; time-MLP products recorded as shape-indexed dense calls, with conservative output rescaling and no offline precomputation credit",
            "transposed_convolution":"typed transposed-convolution term; target DDPM2 forward-convolution cost is not a measured transposed-convolution implementation",
            "offline_bytes":None,"online_bytes":None,"protocol_rounds":None,"secure_seconds":None}
