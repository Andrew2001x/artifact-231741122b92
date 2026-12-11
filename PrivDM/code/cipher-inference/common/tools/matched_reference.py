"""Prepare exact released checkpoints and independently evaluate signed-Q24 DDIM on CPU."""
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np

from fixed import ROOT, Q, activation, normalize, scale, softmax
from matched_schedule import MATCHED_STEPS, PREVIOUS, SAMPLER_FILE, TIMESTEPS
from secure_diff_nas.backend_refinement import PARENT, VARIANT, encoder_decoder_gate

CACHE = ROOT / "build/cipher-fixtures"
STAGES = ("encoder","middle","decoder","boundary")
FAMILIES = ("silu","exp","recip","norm")


def policy_rows(variant, steps):
    from secure_diff_nas.mpcvit_config import VARIANT_RUNS
    if steps not in (1, MATCHED_STEPS):
        raise ValueError("Expected the first update or the complete five-step DDIM trajectory")
    if variant.startswith("FairDDPM-"):
        from secure_diff_nas.fair_ddpm_space import Layout
        from secure_diff_nas.io import read, sha
        if variant.startswith("FairDDPM-Joint-"):
            from secure_diff_nas.joint_fss_space import OUT as directory, Space
            layout = Space()
        else:
            directory = Path("results/fair_ddpm_v1")
            layout = Layout()
        meta=read(ROOT/directory/"bundles"/(variant+".json"))
        if meta["name"]!=variant or meta["width"]!=32 or meta["depth"]!=2 or meta["drop"]:
            raise ValueError("Invalid full DDPM bundle")
        if sha(ROOT/meta["checkpoint"])!=meta["checkpoint_sha256"]:
            raise ValueError("Full DDPM checkpoint changed")
        meta["policy_steps"]=layout.policies(meta["codes"],meta["official"])
        p={family:"native" for family in FAMILIES}
        return meta,[[p.copy() for _ in STAGES] for _ in range(steps)],list(range(steps))
    prefix, _, key=variant.rpartition("-")
    if prefix in VARIANT_RUNS and re.fullmatch(r"[0-9a-f]{16}",key):
        from secure_diff_nas.io import read,sha
        from secure_diff_nas.mpcvit_space import policy_steps,route_id
        base=ROOT/"results"/VARIANT_RUNS[prefix]
        lock=read(base/"freeze.json")["models"][key]
        meta=read(base/"refits"/key/"candidate.json")
        pairs=read(ROOT/"results/site_nas_v1/space.json")["pairs"]
        if (route_id(meta["actions"])!=key or meta["actions"]!=lock["actions"] or
                meta["policy_steps"]!=policy_steps(meta["actions"],pairs) or
                meta["checkpoint_sha256"]!=lock["checkpoint_sha256"] or sha(ROOT/meta["checkpoint"])!=lock["checkpoint_sha256"]):
            raise ValueError("MPCViT schedule or checkpoint differs from the validation freeze")
        meta["name"]=variant
        p=dict(silu="s_gate",exp="e_pow4",recip="r_secant",norm="g_quadratic")
        return meta,[[p.copy() for _ in STAGES] for _ in range(steps)],list(range(steps))
    if re.fullmatch(r"SiteNAS-[0-9a-f]{16}",variant):
        from secure_diff_nas.io import read,sha
        from secure_diff_nas.site_space import policies
        base=ROOT/"results/site_nas_v1"
        key=variant.split("-",1)[1]
        meta=read(base/"refits"/key/"candidate.json")
        locked=read(base/"validation-freeze.json")["candidates"]
        record=next(r for r in locked if r["id"]==key)
        actual=policies(meta["action"],read(base/"space.json")["pairs"])
        if (actual!=meta["policy"] or record["checkpoint_sha256"]!=meta["checkpoint_sha256"]
                or sha(ROOT/meta["checkpoint"])!=meta["checkpoint_sha256"] or record["action"]!=meta["action"]):
            raise ValueError("Site policy/checkpoint differs from the validation freeze")
        meta["name"]=variant
        p=dict(silu="s_gate",exp="e_pow4",recip="r_secant",norm="g_quadratic")
        return meta,[[p.copy() for _ in STAGES] for _ in range(steps)],list(range(0,4*steps,4))
    if variant == "AllApprox5":
        model = json.loads((ROOT/"results/all_approx/frozen.json").read_text())["model"]
        p = model["policy"]
        if (p.get("silu") != "s_gate" or p.get("exp") not in ("e_secant","e_pow4")
                or p.get("recip") != "r_secant" or p.get("norm") != "g_quadratic"
                or set(p) != set(FAMILIES)):
            raise ValueError("unexpected all-approximation circuit")
        return model, [[p.copy() for _ in STAGES] for _ in range(steps)], list(range(0,4*steps,4))
    frozen = json.loads((ROOT/"results/frozen_manifest.json").read_text())["models"]
    name = {"FSSDM": "G01", VARIANT: PARENT}.get(variant, variant)
    model = next(x for x in frozen.values() if x["name"] == name)
    # The short-step sweep in secure_diff_nas.final uses the ordinal phase of each update.
    original = encoder_decoder_gate(model["schedule"]) if variant == VARIANT else model["schedule"]
    indices = [i * len(original) // MATCHED_STEPS for i in range(steps)]
    rows = []
    for i in indices:
        s = original[i]
        if variant=="FSSDM":
            rows.append([{kind:"native" for kind in FAMILIES} for region in STAGES])
        else:
            rows.append([s.get(region,s.get("*")) for region in STAGES])
    return model, rows, indices


def sampler_data(steps, weights=None, width=32):
    with np.load(CACHE / SAMPLER_FILE, allow_pickle=False) as sampler:
        transitions, position = sampler["transitions"], sampler["position"]
    if weights and (weights/"position.npy").is_file():
        position = np.load(weights/"position.npy", allow_pickle=False)
    if (transitions.shape != (MATCHED_STEPS, 6) or position.shape != (MATCHED_STEPS, width)
            or not np.array_equal(transitions[:, 0], TIMESTEPS)
            or not np.array_equal(transitions[:, 1], PREVIOUS)
            or not np.isfinite(transitions).all()):
        raise ValueError("Unexpected public five-step coefficients, timesteps or embeddings")
    return transitions[:steps], position[:steps]


def prepare_matched_case(work, variant, steps, seed):
    meta, policies, indices = policy_rows(variant, steps)
    if variant.startswith("FairDDPM-") and meta.get("release_fixture"):
        weights = CACHE / "teacher"
    elif variant == "AllApprox5" or variant.startswith(("SiteNAS-","MPCViT-","FairDDPM-")):
        weights = CACHE / "all-approx" / meta["checkpoint_sha256"]
    else:
        weights = CACHE / ("student" if meta["name"] == PARENT else "teacher")
    sha=(weights/"checkpoint.sha256").read_text().strip()
    if sha!=meta["checkpoint_sha256"]: raise ValueError("frozen checkpoint digest mismatch")
    (work/"weights").symlink_to(weights,target_is_directory=True)
    names = [line.split()[0] for line in (weights/"index.txt").read_text().splitlines()]
    nres=sum(k.endswith("/Dense_0/kernel") for k in names)
    attention=[k.split("/")[0] for k in names if k.endswith("/to_qkv/kernel")]
    depth=meta["depth"]
    full={"mid_0",*(f"downs_{depth+1+i}" for i in range(depth)),*(f"ups_{depth+2+i}" for i in range(depth+1))}
    if nres!=6*depth+5 or set(attention)!=full-set(meta["drop"]):
        raise ValueError("frozen residual or attention topology mismatch")
    shutil.copyfile(CACHE/f"noise-{seed}.i64",work/"input.i64")
    label = (seed-20260304+1)%10
    (np.eye(10,dtype="<i8")[label]*Q).tofile(work/"label.i64")
    transitions, position = sampler_data(steps,weights,meta["width"])
    times=[int(v[0]) for v in transitions]
    if variant.startswith("SiteNAS-"):
        with (work/"site-policy.txt").open("w") as file:
            for site,assignment in sorted(meta["policy"].items()):
                row={**policies[0][0],**assignment}
                file.write(" ".join([site,*[row[f] for f in FAMILIES]])+"\n")
    if variant.startswith(("MPCViT-","FairDDPM-")):
        with (work/"site-policy-steps.txt").open("w") as file:
            file.write(f"{steps}\n")
            for i,t in enumerate(times):
                local=meta["policy_steps"][i]
                expected=(100,106) if variant.startswith("FairDDPM-") else (62,64)
                if (len(local),sum(map(len,local.values())))!=expected: raise ValueError("Incomplete per-step route")
                file.write(f"{t} {len(local)}\n")
                for site,assignment in sorted(local.items()):
                    row={**policies[i][0],**assignment}
                    file.write(" ".join([site,*[row[f] for f in FAMILIES]])+"\n")
    with (work/"matched-policy.txt").open("w") as fp:
        fp.write(f"{steps}\n")
        for i,(t,prev,*params) in enumerate(transitions):
            tokens=[int(t),int(prev),*params]
            for region in policies[i]:
                tokens.extend(region[family] for family in FAMILIES)
            tokens.extend(position[i])
            fp.write(" ".join(map(str,tokens))+"\n")
    config=dict(model=variant,checkpoint_sha256=sha,model_name=meta["name"],timesteps=times,
                schedule_steps=MATCHED_STEPS,frozen_policy_indices=indices,
                previous=[int(v[1]) for v in transitions],class_label=label,noise_seed=seed,
                sample_index=0,shape=[1,28,28,1],width=meta["width"],depth=depth,residual_blocks=nres,attention=attention,
                input_sha256=hashlib.sha256((work/"input.i64").read_bytes()).hexdigest(),
                fraction_bits=24,tolerance_lsb=0,private_parameters=len(names),sampler="cosine DDIM")
    if variant.startswith("SiteNAS-"):
        config["site_policy_sha256"]=hashlib.sha256((work/"site-policy.txt").read_bytes()).hexdigest()
    if variant.startswith(("MPCViT-","FairDDPM-")):
        config["site_policy_sha256"]=hashlib.sha256((work/"site-policy-steps.txt").read_bytes()).hexdigest()
    (work/"matched.json").write_text(json.dumps(config,indent=2)+"\n")
    return config


def matmul_q(x,y):
    return (x @ y) >> 24


def conv_q(x, kernel, bias, mode="normal", modern=False):
    h,w,ci=x.shape
    ky,kx,kci,co=kernel.shape
    assert ci==kci
    if mode=="up":
        if modern: x=np.repeat(np.repeat(x,2,axis=0),2,axis=1)
        else:
            expanded=np.zeros((2*h,2*w,ci),dtype=np.int64)
            expanded[1::2,1::2]=x
            x=expanded
    if mode=="down" and not modern:
        z=np.pad(x,((0,1),(0,1),(0,0)))
        stride=2
    else:
        z=np.pad(x,((ky//2,ky//2),(kx//2,kx//2),(0,0)))
        stride=2 if mode=='down' else 1
    oh=(z.shape[0]-ky)//stride+1
    ow=(z.shape[1]-kx)//stride+1
    # Sum in the 64-bit product ring. Truncation occurs once after contraction.
    raw=np.zeros((oh,ow,co),dtype=np.int64)
    for i in range(ky):
        for j in range(kx):
            raw+=z[i:i+oh*stride:stride,j:j+ow*stride:stride] @ kernel[i,j]
    return (raw >> 24)+bias


class ReferenceNet:
    def __init__(self,directory,groups=8,epsilon=1e-6,modern=False):
        self.groups,self.epsilon=groups,epsilon
        self.modern=modern
        self.p={}
        self.sites={}
        for line in (directory/"index.txt").read_text().splitlines():
            key,filename,rank,*dims=line.split()
            shape=tuple(map(int,dims))
            a=np.fromfile(directory/filename,dtype="<i8")
            if rank=="4":
                ky,kx,ci,co=shape
                a=a.reshape(co,ky,kx,ci).transpose(1,2,3,0)
            else:
                a=a.reshape(shape)
            self.p[key]=a

    def conv(self,x,name,mode="normal"):
        return conv_q(x,self.p[name+"/kernel"],self.p[name+"/bias"],mode,self.modern)

    def dense(self,x,name):
        return matmul_q(x,self.p[name+"/kernel"])+self.p[name+"/bias"]

    def norm(self,x,name,policy):
        policy=self.sites.get(name+"/groupnorm",policy)
        return normalize(x,policy["norm"],self.p[name+"/scale"],self.p[name+"/bias"],self.groups,self.epsilon,self.modern)

    def residual(self,x,t,label,name,p):
        def activate(v,where): return activation(v,self.sites.get(name+"/"+where,p)["silu"])
        y=self.conv(activate(self.norm(x,name+"/GroupNorm_0",p),"act_in"),name+"/Conv_0")
        y+=self.dense(activate(t,"act_time"),name+"/Dense_0")+self.p[name+"/Embed_0/embedding"][label]
        y=self.conv(activate(self.norm(y,name+"/GroupNorm_1",p),"act_out"),name+"/Conv_1")
        y+=x if x.shape[-1]==y.shape[-1] else self.conv(x,name+"/Conv_2")
        att=name+"/AttentionBlock_0"
        if att+"/to_qkv/kernel" in self.p:
            h,w,c=y.shape
            qkv=self.conv(self.norm(y,att+"/norm",p),att+"/to_qkv")
            q,k,v=np.split(qkv.reshape(h*w,3*c),3,axis=1)
            logits=scale(matmul_q(q,k.T),c**-.5)
            att_policy=self.sites.get(att+"/softmax",p)
            prob=softmax(logits,att_policy["recip"],att_policy["exp"])
            y+=self.conv(matmul_q(prob,v).reshape(h,w,c),att+"/to_out")
        return y

    def predict(self,initial,position,label,policies):
        en,mid,de,boundary=policies
        time=self.dense(activation(self.dense(position,"time_mlp/layers_1"),self.sites.get("act_time_mlp",boundary)["silu"]),"time_mlp/layers_3")
        x=self.conv(initial,"init_conv")
        skips=[x]
        for i in range(len({k.split("/")[0] for k in self.p if k.startswith("downs_")})):
            path=f"downs_{i}"
            x=self.residual(x,time,label,path,en) if path+"/GroupNorm_0/scale" in self.p else self.conv(x,path+"/Conv_0","down")
            skips.append(x)
        for i in range(2): x=self.residual(x,time,label,f"mid_{i}",mid)
        for i in range(len({k.split("/")[0] for k in self.p if k.startswith("ups_")})):
            path=f"ups_{i}"
            if self.modern and path+'/GroupNorm_0/scale' not in self.p: x=self.conv(x,path+'/Conv_0','up')
            elif path+"/ConvTranspose_0/kernel" in self.p: x=self.conv(x,path+"/ConvTranspose_0","up")
            else: x=self.residual(np.concatenate((x,skips.pop()),axis=-1),time,label,path,de)
        assert not skips
        return self.conv(activation(self.norm(x,"out_norm",boundary),self.sites.get("act_final",boundary)["silu"]),"out_conv")


def write_reference(work,variant,steps):
    model=ReferenceNet(work/"weights")
    config=json.loads((work/"matched.json").read_text())
    meta,policies,_=policy_rows(variant,steps)
    if variant.startswith("SiteNAS-"):
        model.sites=meta["policy"]
    current=np.fromfile(work/"input.i64",dtype="<i8").reshape(28,28,1)
    transitions, position = sampler_data(steps,work/"weights",config.get("width",32))
    for i,(_,_,noise,inv,signal,residual) in enumerate(transitions):
        if variant.startswith(("MPCViT-","FairDDPM-")):
            model.sites=meta["policy_steps"][i]
        pred=model.predict(current,position[i],config["class_label"],policies[i])
        clean=np.clip(scale(current-scale(pred,noise),inv),-Q,Q)
        current=scale(clean,signal)+scale(pred,residual)
        if i==0: pred.astype("<i8").tofile(work/"expected-prediction.i64")
    current.astype("<i8").tofile(work/"expected.i64")


def verify_matched_case(work,variant,steps,compare=True):
    config=json.loads((work/"matched.json").read_text())
    if variant.startswith(("MPCViT-","FairDDPM-")):
        lines=[v for v in (work/"client.log").read_text().splitlines() if v.startswith("MPCViT-site-step ")]
        count=100 if variant.startswith("FairDDPM-") else 62
        if lines!=[f"MPCViT-site-step {t} {count}" for t in config["timesteps"]]: raise ValueError("SHARK time routing mismatch")
        if hashlib.sha256((work/"site-policy-steps.txt").read_bytes()).hexdigest()!=config["site_policy_sha256"]:
            raise ValueError("Measured site manifest changed")
    actual_steps=[line for line in (work/"client.log").read_text().splitlines() if line.startswith("step")]
    declared=[f"step{i+1} t={t} previous={p}" for i,(t,p) in enumerate(zip(config["timesteps"],config["previous"]))]
    if actual_steps!=declared: raise ValueError(f"incomplete DDIM trajectory: {actual_steps}")
    if (work/"output.i64").stat().st_size!=784*8:
        raise ValueError("incomplete reconstructed sampling tensor")
    if not compare:
        return dict(actual_steps=steps,checkpoint_sha256=config["checkpoint_sha256"],
                    input_sha256=config["input_sha256"])
    write_reference(work,variant,steps)
    errs={}
    for output,reference,field in ([("prediction","expected-prediction","prediction_error_lsb")] if steps==1 else [])+[("output","expected","final_error_lsb")]:
        arr=np.fromfile(work/(output+".i64"),dtype="<i8")
        ref=np.fromfile(work/(reference+".i64"),dtype="<i8")
        if len(arr)!=784 or arr.shape!=ref.shape: raise ValueError("incomplete reconstructed tensor")
        errs[field]=max(abs(int(v)-int(w)) for v,w in zip(arr,ref))
    return dict(**errs,actual_steps=steps,tolerance_lsb=0,checkpoint_sha256=config["checkpoint_sha256"],
                max_abs_lsb=max(errs.values()),input_sha256=config["input_sha256"])
