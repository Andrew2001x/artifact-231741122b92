"""Five-step MPCViT gates and differentiable costs for measured SHARK circuits."""
from hashlib import sha256
import numpy as np

from .io import read
from .mpcvit_config import KEY_WEIGHT, OUT, TIME_WEIGHT
from .mpcvit_offline_cost import FIELDS, model_changes, prepare
from .operators import NORM, RECIP, SILU
from .site_space import AUDIT, EXPS, OUT as PREVIOUS, decode, families, policies, uniform

TIMES = (801, 601, 401, 201, 1)
PAPER = "https://arxiv.org/abs/2211.13955"
UPSTREAM_REV = "27db5c4576299e8d23edc59c4833225ccf661896"
SIZES = np.array([3]*35 + [4]*2 + [3]*2 + [3]*25)
VALID = np.arange(4)[None,:] < SIZES[:,None]


def options():
    a,e,n = families()
    return [(s,"silu",SILU) for s in a]+[(s,"exp",EXPS) for s in e]+[(s,"recip",RECIP) for s in e]+[(s,"norm",NORM) for s in n]


def route_id(actions):
    a = np.asarray(actions)
    if a.shape != (5,63): raise ValueError("Expected five separate architecture rows")
    return sha256(a.astype(np.uint8).tobytes()).hexdigest()[:16]


def codes(actions,pairs):
    if np.shape(actions)!=(5,63): raise ValueError("Expected five architecture rows")
    return np.stack([decode(a,pairs) for a in actions])


def control(pairs):
    return [uniform("uniform",pairs) for _ in TIMES]


def harden(prob,pairs):
    """Maximize the per-site categorical likelihood under the eight allowed reciprocal pairs."""
    p=np.asarray(prob)
    if (p.shape!=(5,64,4) or not np.isfinite(p).all() or np.any(p<0)
            or not np.allclose(p.sum(-1),1,atol=2e-6) or np.any(p[:,~VALID]!=0)):
        raise ValueError("Invalid gate probabilities")
    legal=np.array([[RECIP.index(a),RECIP.index(b)] for a,b in pairs])
    result=[]
    for row in p:
        choice=row.argmax(-1)
        joint=int(np.argmax(row[37,legal[:,0]] * row[38,legal[:,1]]))
        result.append([*map(int,choice[:37]),joint,*map(int,choice[39:])])
    return result


def policy_steps(actions,pairs):
    codes(actions,pairs)
    return [policies(a,pairs) for a in actions]


class OperatorTable:
    def __init__(self, costs, fields):
        audit=read(AUDIT)["sites"]
        self.linear=np.zeros((64,4,len(fields)),dtype=np.float64)
        self.attention=np.zeros((2,4,3,len(fields)),dtype=np.float64)
        def lookup(op,variant,shape):
            rec=costs["|".join(map(str,(op,variant,*shape)))]
            return [rec[field] for field in fields]
        for i,(s,f,variants) in enumerate(options()):
            shape=audit[s]["shape"][1:]
            if f=="exp":
                for e,var in enumerate(variants):
                    for r,rec in enumerate(RECIP):
                        self.attention[i-35,e,r]=lookup("softmax",var+"-"+rec,[*shape,1])
            elif f!="recip":
                shape=[1,1,*shape] if len(shape)==1 else shape
                for k,var in enumerate(variants):
                    self.linear[i,k]=lookup("silu" if f=="silu" else "norm_affine",var,shape)
    def variable(self,prob,xp):
        return (xp.einsum("tsk,skm->m",prob,xp.asarray(self.linear))+
                xp.einsum("tse,tsr,serm->m",prob[:,35:37],prob[:,37:39,:3],xp.asarray(self.attention)))


class ByteCost(OperatorTable):
    """Reproduce the archived key/communication objective."""
    def __init__(self,pairs):
        costs=read(PREVIOUS/"cost-table.json")
        if any(row["n"]<3 for row in costs.values()): raise ValueError("Incomplete operator measurement")
        super().__init__(costs,("key_B","comm_B"))
        old=read(PREVIOUS/"selection.json")
        measured=old["full_costs"]["SiteNAS-"+old["uniform_control"]]
        self.anchor=np.array([measured["key_B"],measured["comm_B"]],dtype=np.float64)
        uniform_probs=np.eye(4)[codes(control(pairs),pairs)]
        self.fixed=self.anchor-self.variable(uniform_probs,np)

    def ratios(self,prob,xp):
        return (xp.asarray(self.fixed)+self.variable(prob,xp))/xp.asarray(self.anchor)

    def discrete_bytes(self,actions,pairs):
        onehot=np.eye(4)[codes(actions,pairs)]
        return np.rint(self.fixed+self.variable(onehot,np)).astype(np.int64)


class OfflineCost(OperatorTable):
    def __init__(self, pairs):
        self.model = prepare()
        super().__init__(self.model["operator_prices"], FIELDS)
        self.anchor = np.array([self.model["anchor"][f] for f in FIELDS])
        self.coefficients = (self.model["coefficient_operator_seconds"],
                             self.model["coefficient_seconds_per_GiB"])
        # Center each block before mixing gates. A uniform hard route then has
        # exactly zero overrun in float32 as well as in the byte-accurate float64 check.
        ref = codes(control(pairs), pairs)[0]
        self.linear -= self.linear[np.arange(64), ref][:, None, :]
        self.attention -= self.attention[np.arange(2), ref[35:37], ref[37:39]][:, None, None, :]

    def changes(self, prob, xp):
        raw = self.variable(prob, xp)
        return xp.stack(model_changes(raw, self.coefficients))

    def penalty(self, prob, xp):
        relative = self.changes(prob, xp)[:2] / xp.asarray(self.anchor[:2])
        excess = xp.maximum(relative, 0.)
        return TIME_WEIGHT * excess[0] + KEY_WEIGHT * excess[1], 1. + relative

    def discrete(self, actions, pairs):
        prob = np.eye(4)[codes(actions, pairs)]
        seconds, keys, traffic = self.anchor + self.changes(prob, np)
        return dict(offline_s=float(seconds), key_B=int(round(keys)), comm_B=int(round(traffic)))


def check_menu():
    """Find the separate offline cost minima of the current legal discrete menu."""
    from itertools import product
    from .io import save, sha
    from .mpcvit_offline_cost import MODEL_FILE
    from .site_cost_certificate import cost_blocks
    from .site_space import GROUPS

    pairs = read(PREVIOUS / "space.json")["pairs"]
    cost = OfflineCost(pairs)
    baseline = control(pairs)
    control_cost = cost.discrete(baseline, pairs)
    fields = ("offline_s", "key_B")
    best_rows = {field: baseline[0].copy() for field in fields}
    improving = []
    checked = 0
    blocks = cost_blocks()
    for block, indices in blocks:
        best = {field: control_cost[field] for field in fields}
        for choice in product(*(range(GROUPS[i]) for i in indices)):
            row = baseline[0].copy()
            for i, value in zip(indices, choice):
                row[i] = value
            if row == baseline[0]:
                continue
            checked += 1
            estimate = cost.discrete([row, *baseline[1:]], pairs)
            for field in fields:
                if estimate[field] < best[field]:
                    best[field] = estimate[field]
                    for i in indices:
                        best_rows[field][i] = row[i]
            if all(estimate[f] < control_cost[f] for f in fields):
                improving.append(dict(block=block, choices=choice, indices=indices,
                                      delta_s=estimate["offline_s"] - control_cost["offline_s"],
                                      delta_key_B=estimate["key_B"] - control_cost["key_B"]))
    # Distinct blocks and timesteps add in the calibrated model. Repeating the
    # minimizing choices therefore attains each separate five-step lower bound.
    minima = {}
    for field, row in best_rows.items():
        schedule = [row] * len(TIMES)
        estimate = cost.discrete(schedule, pairs)
        minima[field] = dict(minimum=estimate[field], saving=control_cost[field] - estimate[field],
                             route_id=route_id(schedule), action_per_step=row, estimate=estimate)
    result = dict(cost_model_sha256=sha(MODEL_FILE), scope="Calibrated estimates for the current discrete menu",
                  blocks=len(blocks), alternatives_per_step=checked, control=control_cost,
                  both_lower_single_step=improving, separate_five_step_minima=minima)
    save(OUT / "space-check.json", result)
    return result


if __name__ == "__main__":
    result = check_menu()
    for field, row in result["separate_five_step_minima"].items():
        print(field, "maximum predicted saving vs uniform:", row["saving"])
