"""Five-step operator choices and five-resource deployment estimates."""
from itertools import product
import os
from pathlib import Path

import numpy as np

from .fair_ddpm_objective import BUDGET_FRACTIONS, COST_FIELDS
from .fair_ddpm_space import FAMILIES, Layout, OPTIONS, UNIFORM
from .cli import config
from .io import read


_CFG=config(Path(os.environ.get("FDM_CONFIG","secure_diff_nas/configs/mnist_search.yaml")))
OUT=Path(_CFG.get("joint_run_dir","results/joint_fss_v1"))
OLD=Path(_CFG.get("fair_run_dir","results/fair_ddpm_v1"))
START=Path(_CFG.get("common_start_checkpoint",OLD/"native-3341/weights.npz"))
PROFILE=Path(_CFG.get("profile_manifest","results/profile.json"))
SPACE_MANIFEST=Path(_CFG.get("candidate_space_manifest",OLD/"space.json"))
COEFFICIENTS=Path(_CFG.get("operator_coefficients","results/operator_coefficients.json"))
ACT = (*OPTIONS[0], "s_relu", "s_half")
PAIR = (*product(OPTIONS[1], OPTIONS[2]), ("e_center1", "r_width"), ("e_center2", "r_meansec"))
NORM = OPTIONS[3]
CHOICES = (ACT, PAIR, NORM)
GROUPS = ("activation", "attention", "norm")
FORMAL = tuple(_CFG.get('formal_training_seeds',(3342,3343,3344))) if _CFG.get('dataset')=='cifar10' else (3342,3343,3344)
SEARCH = tuple(_CFG.get('search_seeds',(52901,52902,52903,52904))) if _CFG.get('dataset')=='cifar10' else (52901,52902,52903,52904)
PILOT_UPDATES = 600
VAL_SEEDS = tuple(_CFG.get('selection_seeds',(7341,7342))) if _CFG.get('dataset')=='cifar10' else (7341,7342)
TEST_SEEDS = tuple(_CFG.get('final_seeds',(8341,8342,8343))) if _CFG.get('dataset')=='cifar10' else (8341,8342,8343)


class Space:
    def __init__(self):
        cifar=str(_CFG.get("dataset","mnist")).lower().replace("-","")=="cifar10"
        if cifar and (not PROFILE.is_file() or not SPACE_MANIFEST.is_file()):
            raise RuntimeError("CIFAR profile and candidate-space manifests must be generated before joint search")
        self.base = Layout(PROFILE,expected_counts=None if cifar else (53,6,6,41))
        self.sites = tuple([s for s, family in self.base.rows if family == f] for f in (0, 1, 3))
        self.slots = [{site: i for i, site in enumerate(sites)} for sites in self.sites]
        old_mask = np.asarray(read(SPACE_MANIFEST)["allowed"], bool)
        self.valid = [np.ones((5, len(sites), len(options)), bool)
                      for sites, options in zip(self.sites, CHOICES)]
        self.valid[1][..., :12] = old_mask.reshape(5, len(self.sites[1]), 12)
        check = OUT / "route-check.json"
        if check.exists():
            self.valid[1][..., -2:] = np.asarray(read(check)["allowed"], bool)

    def constant(self, activation, attention, norm):
        return [np.full((5, len(sites)), options.index(choice), np.int32)
                for sites, options, choice in zip(self.sites, CHOICES, (activation, attention, norm))]

    def validate(self, codes):
        if len(codes) != len(GROUPS):
            raise ValueError("Incomplete function table")
        for group, code, valid in zip(GROUPS, codes, self.valid):
            a = np.asarray(code)
            if (a.shape != valid.shape[:2] or a.dtype.kind not in "iu" or
                    np.any(a < 0) or np.any(a >= valid.shape[-1]) or
                    not np.take_along_axis(valid, a[..., None], -1).all()):
                raise ValueError(f"Invalid {group} choices")

    def policies(self, codes, official=False):
        self.validate(codes)
        policies = []
        for t in range(5):
            step = {}
            for g, (sites, options) in enumerate(zip(self.sites, CHOICES)):
                for i, site in enumerate(sites):
                    choice = options[codes[g][t][i]]
                    fields = (("silu",), ("exp", "recip"), ("norm",))[g]
                    values = choice if g == 1 else (choice,)
                    step[site] = dict(zip(fields, ("native",) * len(fields) if official else values))
            policies.append(step)
        return policies

    def key(self, g, site, choice):
        kind = "-".join(choice) if g == 1 else choice
        return "|".join(map(str, self.base.circuit(site, (0, 1, 3)[g], kind)))


class Prices:
    def __init__(self, space, new, baseline):
        old = read(OLD / "cost-targets.json")
        self.budgets = np.asarray(baseline) * BUDGET_FRACTIONS
        if _CFG.get('dataset')=='cifar10':
            frozen=read(OUT/'budget.json')['budgets']
            self.budgets=np.asarray([frozen[field] for field in COST_FIELDS],float)
        self.anchor = np.asarray(old["uniform_anchor"], dtype=float)
        records = {**old["prices"], **new}
        self.delta = []
        for g, (sites, options) in enumerate(zip(space.sites, CHOICES)):
            arr = np.array([[[records[space.key(g, site, op)][m] for m in COST_FIELDS]
                             for op in options] for site in sites])
            ref = (UNIFORM[0], (UNIFORM[1], UNIFORM[2]), UNIFORM[3])[g]
            if _CFG.get('dataset')=='cifar10':
                policy=read(OUT/'uniform-policy.json')
                if any(policy[t]!=policy[0] for t in range(1,5)):
                    raise ValueError('cost anchor must use a timestep-independent policy')
                chosen=[options.index((policy[0][site]['exp'],policy[0][site]['recip']) if g==1 else
                         policy[0][site]['silu' if g==0 else 'norm']) for site in sites]
                arr-=arr[np.arange(len(sites)),chosen][:,None,:].copy()
            else:arr -= arr[:, options.index(ref):options.index(ref)+1, :].copy()
            on, off = old["online_time_coefficients"], old["offline_time_coefficients"]
            arr[..., 0] = on[0] * arr[..., 0] + on[1] * arr[..., 1] / 2**30
            arr[..., 3] = off[0] * arr[..., 3] + off[1] * arr[..., 4] / 2**30
            self.delta.append(arr)
        # Two extra measured networks isolate the switch to centered attention
        # and then the switch to ReLU. Timings from the old secant regressions
        # alone extrapolate far outside their original calibration range.
        filename=OUT/"timing-anchors.json"
        if filename.is_file():
            anchors=read(filename)
            for g,label in ((1,"attention"),(0,"activation")):
                reference=anchors[label]
                codes=[np.asarray(c) for c in reference["codes"]]
                residual=np.asarray(reference["measured"])-self.discrete(codes)
                weights=np.asarray([np.prod(space.base.events[s]["shape"][1:]) for s in space.sites[g]],float)
                weights/=5*weights.sum()
                for field in (0,3):
                    self.delta[g][:,-2:,field]+=weights[:,None]*residual[field]

    def estimates(self, probs, xp):
        return xp.asarray(self.anchor) + sum(xp.einsum("tsk,skm->m", p, xp.asarray(d))
                                            for p, d in zip(probs, self.delta))

    def discrete(self, codes):
        return self.estimates([np.eye(len(o))[c] for c,o in zip(codes, CHOICES)], np)

    def project(self, logits, valid):
        """Maximum learned log-score under all estimates, one legal circuit per site."""
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import block_diag, csr_matrix, vstack
        scores = np.concatenate([a.ravel() for a in logits])
        masks = np.concatenate([v.ravel() for v in valid])
        blocks = [np.kron(np.eye(a.shape[0]*a.shape[1]), np.ones(a.shape[2])) for a in logits]
        one = block_diag(blocks, format="csr")
        prices = np.concatenate([np.broadcast_to(d, (5, *d.shape)).reshape(-1, 5)
                                 for d in self.delta]).T / self.budgets[:, None]
        constraint = LinearConstraint(vstack([one, csr_matrix(prices)]),
                                      np.r_[np.ones(one.shape[0]), np.full(5, -np.inf)],
                                      np.r_[np.ones(one.shape[0]), 1-self.anchor/self.budgets])
        res = milp(-scores, integrality=np.ones(len(scores)), bounds=Bounds(0, masks.astype(float)),
                   constraints=constraint, options={"time_limit": 90, "mip_rel_gap": .002})
        method = "budget-constrained learned scores"
        if res.x is None:
            if res.status not in (1, 2):
                raise RuntimeError(f"No integer incumbent: {res.message}")
            # A timeout or infeasible estimate still permits a real SHARK measurement.
            from scipy.sparse import hstack
            mat=vstack([one,csr_matrix(prices)],format="csr")
            mat=hstack([mat,csr_matrix(np.r_[np.zeros(one.shape[0]),-np.ones(5)][:,None])])
            penalty=np.r_[-scores/(max(1.,np.abs(scores).sum())*1e3), 1.]
            relaxed=milp(penalty,integrality=np.r_[np.ones(len(scores)),0],
                         bounds=Bounds(0,np.r_[masks.astype(float),np.inf]),
                         constraints=LinearConstraint(mat,constraint.lb,constraint.ub),
                         options={"time_limit":90,"mip_rel_gap":.002})
            if relaxed.x is None: raise RuntimeError(relaxed.message)
            res=relaxed
            method = "minimum predicted budget overrun"
        codes, offset = [], 0
        for a in logits:
            codes.append(res.x[offset:offset+a.size].reshape(a.shape).argmax(-1))
            offset += a.size
        if res.x.size==scores.size and np.any(self.discrete(codes) > self.budgets * (1+1e-6)):
            raise ValueError("Discrete solution exceeded its predicted budget")
        gap = getattr(res, "mip_gap", None)
        self.projection = dict(method=method, solver_status=int(res.status), message=str(res.message),
                               relative_gap=float(gap) if gap is not None and np.isfinite(gap) else None)
        return codes
