"""Full checkpoint topology and the per-site, per-timestep policy format."""
from pathlib import Path
import numpy as np

from .io import read, sha
from .fair_ddpm_objective import BUDGET_FRACTIONS, COST_BASELINE, COST_CALIBRATION, COST_FIELDS, OBJECTIVE_VERSION
from .operators import EXP, NORM, RECIP, SILU

OUT=Path("results/fair_ddpm_v1")
TIMES=(801,601,401,201,1)
FAMILIES=("silu","exp","recip","norm")
OPTIONS=(SILU,(*EXP,"e_pow4"),RECIP,NORM)
UNIFORM=("s_gate","e_pow4","r_secant","g_quadratic")


class Layout:
    def __init__(self,profile="results/profile.json",expected_counts=(53,6,6,41)):
        record=read(profile)
        self.events=record['events'] if 'events' in record else record['nonlinear_sites']
        groups=[[s for s in sorted(self.events) if self.events[s]["family"]==f]
                for f in ("silu","softmax","softmax","groupnorm")]
        self.rows=[(s,f) for f,sites in enumerate(groups) for s in sites]
        if expected_counts is not None and tuple(map(len,groups))!=tuple(expected_counts):
            raise ValueError(f"profile family counts changed: {list(map(len,groups))}")
        self.slots={key:i for i,key in enumerate(self.rows)}
        self.valid=np.asarray([[k<len(OPTIONS[f]) for k in range(4)] for s,f in self.rows])
        row=[OPTIONS[f].index(UNIFORM[f]) for s,f in self.rows]
        self.uniform=np.tile(row,(len(TIMES),1)).astype(np.int32)
        self.attention=groups[1]

    def policies(self, codes, official=False):
        codes=np.asarray(codes)
        if codes.shape!=self.uniform.shape or not np.issubdtype(codes.dtype,np.integer):
            raise ValueError(f"Expected a {len(TIMES)} by {len(self.rows)} integer function table")
        result=[]
        for step in codes:
            policy={}
            for (site,f),index in zip(self.rows,step):
                if not 0<=index<len(OPTIONS[f]):
                    raise ValueError((site,index))
                policy.setdefault(site,{})[FAMILIES[f]]="native" if official else OPTIONS[f][index]
            result.append(policy)
        return result

    def circuit(self, site, family, choice):
        shape=list(self.events[site]["shape"][1:])
        if family==1: shape.append(1)
        elif len(shape)==1: shape=[1,1,*shape]
        return (("silu","softmax",None,"norm_affine")[family],choice,*shape)


class CircuitCosts:
    def __init__(self, layout, prices, fields):
        def price(circuit):
            item=prices["|".join(map(str,circuit))]
            return [item[f] for f in fields]
        self.linear=np.zeros((106,4,len(fields)))
        self.att=np.zeros((6,4,3,len(fields)))
        for i,(site,f) in enumerate(layout.rows):
            if f==1:
                for e,exp in enumerate(OPTIONS[1]):
                    for r,rec in enumerate(RECIP):
                        self.att[i-53,e,r]=price(layout.circuit(site,f,exp+"-"+rec))
            elif f!=2:
                for k,choice in enumerate(OPTIONS[f]):
                    self.linear[i,k]=price(layout.circuit(site,f,choice))
        self.ref=self.variable(np.eye(4)[layout.uniform],np)

    def variable(self,p,xp):
        return (xp.einsum("tsk,skm->m",p,xp.asarray(self.linear))+
                xp.einsum("tse,tsr,serm->m",p[:,53:59],p[:,59:65,:3],xp.asarray(self.att)))


class Cost(CircuitCosts):
    """Original two-field SHARK calibration, still needed for the uniform anchor."""
    def __init__(self, layout):
        data=read(OUT/"cost.json")
        self.anchor=np.asarray(data["anchor"])
        self.coeffs=np.asarray(data["time_coefficients"])
        super().__init__(layout,data["prices"],("offline_s","key_B"))

    def ratios(self,p,xp):
        delta=self.variable(p,xp)-xp.asarray(self.ref)
        ds=self.coeffs[0]*delta[0]+self.coeffs[1]*(delta[1]/2**30)
        return 1+xp.stack((ds,delta[1]))/xp.asarray(self.anchor)


class SearchCost(CircuitCosts):
    def __init__(self,layout):
        data=read(OUT/COST_CALIBRATION)
        if (data["version"]!=OBJECTIVE_VERSION or tuple(data["fields"])!=COST_FIELDS
                or tuple(data["budget_fractions"])!=BUDGET_FRACTIONS):
            raise ValueError("Incompatible five-step cost calibration")
        self.official_receipts=tuple(data.get("fssdm_receipts",()))
        self.preflight_only=bool(data.get("preflight_only",False))
        if not self.preflight_only:
            done=read(OUT/COST_BASELINE/"done.json")
            if (data.get("baseline_checkpoint")!=COST_BASELINE or done["role"]!="official" or done["seed"]!=3342
                    or done["updates"]!=40000 or done["source_sha256"] is not None
                    or data.get("baseline_checkpoint_sha256")!=done["checkpoint_sha256"]
                    or sha(OUT/COST_BASELINE/"weights.npz")!=done["checkpoint_sha256"]):
                raise ValueError("Search requires the official approximation-trained 40000-update checkpoint")
        self.anchor=np.asarray(data["uniform_anchor"],dtype=float)
        self.budgets=np.asarray(data["budgets"],dtype=float)
        self.online=np.asarray(data["online_time_coefficients"],dtype=float)
        self.offline=np.asarray(data["offline_time_coefficients"],dtype=float)
        if (self.budgets.shape!=(len(COST_FIELDS),) or not np.isfinite(self.budgets).all() or min(self.budgets)<=0
                or not np.allclose(self.budgets,np.asarray(data["official_fssdm"])*BUDGET_FRACTIONS)):
            raise ValueError("Invalid FSSDM budgets")
        super().__init__(layout,data["prices"],COST_FIELDS)

    def estimates(self,p,xp):
        online,traffic,calls,offline,keys=self.variable(p,xp)-xp.asarray(self.ref)
        online_delta=self.online[0]*online+self.online[1]*(traffic/2**30)
        offline_delta=self.offline[0]*offline+self.offline[1]*(keys/2**30)
        return xp.asarray(self.anchor)+xp.stack((online_delta,traffic,calls,offline_delta,keys))

    def ratios(self,p,xp):
        return self.estimates(p,xp)/xp.asarray(self.budgets)
