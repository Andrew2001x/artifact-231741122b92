"""Fixed deployment budgets and loss used by the four joint searches."""
OBJECTIVE_VERSION="five-step-trained-fssdm-priorities-v5"
REFERENCE_MSE_VERSION="native-3341-calibration-mse-v1"
VALIDATION_TIME_SEED=730519
VALIDATION_NOISE_SEED=730520
COST_FIELDS=("online_s","comm_B","endpoint_calls","offline_s","key_B")
BUDGET_FRACTIONS=(.60,.60,.60,.80,.80)
FINAL_FID_FRACTION=.50
TARGET_TIERS=(("fid",),("online_s",),("comm_B","endpoint_calls"),("offline_s",),("key_B",))
# The smooth loss uses ordinal resource weights. Measured selection uses the tiers directly.
PENALTY_WEIGHTS=tuple(rank/13 for rank in (4,3,3,2,1))
PENALTY_STRENGTH=1.
COST_BASELINE="official-3342"
COST_CALIBRATION="cost-targets.json"
ROUND_DEFINITION="SHARK network_total: one endpoint's send plus receive calls, checked against its peer"


def search_loss(mse, reference_mse, ratios, xp):
    excess=xp.maximum(ratios-1.,0.)
    return mse/reference_mse + PENALTY_STRENGTH*xp.sum(xp.asarray(PENALTY_WEIGHTS)*excess)


def cost_priority(ratios):
    """Rank excesses without letting savings on one resource offset another's violation."""
    time,traffic,calls,dealer,keys=(max(0.,v-1.) for v in ratios)
    return time,max(traffic,calls),traffic+calls,dealer,keys
