"""Public activation policy used by both five-step backends."""

PARENT = "A32d2_decoder"
VARIANT = "A32d2_encdec_gate"


def encoder_decoder_gate(schedule):
    result = []
    for step in schedule:
        row = {stage: dict(policy) for stage, policy in step.items()}
        for stage in ("encoder", "decoder"):
            if row[stage]["silu"] == "s_secant":
                row[stage]["silu"] = "s_gate"
        result.append(row)
    return result
