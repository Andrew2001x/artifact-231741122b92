"""Check whether the uniform route can be matched on both additive byte budgets."""
import csv
from collections import Counter
from hashlib import sha256
from itertools import product
from math import prod

import numpy as np

from .io import read, save, sha
from .site_space import AUDIT, GROUPS, OUT, families, measured, uniform


def count_routes(groups):
    """Merge equivalent byte totals. Prune only when the key budget cannot be met."""
    remaining_key_min = [0] * (len(groups) + 1)
    for i in reversed(range(len(groups))):
        remaining_key_min[i] = remaining_key_min[i + 1] + min(key for _, key, _ in groups[i][1])
    history = [Counter({(0, 0): 1})]
    for i, (_, options) in enumerate(groups):
        after = Counter()
        for (key, comm), count in history[-1].items():
            for _, key_delta, comm_delta in options:
                new_key = key + key_delta
                if new_key + remaining_key_min[i + 1] <= 0:
                    after[new_key, comm + comm_delta] += count
        history.append(after)
    return history


def recover_routes(groups, history, layer, key, comm, route):
    """Recover distinct routes that contributed to a feasible final cost total."""
    if layer == 0:
        yield route.copy()
        return
    indices, options = groups[layer - 1]
    for choices, dk, dc in options:
        previous = key - dk, comm - dc
        if previous in history[layer - 1]:
            route[list(indices)] = choices
            yield from recover_routes(groups, history, layer - 1, *previous, route)


def cost_blocks():
    # Each attention cost depends on both its exponent and its reciprocal. The
    # allowed reciprocal pairs couple the two attention sites into one block.
    activations, attention, norms = families()
    dims = len(activations)
    norm_start = dims + len(attention) + 1
    blocks = [(name, (i,)) for i, name in enumerate(activations)]
    blocks.append(("joint attention", tuple(range(dims, norm_start))))
    blocks.extend((name, (norm_start + i,)) for i, name in enumerate(norms))
    if [i for _, indices in blocks for i in indices] != list(range(len(GROUPS))):
        raise ValueError("The cost blocks must partition the complete architecture row")
    return blocks


def main():
    pairs = read(OUT / "space.json")["pairs"]
    costs = read(OUT / "cost-table.json")
    sites = read(AUDIT)["sites"]
    ref = np.asarray(uniform("uniform", pairs))
    reference_cost = measured(ref, pairs, costs, sites)
    weight = 128
    blocks = cost_blocks()

    def delta(action):
        value = measured(action, pairs, costs, sites) - reference_cost
        if not np.array_equal(value, value.astype(np.int64)):
            raise ValueError("Expected integer byte deltas")
        return tuple(map(int, value))

    rows = []
    groups = []
    for name, indices in blocks:
        default = tuple(int(ref[i]) for i in indices)
        options = [(default, 0, 0)]
        for choices in product(*(range(int(GROUPS[i])) for i in indices)):
            if choices == default:
                continue
            route = ref.copy()
            route[list(indices)] = choices
            key, comm = delta(route)
            options.append((choices, key, comm))
            rows.append(dict(block=name, indices=indices, choices=choices, key_delta_B=key,
                             communication_delta_B=comm, weighted_delta=key + weight * comm))
        groups.append((indices, options))

    history = count_routes(groups)
    totals = history[-1]
    allowances = (0, 64 * 1024, 128 * 1024)
    counts = {str(extra): sum(count for (_, comm), count in totals.items() if comm <= extra)
              for extra in allowances}
    # Export the tractable illustrative relaxed set. The registered budget is zero extra bytes.
    examples = []
    extra = allowances[-1]
    if counts[str(extra)] <= 256:
        for (key, comm), count in sorted(totals.items()):
            if comm > extra:
                continue
            for action in recover_routes(groups, history, len(groups), key, comm, ref.copy()):
                if delta(action) != (key, comm):
                    raise ValueError("Recovered route disagrees with the cost estimator")
                uid = sha256(action.astype(np.uint8).tobytes()).hexdigest()[:16]
                examples.append(dict(id=uid, action=action.tolist(), key_delta_B=key, communication_delta_B=comm))
        if len({r["id"] for r in examples}) != counts[str(extra)]:
            raise ValueError("Incomplete recovery of feasible routes")

    # Check the public cost estimator against all trained routes for which
    # matched end-to-end median measurements already exist.
    with (OUT / "comparison.csv").open(encoding="utf-8-sig", newline="") as fp:
        actual = {row["id"]: row for row in csv.DictReader(fp)}
    anchor = next(r for r in actual.values() if r["sources"] == "uniform")
    if read(OUT / "refits" / anchor["id"] / "candidate.json")["action"] != ref.tolist():
        raise ValueError("The measured anchor differs from the uniform route")
    errors = {}
    for candidate in read(OUT / "validation-freeze.json")["candidates"]:
        key, comm = delta(candidate["action"])
        observed = actual[candidate["id"]]
        errors[candidate["id"]] = dict(
            key_B=int(observed["key_B"]) - int(anchor["key_B"]) - key,
            communication_B=int(observed["comm_B"]) - int(anchor["comm_B"]) - comm)

    gap = min(r["weighted_delta"] for r in rows)
    if gap > 0 and counts["0"] != 1:
        raise ValueError("Weighted certificate and exact budget count disagree")
    nonuniform_comm = [c for (k, c), count in totals.items() if count > int((k, c) == (0, 0))]
    result = dict(scope="Five-step additive SHARK operator-byte estimator, both budgets at the uniform control",
                  proof="The difference for a full route is the sum of its changed block differences. "
                        "A strictly positive weighted difference excludes matching both byte budgets.",
                  end_to_end_global_certificate=False,
                  inputs_sha256={str(p): sha(p) for p in (AUDIT, OUT / "space.json", OUT / "cost-table.json", OUT / "comparison.csv")},
                  uniform_id=anchor["id"], measured_uniform_key_B=int(anchor["key_B"]),
                  measured_uniform_communication_B=int(anchor["comm_B"]), domain_size=str(prod(map(int, GROUPS))),
                  cost_blocks=len(blocks), alternatives_checked=len(rows), communication_weight=weight,
                  minimum_nonuniform_weighted_delta=gap,
                  uniform_only_within_both_estimated_budgets=(gap > 0),
                  configurations_within_uniform_key_budget=sum(totals.values()),
                  routes_within_key_budget_by_extra_communication_B=counts,
                  minimum_communication_delta_B_for_nonuniform_within_key_budget=min(nonuniform_comm, default=None),
                  illustrative_routes_with_128KiB_extra_estimated_communication=examples,
                  observed_minus_estimated_bytes=errors, nondefault_block_alternatives=rows)
    path = OUT / "cost-certificate.json"
    save(path, result)
    print(f"{path}: {len(blocks)} blocks, {len(rows)} alternatives, minimum weighted delta {gap:,}")
    print(f"Within the key budget: {sum(totals.values()):,} routes. Joint budget counts by extra online bytes: {counts}")


if __name__ == "__main__":
    main()
