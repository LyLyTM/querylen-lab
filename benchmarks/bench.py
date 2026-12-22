"""Benchmarks for querylen-lab.  Run: python3 -m benchmarks.bench

Eight tables, all exact (Fraction) except where a mean over seeded trials
is reported as a float.  Only the abstract of arXiv:2612.35128 was read;
these are small-scale reconstructions, not the paper's corpus results.
"""

import random
import time
from fractions import Fraction

from querylen.core import (
    balanced_lengths,
    block_tree,
    canonical_tree,
    census,
    cluster_tree,
    entropy_bits,
    expected,
    heuristic,
    huffman_tree,
    leaf_depths,
    length_distribution,
    lower_bound_fixed,
    oracle_dp,
    rearrange_equal_length,
)


def F(xs):
    return [Fraction(x) for x in xs]


def mean(xs):
    return sum(xs) / len(xs)


def table1_census():
    print("== 1. Census of the Huffman-optimal class (all labelled trees) ==")
    cases = [
        ("uniform5", [1] * 5),
        ("uniform6", [1] * 6),
        ("uniform7", [1] * 7),
        ("dyadic [1,1,1,1,2,4,8]", [1, 1, 1, 1, 2, 4, 8]),
        ("fibonacci", [1, 1, 2, 3, 5, 8, 13]),
        ("skew [50,25,12,6,4,2,1]", [50, 25, 12, 6, 4, 2, 1]),
        ("text-ish n=8", [12, 9, 8, 7, 6, 5, 4, 3]),
        ("ties [2,2,2,2,3,3,4,4]", [2, 2, 2, 2, 3, 3, 4, 4]),
    ]
    for name, xs in cases:
        w = F(xs)
        c = census(w)
        creation_q = expected(huffman_tree(w, "creation"), w)[1]
        red = float((creation_q - c["best_eq"]) / creation_q * 100) if creation_q else 0.0
        print(f"{name:28s} trees={c['trees']:6d} E[l]={float(c['min_el']):.4f} "
              f"E[q] best={float(c['best_eq']):.4f} creation={float(creation_q):.4f} "
              f"worst-optimal={float(c['worst_eq_optimal']):.4f} red={red:5.1f}% "
              f"optimal trees={c['optimal_trees']} dists={len(c['distributions'])}")
        for dist in sorted(c["distributions"]):
            print(f"    dist {dist}: {c['distributions'][dist]:4d} trees, "
                  f"best E[q]={float(c['best_eq_by_distribution'][dist]):.4f}")


def table2_random_oracle():
    print("\n== 2. Random weights vs exact oracle (n=8..10, 30 trials) ==")
    rng = random.Random(7)
    reds, fixed_gaps, misses, already = [], [], 0, 0
    for trial in range(30):
        n = rng.choice([8, 9, 10])
        w = F([rng.randint(1, 20) for _ in range(n)])
        _, eq, _ = oracle_dp(w)
        creation = huffman_tree(w, "creation")
        creation_q = expected(creation, w)[1]
        fixed_q = lower_bound_fixed(w, list(length_distribution(creation)))
        _, heur_q, _, _, _ = heuristic(w, restarts=40, seed=trial)
        misses += heur_q > eq
        already += creation_q == eq
        if creation_q:
            reds.append(float((creation_q - eq) / creation_q))
        fixed_gaps.append(float(fixed_q - eq))
    print(f"heuristic misses oracle: {misses}/30; creation already optimal: {already}/30")
    print(f"E[q] reduction vs creation: mean {mean(reds) * 100:.1f}%, max {max(reds) * 100:.1f}%")
    print(f"fixed creation-distribution gap to global optimum: "
          f"mean {mean(fixed_gaps):.4f}, max {max(fixed_gaps):.4f}")


def table3_distribution_selection():
    print("\n== 3. When distribution selection matters (dyadic-ish weights) ==")
    rng = random.Random(21)
    trials = 160
    suboptimal = 0
    gaps = []
    worst = None
    for trial in range(trials):
        n = rng.choice([6, 7, 8, 9, 10])
        kind = trial % 4
        if kind == 0:
            w = F([2 ** rng.randint(0, 5) for _ in range(n)])
        elif kind == 1:
            w = F([rng.choice([1, 1, 2, 3, 4, 6, 8, 12]) for _ in range(n)])
        elif kind == 2:
            w = F([rng.randint(1, 6) for _ in range(n)])
        else:
            w = F([rng.choice([1, 2, 4]) for _ in range(n)])
        _, eq, oracle_tree = oracle_dp(w)
        creation_dist = length_distribution(huffman_tree(w, "creation"))
        fixed_q = lower_bound_fixed(w, list(creation_dist))
        gap = fixed_q - eq
        gaps.append(float(gap))
        if gap > 0:
            suboptimal += 1
            if worst is None or gap > worst[0]:
                worst = (gap, [int(x) for x in w], eq, fixed_q,
                         creation_dist, length_distribution(oracle_tree))
    print(f"creation distribution suboptimal: {suboptimal}/{trials} "
          f"({suboptimal / trials * 100:.1f}%), mean gap {mean(gaps):.4f}")
    gap, xs, eq, fixed_q, cdist, odist = worst
    print(f"worst: w={xs} E[q] optimal={float(eq):.4f} fixed-creation={float(fixed_q):.4f} "
          f"gap={float(gap):.4f}")
    print(f"  creation dist {cdist} -> optimal dist {odist}")


def table4_bound_and_construction():
    print("\n== 4. Fixed-distribution lower bound: tightness and greedy gaps ==")
    rng = random.Random(5)
    checked = 0
    canonical_gaps, cluster_gaps = [], []
    for _ in range(120):
        n = rng.choice([8, 16, 32, 64, 128, 256])
        kind = rng.randrange(3)
        if kind == 0:
            w = F([rng.randint(1, 100) for _ in range(n)])
        elif kind == 1:
            w = F([2 ** rng.randint(0, 8) for _ in range(n)])
        else:
            w = [Fraction(10000, i + 1) for i in range(n)]
            rng.shuffle(w)
        ref = huffman_tree(w, "creation")
        dist = length_distribution(ref)
        lb = lower_bound_fixed(w, list(dist))
        bt_q = expected(block_tree(w, dist), w)[1]
        assert bt_q == lb
        checked += 1
        lengths = leaf_depths(ref)
        canonical_gaps.append(float(
            expected(rearrange_equal_length(canonical_tree(lengths), w), w)[1] - lb))
        cluster_gaps.append(float(
            expected(rearrange_equal_length(cluster_tree(lengths, w), w), w)[1] - lb))
    print(f"block_tree attains the lower bound exactly: {checked}/{checked} "
          f"(n up to 256, three weight families)")
    print(f"canonical arrangement gap above bound: mean {mean(canonical_gaps):.4f}, "
          f"max {max(canonical_gaps):.4f}, tight {sum(g == 0 for g in canonical_gaps)}/{checked}")
    print(f"cluster-pairing greedy gap above bound: mean {mean(cluster_gaps):.4f}, "
          f"max {max(cluster_gaps):.4f}, tight {sum(g == 0 for g in cluster_gaps)}/{checked}")


def table5_scaling():
    print("\n== 5. Scaling: creation Huffman vs fixed-dist block vs selection ==")
    rng = random.Random(11)
    for n in (16, 32, 64, 128, 256):
        for kind in ("uniform-int", "zipf", "dyadic"):
            creation_qs, fixed_qs, heur_qs, els = [], [], [], []
            trials = 10 if n <= 64 else 6
            for trial in range(trials):
                if kind == "uniform-int":
                    w = F([rng.randint(1, 100) for _ in range(n)])
                elif kind == "zipf":
                    w = [Fraction(10000, i + 1) for i in range(n)]
                    rng.shuffle(w)
                else:
                    w = F([2 ** rng.randint(0, 7) for _ in range(n)])
                creation = huffman_tree(w, "creation")
                el, creation_q, _, _ = expected(creation, w)
                fixed_q = lower_bound_fixed(w, list(length_distribution(creation)))
                _, heur_q, _, _, _ = heuristic(w, restarts=20, seed=trial)
                els.append(float(el))
                creation_qs.append(float(creation_q))
                fixed_qs.append(float(fixed_q))
                heur_qs.append(float(heur_q))
            red = (mean(creation_qs) - mean(heur_qs)) / mean(creation_qs) * 100
            print(f"n={n:3d} {kind:11s} E[l]={mean(els):.3f} E[q] creation={mean(creation_qs):.3f} "
                  f"fixed-block={mean(fixed_qs):.3f} selection={mean(heur_qs):.3f} red={red:5.1f}%")


def table6_pareto():
    print("\n== 6. Trade-off: paying expected length to buy query length ==")
    for name, xs in [("text-ish", [12, 9, 8, 7, 6, 5, 4, 3]),
                     ("one heavy", [100, 1, 1, 1, 1, 1, 1, 1]),
                     ("dyadic ties", [1, 1, 1, 1, 2, 4, 8])]:
        w = F(xs)
        frontier = census(w)["pareto"] if len(xs) <= 8 else []
        el, eq, _ = oracle_dp(w)
        el2, eq2, _ = oracle_dp(w, objective="query-first")
        balanced_q = expected(block_tree(w, balanced_lengths(len(xs))), w)
        print(f"{name}: Huffman E[l]={float(el):.4f} E[q]={float(eq):.4f} | "
              f"query-first E[l]={float(el2):.4f} E[q]={float(eq2):.4f} | "
              f"balanced E[l]={float(balanced_q[0]):.4f} E[q]={float(balanced_q[1]):.4f}")
        print("  Pareto (E[l], E[q]): " +
              ", ".join(f"({float(a):.3f}, {float(b):.3f})" for a, b in frontier[:8]))


def table7_perturbation_and_skip():
    print("\n== 7. Estimated weights, and what skipping actually saves ==")
    rng = random.Random(13)
    for noise in (0.0, 0.1, 0.3, 1.0):
        el_penalties, eq_gaps = [], []
        for trial in range(16):
            n = 32
            w = [Fraction(rng.randint(1, 100)) for _ in range(n)]
            est = [Fraction(max(1, round(float(x) * (1 + rng.uniform(-noise, noise)))))
                   for x in w]
            _, _, tree, _, _ = heuristic(est, restarts=10, seed=trial)
            el_true, eq_true, _, _ = expected(tree, w)
            el_opt = expected(huffman_tree(w), w)[0]
            _, eq_opt, _, _, _ = heuristic(w, restarts=10, seed=trial)
            el_penalties.append(float(el_true - el_opt))
            eq_gaps.append(float(eq_true - eq_opt))
        print(f"weight noise +/-{noise * 100:4.0f}%: E[l] penalty mean {mean(el_penalties):.4f}, "
              f"E[q] gap vs true optimum mean {mean(eq_gaps):.4f}")
    # Skip simulation: read q bits instead of l bits per skipped codeword.
    rng = random.Random(17)
    w = [Fraction(10000, i + 1) for i in range(64)]
    creation = huffman_tree(w, "creation")
    _, _, tree, _, _ = heuristic(w, restarts=20, seed=0)
    for name, t in (("creation", creation), ("optimised", tree)):
        el, eq, lengths, queries = expected(t, w)
        total = float(sum(w))
        probs = [float(x) / total for x in w]
        read_l = read_q = 0
        for _ in range(20000):
            s = rng.choices(range(64), weights=probs)[0]
            read_l += lengths[s]
            read_q += queries[s]
        print(f"skip 20000 codewords ({name}): read {read_q} bits by query length "
              f"vs {read_l} full ({read_q / read_l * 100:.1f}%), "
              f"E[l]={float(el):.3f} E[q]={float(eq):.3f} entropy={entropy_bits(w):.3f}")


def table8_dyadic_family():
    print("\n== 8. Structured dyadic families (recurrent Huffman ties) ==")
    families = [
        [1, 1, 1, 1, 2, 4, 8],
        [1] * 6 + [2, 4, 8, 16],
        [1] * 12 + [2, 4, 8, 16, 32],
        [1] * 24 + [2, 4, 8, 16, 32, 64],
        [2, 2, 2, 2, 3, 3, 4, 4],
        [1, 1, 2, 2, 4, 4, 8, 8, 16, 16],
        [1] * 10 + [2, 2, 4, 8],
    ]
    for xs in families:
        w = F(xs)
        creation = huffman_tree(w, "creation")
        el, creation_q, _, _ = expected(creation, w)
        fixed_q = lower_bound_fixed(w, list(length_distribution(creation)))
        _, heur_q, _, dist, seen = heuristic(w, restarts=60, seed=0)
        oracle = ""
        if len(xs) <= 12:
            oracle = f" oracle={float(oracle_dp(w)[1]):.4f}"
        print(f"n={len(xs):2d} w[:6]={xs[:6]}... E[l]={float(el):.4f} "
              f"E[q] creation={float(creation_q):.4f} fixed={float(fixed_q):.4f} "
              f"selection={float(heur_q):.4f}{oracle} dists seen={seen}")


def main():
    start = time.time()
    table1_census()
    table2_random_oracle()
    table3_distribution_selection()
    table4_bound_and_construction()
    table5_scaling()
    table6_pareto()
    table7_perturbation_and_skip()
    table8_dyadic_family()
    print(f"\nTotal benchmark time: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
