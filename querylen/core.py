"""Query-length optimization inside the class of Huffman-optimal prefix codes.

Explicit small-scale reconstruction of the problem in Lu, He, Lin, Tang and
Ma, "Query-Length Optimization for Optimal Prefix Codes in Random Access
Storage" (arXiv:2612.35128).  Only the abstract was read; this module does
not reproduce the paper's algorithms or corpus experiments.  It rebuilds
the problem from the definition and studies it with exact oracles:

* a code is a full binary tree whose leaves are symbols ``0..n-1`` with
  positive weights (``Fraction`` throughout, so every expectation below is
  exact);
* the codeword length ``l_i`` is the leaf depth;
* the query length ``q_i`` is the smallest number of leading bits that
  determines ``l_i`` from the codebook, i.e. the depth of the highest
  ancestor of leaf ``i`` whose subtree has all leaves at the same depth
  (``q_i = 0`` when every codeword has the same length);
* primary objective: minimise expected length ``E[l]`` (Huffman);
  secondary objective: minimise expected query length ``E[q]``.

Key constructions implemented here:

* ``oracle_dp`` -- exact lexicographic optimum by DP over symbol subsets
  (the uniform-subtree observation makes the state one subset + depth);
* ``census`` -- enumerate every labelled full binary tree (n <= 8) and
  report how much freedom the Huffman-optimal class really contains;
* ``lower_bound_fixed`` -- for a prescribed length distribution, leaves of
  length ``l`` split into uniform blocks of size ``2**(l-q)``; binary
  decomposition of each count ``c_l`` with the heaviest leaves in the
  largest blocks lower-bounds ``E[q]``;
* ``block_tree`` -- a construction attaining that bound exactly: the
  blocks themselves form a prefix code (their Kraft sum is 1), so build a
  canonical tree over block roots and expand each block into a complete
  subtree.  Hence fixed-distribution optimisation is solved exactly;
* ``heuristic`` -- distribution selection over optimal length
  distributions, searched through Huffman tie-breaking variants and
  random tie restarts, each distribution then solved by ``block_tree``.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

Tree = object  # int leaf, or (left, right) tuple


def _check_weights(w):
    w = [Fraction(x) for x in w]
    if len(w) < 2:
        raise ValueError("need at least two symbols")
    if any(x <= 0 for x in w):
        raise ValueError("weights must be positive")
    return w


# --------------------------------------------------------------------------
# Tree measurements
# --------------------------------------------------------------------------

def leaf_depths(t, d=0):
    if isinstance(t, int):
        return {t: d}
    out = leaf_depths(t[0], d + 1)
    out.update(leaf_depths(t[1], d + 1))
    return out


def uniform_height(t):
    """Relative leaf depth if every leaf is at that depth, else None."""
    if isinstance(t, int):
        return 0
    a = uniform_height(t[0])
    b = uniform_height(t[1])
    if a is not None and a == b:
        return a + 1
    return None


def query_lengths(t, d=0):
    if uniform_height(t) is not None:
        return {s: d for s in leaf_depths(t)}
    out = query_lengths(t[0], d + 1)
    out.update(query_lengths(t[1], d + 1))
    return out


def codewords(t, prefix=""):
    if isinstance(t, int):
        return {t: prefix}
    out = codewords(t[0], prefix + "0")
    out.update(codewords(t[1], prefix + "1"))
    return out


def expected(t, w):
    """Return (E[l], E[q], lengths dict, query dict), exact Fractions."""
    w = _check_weights(w)
    lengths = leaf_depths(t)
    queries = query_lengths(t)
    if set(lengths) != set(range(len(w))):
        raise ValueError("tree leaves must be exactly the symbols 0..n-1")
    total = sum(w)
    el = sum(w[i] * lengths[i] for i in lengths) / total
    eq = sum(w[i] * queries[i] for i in queries) / total
    return el, eq, lengths, queries


def entropy_bits(w):
    w = _check_weights(w)
    total = float(sum(w))
    return -sum((float(x) / total) * math.log2(float(x) / total) for x in w)


def length_distribution(t):
    return tuple(sorted(leaf_depths(t).values()))


def kraft_sum(lengths):
    return sum(Fraction(1, 2 ** l) for l in lengths)


# --------------------------------------------------------------------------
# Exact oracles
# --------------------------------------------------------------------------

def all_trees(symbols):
    """Every full binary tree with these labelled leaves (unordered splits)."""
    symbols = tuple(symbols)
    if len(symbols) == 1:
        yield symbols[0]
        return
    first, rest = symbols[0], symbols[1:]
    for r in range(len(rest)):
        for extra in combinations(rest, r):
            left = (first,) + extra
            right = tuple(s for s in rest if s not in extra)
            if not right:
                continue
            for lt in all_trees(left):
                for rt in all_trees(right):
                    yield (lt, rt)


def census(w):
    """Enumerate all trees (n <= 8); summarise the Huffman-optimal class."""
    w = _check_weights(w)
    n = len(w)
    if n > 8:
        raise ValueError("census enumerates all labelled trees; n <= 8")
    rows = []
    for t in all_trees(range(n)):
        el, eq, lengths, _ = expected(t, w)
        rows.append((el, eq, tuple(sorted(lengths.values()))))
    min_el = min(r[0] for r in rows)
    optimal = [r for r in rows if r[0] == min_el]
    best_by_dist = {}
    count_by_dist = Counter()
    for _, eq, dist in optimal:
        count_by_dist[dist] += 1
        if dist not in best_by_dist or eq < best_by_dist[dist]:
            best_by_dist[dist] = eq
    # Pareto frontier over (E[l], E[q]) for the trade-off table.
    best_q_at_el = {}
    for el, eq, _ in rows:
        if el not in best_q_at_el or eq < best_q_at_el[el]:
            best_q_at_el[el] = eq
    frontier = []
    best_q_so_far = None
    for el in sorted(best_q_at_el):
        eq = best_q_at_el[el]
        if best_q_so_far is None or eq < best_q_so_far:
            frontier.append((el, eq))
            best_q_so_far = eq
    return {
        "trees": len(rows),
        "min_el": min_el,
        "best_eq": min(r[1] for r in optimal),
        "worst_eq_optimal": max(r[1] for r in optimal),
        "optimal_trees": len(optimal),
        "distributions": count_by_dist,
        "best_eq_by_distribution": best_by_dist,
        "pareto": frontier,
    }


def oracle_dp(w, objective="length-first"):
    """Exact optimum by DP over subsets.

    ``length-first`` minimises (E[l], E[q]) lexicographically (the paper's
    problem); ``query-first`` minimises (E[q], E[l]) (how much length must
    be sacrificed to minimise query length outright).

    DP state is (subset, depth): inside a subtree, either it is uniform
    (only possible when |subset| is a power of two, and then every query
    length equals the subtree root depth unless an ancestor is uniform
    too, which the parent accounts for), or the two children are solved
    independently.  Lexicographic separability makes this exact.
    """
    w = _check_weights(w)
    n = len(w)
    if n > 14:
        raise ValueError("subset DP is exponential; n <= 14")
    subset_weight = [Fraction(0)] * (1 << n)
    for s in range(1, 1 << n):
        lsb = s & -s
        subset_weight[s] = subset_weight[s ^ lsb] + w[lsb.bit_length() - 1]

    def key(cost_l, cost_q):
        return (cost_l, cost_q) if objective == "length-first" else (cost_q, cost_l)

    @lru_cache(maxsize=None)
    def dp(s, d):
        if s & (s - 1) == 0:
            i = s.bit_length() - 1
            return (w[i] * d, w[i] * d, i)
        best = None
        k = bin(s).count("1")
        if k & (k - 1) == 0:
            h = k.bit_length() - 1
            symbols = [i for i in range(n) if s >> i & 1]

            def build(ss):
                if len(ss) == 1:
                    return ss[0]
                m = len(ss) // 2
                return (build(ss[:m]), build(ss[m:]))

            best = ((d + h) * subset_weight[s], d * subset_weight[s], build(symbols))
        low = s & -s
        sub = (s - 1) & s
        while sub:
            if sub & low and sub != s:
                a = dp(sub, d + 1)
                b = dp(s ^ sub, d + 1)
                cand = (a[0] + b[0], a[1] + b[1], (a[2], b[2]))
                if best is None or key(cand[0], cand[1]) < key(best[0], best[1]):
                    best = cand
            sub = (sub - 1) & s
        return best

    cost_l, cost_q, tree = dp((1 << n) - 1, 0)
    total = sum(w)
    return cost_l / total, cost_q / total, tree


# --------------------------------------------------------------------------
# Huffman variants and rearrangements
# --------------------------------------------------------------------------

def huffman_tree(w, tie="creation"):
    """Huffman tree; ``tie`` chooses among equal-weight merges.

    creation / revcreation: order nodes were created (the paper's baseline
    is creation order); minheight / maxheight: secondary key on subtree
    height, favouring balanced / comb-shaped optimal trees.
    """
    w = _check_weights(w)
    heap = []
    for i in range(len(w)):
        if tie == "creation":
            k = i
        elif tie == "revcreation":
            k = -i
        elif tie in ("minheight", "maxheight"):
            k = 0
        else:
            raise ValueError(f"unknown tie rule {tie!r}")
        heapq.heappush(heap, (w[i], k, i, i, 0))
    seq = len(w)
    while len(heap) > 1:
        w1, _, _, t1, h1 = heapq.heappop(heap)
        w2, _, _, t2, h2 = heapq.heappop(heap)
        height = max(h1, h2) + 1
        if tie == "creation":
            k = seq
        elif tie == "revcreation":
            k = -seq
        elif tie == "minheight":
            k = height
        else:
            k = -height
        heapq.heappush(heap, (w1 + w2, k, seq, (t1, t2), height))
        seq += 1
    return heap[0][3]


def huffman_random(w, rng):
    """Huffman tree with uniformly random tie-breaking at every merge."""
    w = _check_weights(w)
    heap = [(w[i], rng.random(), i, i) for i in range(len(w))]
    heapq.heapify(heap)
    seq = len(w)
    while len(heap) > 1:
        w1, _, _, t1 = heapq.heappop(heap)
        w2, _, _, t2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, rng.random(), seq, (t1, t2)))
        seq += 1
    return heap[0][3]


def _canonical_codes(items):
    """items: list of (payload, depth). Return [(payload, depth, code)]."""
    order = sorted(range(len(items)), key=lambda i: (items[i][1], i))
    out = [None] * len(items)
    code = 0
    prev = 0
    for i in order:
        depth = items[i][1]
        code <<= depth - prev
        out[i] = (items[i][0], depth, code)
        code += 1
        prev = depth
    return out


def _build_from_codes(items):
    """items: [(subtree, depth, code)] with Kraft sum 1 -> one tree."""
    if len(items) == 1:
        return items[0][0]

    def build(group, d):
        if len(group) == 1 and group[0][1] == d:
            return group[0][0]
        left = [x for x in group if (x[2] >> (x[1] - d - 1)) & 1 == 0]
        right = [x for x in group if (x[2] >> (x[1] - d - 1)) & 1 == 1]
        if not left or not right:
            raise ValueError("depths do not form a complete prefix code")
        return (build(left, d + 1), build(right, d + 1))

    return build(items, 0)


def canonical_tree(lengths):
    """Canonical code tree for a per-symbol length assignment."""
    items = _canonical_codes([(s, lengths[s]) for s in sorted(lengths)])
    return _build_from_codes(items)


def cluster_tree(lengths, w):
    """Bottom-up pairing heuristic for a fixed length assignment.

    Pair nodes level by level, preferring to pair uniform subtrees of the
    same leaf length (heaviest first) so uniform blocks grow.  This is
    the obvious greedy; the benchmarks show it is *not* optimal, unlike
    ``block_tree``.
    """
    w = _check_weights(w)
    max_l = max(lengths.values())
    pool = [(s, lengths[s], w[s]) for s in lengths if lengths[s] == max_l]
    for d in range(max_l - 1, -1, -1):
        pool.sort(key=lambda node: (0, node[1], -node[2]) if node[1] is not None
                  else (1, 0, -node[2]))
        if len(pool) % 2:
            raise ValueError("lengths do not form a complete prefix code")
        parents = []
        for i in range(0, len(pool), 2):
            a, b = pool[i], pool[i + 1]
            uniform = a[1] if a[1] is not None and a[1] == b[1] else None
            parents.append(((a[0], b[0]), uniform, a[2] + b[2]))
        pool = parents + [(s, lengths[s], w[s]) for s in lengths if lengths[s] == d]
    if len(pool) != 1:
        raise ValueError("lengths do not form a complete prefix code")
    return pool[0][0]


def rearrange_equal_length(t, w):
    """Within each length class, give smaller query lengths to heavier symbols."""
    w = _check_weights(w)
    lengths = leaf_depths(t)
    queries = query_lengths(t)
    by_length = defaultdict(list)
    for s in lengths:
        by_length[lengths[s]].append(s)
    mapping = {}
    for symbols in by_length.values():
        positions = sorted(symbols, key=lambda s: (queries[s], s))
        ranked = sorted(symbols, key=lambda s: (-w[s], s))
        mapping.update(zip(positions, ranked))

    def relabel(node):
        if isinstance(node, int):
            return mapping[node]
        return (relabel(node[0]), relabel(node[1]))

    return relabel(t)


def local_search(t, w, max_iter=30):
    """Hill-climb E[q] by swapping subtrees at equal depth.

    Such swaps preserve every leaf depth, hence E[l] and the length
    distribution; only the grouping (and therefore query lengths) moves.
    """
    w = _check_weights(w)
    current_q = expected(t, w)[1]
    for _ in range(max_iter):
        by_depth = defaultdict(list)

        def collect(node, d, path):
            by_depth[d].append((path, node))
            if not isinstance(node, int):
                collect(node[0], d + 1, path + (0,))
                collect(node[1], d + 1, path + (1,))

        collect(t, 0, ())

        def replace(node, path, new):
            if not path:
                return new
            if path[0] == 0:
                return (replace(node[0], path[1:], new), node[1])
            return (node[0], replace(node[1], path[1:], new))

        best = (current_q, t)
        for items in by_depth.values():
            for (p1, s1), (p2, s2) in combinations(items, 2):
                if s1 == s2:
                    continue
                cand = replace(replace(t, p1, s2), p2, s1)
                q = expected(cand, w)[1]
                if q < best[0]:
                    best = (q, cand)
        if best[0] < current_q:
            current_q, t = best
        else:
            break
    return t, current_q


# --------------------------------------------------------------------------
# Fixed length distribution: lower bound and exact construction
# --------------------------------------------------------------------------

def _binary_blocks(count):
    """Block sizes in the binary decomposition of count, descending."""
    sizes = []
    size = 1
    while size <= count:
        size *= 2
    size //= 2
    remaining = count
    while remaining:
        if remaining >= size:
            sizes.append(size)
            remaining -= size
        size //= 2
    return sizes


def _assign_lengths(w, distribution):
    """Heaviest symbols get the shortest lengths of the distribution."""
    if len(distribution) != len(w):
        raise ValueError("distribution must have one length per symbol")
    if kraft_sum(distribution) != 1:
        raise ValueError("distribution must satisfy Kraft equality")
    ranked = sorted(range(len(w)), key=lambda s: (-w[s], s))
    return dict(zip(ranked, sorted(distribution)))


def lower_bound_fixed(w, distribution):
    """Lower bound on E[q] for a prescribed optimal length distribution.

    A leaf of length l with query length q sits in a uniform block of
    2**(l-q) leaves of length l.  For c_l leaves of length l the block
    sizes form a partition of c_l into powers of two, so the binary
    decomposition (largest blocks first) minimises the multiset of query
    lengths, and pairing the heaviest leaves with the smallest query
    lengths minimises the weighted sum.  ``block_tree`` attains it.
    """
    w = _check_weights(w)
    assign = _assign_lengths(w, distribution)
    by_length = defaultdict(list)
    for s, l in assign.items():
        by_length[l].append(w[s])
    total_q = Fraction(0)
    for l, weights in by_length.items():
        weights.sort(reverse=True)
        queries = []
        for size in _binary_blocks(len(weights)):
            queries += [l - (size.bit_length() - 1)] * size
        queries.sort()
        total_q += sum(wi * q for wi, q in zip(weights, queries))
    return total_q / sum(w)


def block_tree(w, distribution):
    """Tree attaining ``lower_bound_fixed`` for the given distribution.

    Each uniform block of size 2**(l-q) becomes a complete subtree rooted
    at depth q.  The blocks' Kraft sum is sum_l c_l 2**-l = 1, so the
    block roots themselves form a complete prefix code: place them
    canonically, then expand.  Expected length is preserved because the
    length multiset is exactly the prescribed distribution and symbols
    are assigned heaviest-to-shortest.
    """
    w = _check_weights(w)
    assign = _assign_lengths(w, distribution)
    by_length = defaultdict(list)
    for s, l in assign.items():
        by_length[l].append(s)
    blocks = []  # (root depth q, leaf length l, symbols)
    for l, symbols in by_length.items():
        symbols.sort(key=lambda s: (-w[s], s))
        i = 0
        for size in _binary_blocks(len(symbols)):
            q = l - (size.bit_length() - 1)
            blocks.append((q, l, symbols[i:i + size]))
            i += size

    def expand(symbols):
        if len(symbols) == 1:
            return symbols[0]
        m = len(symbols) // 2
        return (expand(symbols[:m]), expand(symbols[m:]))

    blocks.sort(key=lambda b: (b[0], b[1]))
    items = _canonical_codes([(expand(symbols), q) for q, _, symbols in blocks])
    return _build_from_codes(items)


def fixed_distribution_exact(w, distribution):
    """Exact min E[q] over trees with this distribution (enumeration, n<=8).

    Only trees whose expected length equals the assignment optimum for the
    distribution count, matching the prescribed-optimal-distribution
    setting.
    """
    w = _check_weights(w)
    if len(w) > 8:
        raise ValueError("enumeration; n <= 8")
    assign = _assign_lengths(w, distribution)
    target_el = sum(w[s] * assign[s] for s in assign) / sum(w)
    best = None
    for t in all_trees(range(len(w))):
        if length_distribution(t) != tuple(sorted(distribution)):
            continue
        el, eq, _, _ = expected(t, w)
        if el == target_el and (best is None or eq < best):
            best = eq
    return best


# --------------------------------------------------------------------------
# Distribution selection heuristic
# --------------------------------------------------------------------------

def heuristic(w, restarts=40, seed=0):
    """Search optimal length distributions via Huffman tie-breaking.

    Every candidate distribution is solved exactly by ``block_tree``, so
    the only approximation is which optimal distributions get visited.
    Returns (E[l], E[q], tree, distribution, distributions_seen).
    """
    w = _check_weights(w)
    rng = random.Random(seed)
    trees = [huffman_tree(w, tie) for tie in
             ("creation", "revcreation", "minheight", "maxheight")]
    trees += [huffman_random(w, rng) for _ in range(restarts)]
    seen = set()
    best = None
    for t in trees:
        dist = length_distribution(t)
        if dist in seen:
            continue
        seen.add(dist)
        cand = block_tree(w, dist)
        el, eq, _, _ = expected(cand, w)
        if best is None or (el, eq) < (best[0], best[1]):
            best = (el, eq, cand, dist)
    return best + (len(seen),)


def balanced_lengths(n):
    """Lengths of the most balanced complete tree on n leaves, sorted."""
    if n < 2:
        raise ValueError("n >= 2")
    depth = math.ceil(math.log2(n))
    short = 2 ** depth - n
    return [depth - 1] * short + [depth] * (n - short)


def skip_costs(t, w):
    """Expected bits read to skip one codeword: full length vs query length."""
    el, eq, _, _ = expected(t, w)
    return el, eq
