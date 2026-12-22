import random
import unittest
from fractions import Fraction

from querylen.core import (
    all_trees,
    balanced_lengths,
    block_tree,
    canonical_tree,
    census,
    cluster_tree,
    codewords,
    entropy_bits,
    expected,
    fixed_distribution_exact,
    heuristic,
    huffman_random,
    huffman_tree,
    kraft_sum,
    leaf_depths,
    length_distribution,
    local_search,
    lower_bound_fixed,
    oracle_dp,
    query_lengths,
    rearrange_equal_length,
    uniform_height,
)


def F(xs):
    return [Fraction(x) for x in xs]


class TestDefinitions(unittest.TestCase):
    def test_uniform_tree_query_zero(self):
        t = ((0, 1), (2, 3))
        self.assertEqual(uniform_height(t), 2)
        self.assertEqual(query_lengths(t), {0: 0, 1: 0, 2: 0, 3: 0})
        el, eq, _, _ = expected(t, F([1, 2, 3, 4]))
        self.assertEqual(el, 2)
        self.assertEqual(eq, 0)

    def test_query_lengths_comb(self):
        # lengths 1,2,3,3: only the deepest pair forms a uniform block.
        t = (0, (1, (2, 3)))
        self.assertEqual(leaf_depths(t), {0: 1, 1: 2, 2: 3, 3: 3})
        self.assertEqual(query_lengths(t), {0: 1, 1: 2, 2: 2, 3: 2})

    def test_query_lengths_block(self):
        # lengths 2,2,3,3,3,3: left block uniform at depth 1 (q=1),
        # right block uniform at depth 1 as well (all leaves depth 3).
        t = ((0, 1), ((2, 3), (4, 5)))
        self.assertEqual(query_lengths(t), {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1})

    def test_codewords_prefix_free(self):
        w = F([12, 9, 8, 7, 6, 5, 4, 3])
        t = huffman_tree(w)
        codes = codewords(t)
        self.assertEqual(len(codes), 8)
        for a in codes.values():
            for b in codes.values():
                if a is not b:
                    self.assertFalse(b.startswith(a) and a != b)
        self.assertEqual(kraft_sum([len(c) for c in codes.values()]), 1)

    def test_entropy_bounds_huffman(self):
        w = F([50, 25, 12, 6, 4, 2, 1])
        el = expected(huffman_tree(w), w)[0]
        self.assertLessEqual(entropy_bits(w), float(el))
        self.assertLess(float(el), entropy_bits(w) + 1)


class TestOracles(unittest.TestCase):
    def test_tree_count(self):
        self.assertEqual(sum(1 for _ in all_trees(range(5))), 105)
        self.assertEqual(sum(1 for _ in all_trees(range(6))), 945)
        self.assertEqual(sum(1 for _ in all_trees(range(7))), 10395)

    def test_oracle_matches_census(self):
        rng = random.Random(4)
        for _ in range(12):
            n = rng.choice([5, 6, 7])
            w = F([rng.randint(1, 15) for _ in range(n)])
            el, eq, _ = oracle_dp(w)
            c = census(w)
            self.assertEqual(el, c["min_el"])
            self.assertEqual(eq, c["best_eq"])

    def test_oracle_query_first(self):
        w = F([100, 1, 1, 1, 1, 1, 1, 1])
        el, eq, _ = oracle_dp(w)
        el2, eq2, _ = oracle_dp(w, objective="query-first")
        self.assertLessEqual(eq2, eq)
        self.assertGreaterEqual(el2, el)

    def test_unique_huffman_no_freedom(self):
        # Fibonacci weights: the optimal tree is unique, so E[q] is forced.
        w = F([1, 1, 2, 3, 5, 8, 13])
        c = census(w)
        self.assertEqual(c["optimal_trees"], 1)
        self.assertEqual(c["best_eq"], c["worst_eq_optimal"])

    def test_huffman_ties_all_optimal_length(self):
        rng = random.Random(9)
        for _ in range(20):
            n = rng.choice([6, 8, 10, 16])
            w = F([rng.randint(1, 20) for _ in range(n)])
            costs = {expected(huffman_tree(w, tie), w)[0]
                     for tie in ("creation", "revcreation", "minheight", "maxheight")}
            costs.add(expected(huffman_random(w, rng), w)[0])
            self.assertEqual(len(costs), 1)


class TestFixedDistribution(unittest.TestCase):
    def test_lower_bound_tight_census(self):
        rng = random.Random(3)
        checked = 0
        for _ in range(25):
            n = rng.choice([6, 7])
            w = F([rng.randint(1, 15) for _ in range(n)])
            c = census(w)
            for dist, best_eq in c["best_eq_by_distribution"].items():
                self.assertEqual(lower_bound_fixed(w, list(dist)), best_eq)
                checked += 1
        self.assertGreater(checked, 25)

    def test_block_tree_attains_bound_and_preserves_cost(self):
        rng = random.Random(5)
        for _ in range(60):
            n = rng.choice([5, 8, 13, 32, 64])
            kind = rng.randrange(3)
            if kind == 0:
                w = F([rng.randint(1, 100) for _ in range(n)])
            elif kind == 1:
                w = F([2 ** rng.randint(0, 8) for _ in range(n)])
            else:
                w = [Fraction(10000, i + 1) for i in range(n)]
                rng.shuffle(w)
            for tie in ("creation", "minheight", "maxheight"):
                ref = huffman_tree(w, tie)
                dist = length_distribution(ref)
                bt = block_tree(w, dist)
                el, eq, lengths, _ = expected(bt, w)
                self.assertEqual(tuple(sorted(lengths.values())), dist)
                self.assertEqual(el, expected(ref, w)[0])
                self.assertEqual(eq, lower_bound_fixed(w, list(dist)))

    def test_fixed_distribution_exact_matches_bound(self):
        w = F([4, 4, 4, 1, 2, 2, 1])
        for dist in ([2, 2, 2, 4, 4, 4, 4], [2, 2, 3, 3, 3, 4, 4]):
            self.assertEqual(fixed_distribution_exact(w, dist),
                             lower_bound_fixed(w, dist))

    def test_block_tree_uniform_distribution(self):
        w = F([3, 1, 4, 1, 5, 9, 2, 6])
        bt = block_tree(w, [3] * 8)
        self.assertEqual(expected(bt, w)[1], 0)

    def test_distribution_selection_can_matter(self):
        # Creation-order Huffman picks lengths [2,2,3,3,3,4,4]; the
        # distribution [2,2,2,4,4,4,4] is also Huffman-optimal and its
        # block optimum has strictly smaller E[q].
        w = F([4, 4, 4, 1, 2, 2, 1])
        creation_dist = length_distribution(huffman_tree(w, "creation"))
        el_oracle, eq_oracle, _ = oracle_dp(w)
        self.assertGreater(lower_bound_fixed(w, list(creation_dist)), eq_oracle)
        self.assertEqual(lower_bound_fixed(w, [2, 2, 2, 4, 4, 4, 4]), eq_oracle)


class TestHeuristic(unittest.TestCase):
    def test_heuristic_matches_oracle_random(self):
        rng = random.Random(7)
        for trial in range(20):
            n = rng.choice([8, 9, 10])
            w = F([rng.randint(1, 20) for _ in range(n)])
            el, eq, _ = oracle_dp(w)
            hel, heq, _, _, _ = heuristic(w, restarts=40, seed=trial)
            self.assertEqual(hel, el)
            self.assertEqual(heq, eq)

    def test_heuristic_never_worse_than_creation(self):
        rng = random.Random(11)
        for trial in range(20):
            n = rng.choice([16, 32, 64])
            w = F([rng.randint(1, 100) for _ in range(n)])
            creation = expected(huffman_tree(w, "creation"), w)
            hel, heq, _, _, _ = heuristic(w, restarts=20, seed=trial)
            self.assertEqual(hel, creation[0])
            self.assertLessEqual(heq, creation[1])

    def test_canonical_and_cluster_preserve_lengths(self):
        w = F([12, 9, 8, 7, 6, 5, 4, 3])
        lengths = leaf_depths(huffman_tree(w))
        for t in (canonical_tree(lengths), cluster_tree(lengths, w)):
            self.assertEqual(leaf_depths(t), lengths)

    def test_rearrange_and_local_search_do_not_hurt(self):
        rng = random.Random(2)
        for _ in range(10):
            w = F([rng.randint(1, 30) for _ in range(9)])
            t = huffman_tree(w)
            el0, eq0, _, _ = expected(t, w)
            t2 = rearrange_equal_length(t, w)
            self.assertEqual(expected(t2, w)[0], el0)
            self.assertLessEqual(expected(t2, w)[1], eq0)
            t3, q3 = local_search(t2, w)
            self.assertEqual(expected(t3, w)[0], el0)
            self.assertLessEqual(q3, expected(t2, w)[1])

    def test_balanced_lengths_kraft(self):
        for n in range(2, 40):
            lengths = balanced_lengths(n)
            self.assertEqual(len(lengths), n)
            self.assertEqual(kraft_sum(lengths), 1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            huffman_tree(F([1]))
        with self.assertRaises(ValueError):
            block_tree(F([1, 1, 1]), [1, 2, 3])  # Kraft sum != 1
        with self.assertRaises(ValueError):
            census(F([1] * 9))


if __name__ == "__main__":
    unittest.main()
