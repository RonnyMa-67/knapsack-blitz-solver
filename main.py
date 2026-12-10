"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Entry for make.fun "0/1 Knapsack Blitz: Fastest Solver Wins".

Reads one batch from /input/<id>.in and writes the answers to
/output/<id>.out. Standard input is closed and standard output is not read.

Input format: first line T (number of cases); per case a line "N W",
then N lines "weight value". Output: T lines, the maximum total value
per case.

Every case meets at least one of four bounds, each with a fast exact
method; the solver picks the cheapest per case:
  (1) n * W <= 2,000,000            -> DP over capacity
  (2) n * sum(values) <= 2,000,000  -> DP over value (min weight per value)
  (3) n <= 30                       -> meet in the middle
  (4) sum(weights of usable) <= W   -> take every usable item
"""

import os
from bisect import bisect_right
from itertools import islice

CAP = 2000000


def _dp_capacity(W, items):
    """Max value with capacity W. items: list of (weight, value)."""
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[c] = max(dp[c], dp[c - w] + v) for c in w..W.
        # The two islices read the pre-item state; the assignment happens
        # only after list() has consumed them, so 0/1 semantics hold.
        # map(max, ...) / map(int.__add__, ...) keep the inner loop in C.
        dp[w:] = list(map(max, islice(dp, w, W + 1),
                          map(v.__add__, islice(dp, W + 1 - w))))
    return dp[W]


def _dp_value(W, items, total_v):
    """Min weight per achievable value; answer is the largest value whose
    min weight is at most W. items: list of (weight, value)."""
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = list(map(min, islice(dp, v, total_v + 1),
                          map(w.__add__, islice(dp, total_v + 1 - v))))
    for x in range(total_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _meet_in_the_middle(W, items):
    """Exact solver for n <= 30: split in half, enumerate subset sums."""
    h = len(items) // 2
    left = items[:h]
    right = items[h:]

    def gen(part):
        res = [(0, 0)]
        for w, v in part:
            res += [(a + w, b + v) for a, b in res]
        return res

    L = [(w, v) for w, v in gen(left) if w <= W]
    R = [(w, v) for w, v in gen(right) if w <= W]
    R.sort()
    rw = []
    rv = []
    best = -1
    for w, v in R:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in L:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def _frontier(W, items):
    """Exact fallback for inputs meeting none of the four bounds (the
    bounty guarantees this never happens on a hidden test): keep the
    Pareto-optimal (weight, value) pairs, pruned item by item."""
    pairs = [(0, 0)]
    for w, v in items:
        new = [(a + w, b + v) for a, b in pairs if a + w <= W]
        merged = sorted(pairs + new)
        pruned = []
        best_v = -1
        for a, b in merged:
            if b > best_v:
                best_v = b
                pruned.append((a, b))
        pairs = pruned
    return pairs[-1][1] if pairs else 0


def solve_one(W, items):
    """Maximum total value of a subset of items with total weight <= W."""
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    m = len(usable)
    if m == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v

    cost_cap = m * W if m * W <= CAP else None
    cost_val = m * total_v if m * total_v <= CAP else None
    if m <= 30:
        h = m // 2
        cost_mitm = (1 << h) * (h + 1) + (1 << (m - h)) * (m - h + 1)
    else:
        cost_mitm = None

    # Pick the cheapest applicable method. Ties prefer DP over capacity,
    # then DP over value, then meet in the middle. If no bound holds
    # (invalid per the bounty guarantee), fall back to the Pareto
    # frontier method, which is exact for any input.
    best_cost = None
    method = None
    for cost, name in ((cost_cap, 0), (cost_val, 1), (cost_mitm, 2)):
        if cost is not None and (best_cost is None or cost < best_cost):
            best_cost = cost
            method = name
    if method == 0:
        return _dp_capacity(W, usable)
    if method == 1:
        return _dp_value(W, usable, total_v)
    if method == 2:
        return _meet_in_the_middle(W, usable)
    return _frontier(W, usable)


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    name = names[0]
    stem = name[:-3]
    with open(os.path.join(in_dir, name), "rb") as f:
        nums = list(map(int, f.read().split()))
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = list(zip(nums[idx:idx + 2 * n:2], nums[idx + 1:idx + 2 * n:2]))
        idx += 2 * n
        out.append(str(solve_one(W, items)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
