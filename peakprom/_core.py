"""The replacement for SciPy's `_peak_prominences(x, peaks, wlen)` and the search structure behind it.

SciPy's loop, for every peak p with value v = x[p] and the window [lo, hi] (the whole signal, or
[max(p - wlen // 2, 0), min(p + wlen // 2, n - 1)] when wlen >= 2):
  left:  walks i = p, p - 1, ... while i >= lo and x[i] <= v; keeps the running minimum, moving the base only on a
         strict `<`; so the left base is the index of the minimum of the walked range nearest to p, and the walk
         stops at the first sample, going left, for which `x[i] <= v` is false (a higher sample or a NaN);
  right: the same to the right; prominence = v - max(left minimum, right minimum).
Here the same three numbers are found with two binary trees over x (a maximum tree in which a NaN wins, and a
minimum tree in which a NaN is ignored):
  1. the stop: the nearest index left of p whose sample fails `<= v` (a NaN fails too), found by climbing the
     maximum tree from p and descending into the first node that holds such a sample;
  2. the nodes passed on the way hold exactly the walked samples; their minima are compared with a strict `<` in
     the order the loop would meet them, so the node kept holds the minimum nearest to p;
  3. the base: the nearest leaf to p in that node with x[i] <= that minimum.
Each is O(log n) per peak, done for all peaks at once with numpy. A window (wlen) that ends a walk early is handled
by a range minimum over [lo, p] and a search for the nearest leaf with that value.

Route (detect and fall back): a peak goes to SciPy's own loop when its walk is provably short on both sides AND its
prominence is provably not 0 (so SciPy's loop cannot warn); every other peak goes to the trees. Calls whose
arguments are not exactly what SciPy's wrappers pass (see `_bind`) go to SciPy's own function as they are.
"""
import warnings

import numpy as np
from scipy.signal import _peak_finding_utils as _utils

ORIGINAL = _utils._peak_prominences
PeakPropertyWarning = _utils.PeakPropertyWarning

# A walk that cannot go further than 2 * BLOCK samples on either side is left to SciPy's loop.
BLOCK = 512
# The other peaks whose prominence cannot be 0 also go to SciPy's loop when, together, their walks cannot pass more
# than LOOP_BUDGET samples (each walk at most the signal or the window, on both sides).
LOOP_BUDGET = 1 << 20
# The rest go to the dense route (a peaks x samples table) when it has at most DENSE_CELLS cells, else to the trees.
DENSE_CELLS = 1 << 18
WARNING_MESSAGE = "some peaks have a prominence of 0"

# How often each route was taken (plain counters, not made thread-safe):
#   calls              calls of the replacement
#   calls_scipy_only   calls answered by SciPy's loop alone (incl. calls passed through because of their arguments)
#   calls_passed       calls whose arguments were not the plain kind, passed to SciPy's function as they were
#   calls_dense        calls in which some peaks went to the dense route
#   calls_trees        calls in which some peaks went to the trees
#   peaks_scipy, peaks_dense, peaks_trees     peaks answered by each route
STATS = {"calls": 0, "calls_scipy_only": 0, "calls_passed": 0, "calls_dense": 0, "calls_trees": 0,
         "peaks_scipy": 0, "peaks_dense": 0, "peaks_trees": 0}

_INTP_CHAR = np.dtype(np.intp).char
_NAMES = ("x", "peaks", "wlen")


def reset_stats():
    for key in STATS:
        STATS[key] = 0


def _bind(args, kwargs):
    """(x, peaks, wlen as int) if the call is exactly the kind SciPy's wrappers make, else None.

    x: an ndarray (not a subclass), native float64, 1-D, C-contiguous; peaks: the same with SciPy's intp; wlen: a
    Python int or numpy signed integer that fits in intp. Anything else (lists, other buffers, other dtypes,
    floats or bools for wlen, missing or extra arguments) is passed to SciPy's own function, which accepts or
    rejects it as it always does.
    """
    if len(args) > 3:
        return None
    vals = list(args)
    for name in _NAMES[len(args):]:
        if name not in kwargs:
            return None
        vals.append(kwargs[name])
    if len(kwargs) != 3 - len(args) or any(k not in _NAMES[len(args):] for k in kwargs):
        return None
    x, peaks, wlen = vals
    for a, char in ((x, "d"), (peaks, _INTP_CHAR)):
        if type(a) is not np.ndarray or a.ndim != 1 or not a.flags.c_contiguous:
            return None
        if a.dtype.char != char or not a.dtype.isnative or a.dtype.fields is not None:
            return None
    if not (type(wlen) is int or isinstance(wlen, np.signedinteger)):
        return None
    w = int(wlen)
    if not -(1 << 63) <= w < (1 << 63) or np.dtype(np.intp).itemsize != 8:
        return None
    return x, peaks, w


def _peak_prominences(*args, **kwargs):
    """Drop-in for scipy.signal._peak_finding_utils._peak_prominences(x, peaks, wlen): the same arrays, the same
    ValueError for an invalid peak, the same PeakPropertyWarning (pointing at the same caller line)."""
    STATS["calls"] += 1
    bound = _bind(args, kwargs)
    if bound is None:
        STATS["calls_passed"] += 1
        STATS["calls_scipy_only"] += 1
        return ORIGINAL(*args, **kwargs)
    prom, left, right, zero = compute(*bound)
    if zero:
        # SciPy's loop warns with stacklevel=2 from compiled code (no frame of its own): the line that called the
        # function that called it. This function is one frame more, hence 3.
        warnings.warn(WARNING_MESSAGE, PeakPropertyWarning, stacklevel=3)
    return prom, left, right


def compute(x, peaks, wlen, route=None):
    """(prominences, left_bases, right_bases, any prominence == 0) for plain arguments (see _bind).

    route None: the automatic split; "trees": every peak by the trees; "scipy": every peak by SciPy's loop (its
    warning is then SciPy's own). Raises SciPy's ValueError for the first invalid peak in array order.
    numpy's floating-point error handling is switched off inside (SciPy's loop never warns or raises for inf - inf
    and the like, whatever np.seterr says).
    """
    with np.errstate(all="ignore"):
        return _compute(x, peaks, wlen, route)


def _compute(x, peaks, wlen, route):
    n = x.shape[0]
    k = peaks.shape[0]
    if k == 0 or route == "scipy":
        STATS["calls_scipy_only"] += 1
        STATS["peaks_scipy"] += k
        res = ORIGINAL(x, peaks, wlen)
        return res[0], res[1], res[2], False
    bad = (peaks < 0) | (peaks > n - 1)
    if bad.any():
        raise ValueError("peak {} is not a valid index for `x`".format(int(peaks[np.argmax(bad)])))
    p = peaks.astype(np.int64, copy=False)
    v = x[p]
    half = wlen // 2 if wlen >= 2 else None
    if route in ("trees", "dense"):
        to_scipy = np.zeros(k, bool)
    else:
        to_scipy, long_ones = _nonzero_and_short(x, p, v, half)
        if long_ones.any():
            span = n if half is None else min(n, 2 * half + 1)
            if int(np.count_nonzero(long_ones)) * 2 * span <= LOOP_BUDGET:
                to_scipy |= long_ones
    if to_scipy.all():
        STATS["calls_scipy_only"] += 1
        STATS["peaks_scipy"] += k
        res = ORIGINAL(x, peaks, wlen)            # cannot warn: every prominence is > 0 (see _nonzero_and_short)
        return res[0], res[1], res[2], False
    mine = ~to_scipy
    pm = p[mine]
    m = pm.shape[0]
    if route == "dense" or (route is None and m * n <= DENSE_CELLS):
        STATS["calls_dense"] += 1
        STATS["peaks_dense"] += m
        if half is None:
            lo, hi = 0, n - 1
        else:
            lo = np.maximum(pm - half, 0)
            hi = np.minimum(pm + half, n - 1)
        tp, tl, tr = _dense(x, pm, v[mine], lo, hi)
    else:
        STATS["calls_trees"] += 1
        STATS["peaks_trees"] += m
        if half is None:
            lo = hi = None
        else:
            lo = np.maximum(pm - half, 0)
            hi = np.minimum(pm + half, n - 1)
        tp, tl, tr = _by_trees(x, pm, v[mine], lo, hi)
    zero = bool(np.any(tp == 0))
    if tp.shape[0] == k:
        return tp, tl, tr, zero
    prom = np.empty(k, np.float64)
    left = np.empty(k, np.intp)
    right = np.empty(k, np.intp)
    prom[mine] = tp
    left[mine] = tl
    right[mine] = tr
    sp, sl, sr = ORIGINAL(x, peaks[to_scipy], wlen)
    STATS["peaks_scipy"] += sp.shape[0]
    prom[to_scipy] = sp
    left[to_scipy] = sl
    right[to_scipy] = sr
    return prom, left, right, zero


def _nonzero_and_short(x, p, v, half):
    """(peaks SciPy's loop can do cheaply and without a warning, peaks without a warning whose walks may be long).

    Nonzero: both neighbours inside the signal and v - x[p - 1] > 0 and v - x[p + 1] > 0 (the loop's own
    subtraction; NaN fails). The left minimum is <= x[p - 1], so v - max(left min, right min) >= those > 0, as
    floating-point subtraction is monotone. Short: on each side the window or the signal ends within 2 * BLOCK
    samples, or the neighbouring block of BLOCK samples holds a sample that fails `<= v` (block maximum, NaN
    wins), so the walk stops inside it.
    """
    n = x.shape[0]
    if p.min() > 0 and p.max() < n - 1:
        d = x[p - 1]
        np.subtract(v, d, out=d)
        ok = d > 0
        d = x[p + 1]
        np.subtract(v, d, out=d)
        ok &= d > 0
    else:
        ok = (p > 0) & (p < n - 1)
        pm = np.where(ok, p - 1, p)
        pp = np.where(ok, p + 1, p)
        ok &= (v - x[pm]) > 0
        ok &= (v - x[pp]) > 0
    if n <= 2 * BLOCK + 1 or (half is not None and half <= 2 * BLOCK) or not ok.any():
        return ok, np.zeros(p.shape[0], bool)
    # block maxima with a NaN before the first and after the last block: `NaN <= v` is false, i.e. "near"
    block_max = np.empty((n + BLOCK - 1) // BLOCK + 2)
    block_max[0] = block_max[-1] = np.nan
    np.maximum.reduceat(x, np.arange(0, n, BLOCK), out=block_max[1:-1])
    b = p // BLOCK                                 # block b is block_max[b + 1]
    short = ~(block_max[b] <= v)                   # (a window here is wider than 2 * BLOCK on each side)
    short |= p <= 2 * BLOCK
    near = ~(block_max[b + 2] <= v)
    near |= (n - 1 - p) <= 2 * BLOCK
    short &= near
    return ok & short, ok & ~short


def _dense(x, p, v, lo, hi):
    """SciPy's walk written as a table of m peaks x n samples (for small m * n): the same stop, minimum and base.

    stop: the nearest index on each side, inside the window, whose sample fails `<= v`; the walked range lies
    between the stops; the base is the index of its minimum nearest to p (ties by value, so -0.0 == 0.0); a NaN
    peak walks nowhere (its range is p alone, base p).
    """
    n = x.shape[0]
    idx = np.arange(n)
    pc = p[:, None]
    fails = ~(x[None, :] <= v[:, None])
    nan_peak = np.isnan(v)
    # left: the last failing index before p, at least lo - 1
    m = fails & (idx < pc)
    stop = np.where(m.any(1), n - 1 - np.argmax(m[:, ::-1], 1), -1)
    stop = np.maximum(stop, lo - 1)
    inside = (idx > stop[:, None]) & (idx <= pc)
    vals = np.where(inside, x[None, :], np.inf)
    low = vals.min(1)
    m = inside & (x[None, :] <= low[:, None])
    left = np.where(nan_peak, p, n - 1 - np.argmax(m[:, ::-1], 1))
    # right: the first failing index after p, at most hi + 1
    m = fails & (idx > pc)
    stop = np.where(m.any(1), np.argmax(m, 1), n)
    stop = np.minimum(stop, hi + 1)
    inside = (idx < stop[:, None]) & (idx >= pc)
    vals = np.where(inside, x[None, :], np.inf)
    low = vals.min(1)
    m = inside & (x[None, :] <= low[:, None])
    right = np.where(nan_peak, p, np.argmax(m, 1))
    prom = v - np.maximum(x[left], x[right])
    return prom, left.astype(np.intp), right.astype(np.intp)


# ----------------------------------------------------------------------------------------------------------------
# The trees: 1-based heap layout, leaves at size .. size + n - 1, size a power of two >= 2.

def _tree(leaves, size, pad, op):
    t = np.empty(2 * size, np.float64)
    n = leaves.shape[0]
    t[size:size + n] = leaves
    t[size + n:] = pad
    h = size
    while h > 1:
        op(t[h:2 * h:2], t[h + 1:2 * h:2], out=t[h // 2:h])
        h //= 2
    t[0] = pad
    return t


def _stops(t, th):
    return ~(t <= th)          # a higher sample or a NaN (np.maximum lets a NaN win, so a node with one fails too)


def _at_most(t, th):
    return t <= th


def _rightmost(t, size, r, th, pred):
    """For each query: the largest i <= r[j] whose leaf satisfies pred(leaf, th[j]); -1 if none (r[j] may be -1)."""
    out = np.full(r.shape[0], -1, np.int64)
    idx = np.flatnonzero(r >= 0)
    node = r[idx] + size
    thr = th[idx]
    hit_idx, hit_node, hit_thr = [], [], []
    while idx.size:
        q = node + 1                              # climb while a right child: same right end, larger block
        node = q // (q & -q) - 1
        node[node == 0] = 1
        hit = pred(t[node], thr)
        if hit.any():
            hit_idx.append(idx[hit])
            hit_node.append(node[hit])
            hit_thr.append(thr[hit])
            miss = ~hit
            idx, node, thr = idx[miss], node[miss], thr[miss]
        more = (node & (node - 1)) != 0           # a power of two starts at 0: nothing further left
        idx, node, thr = idx[more], node[more] - 1, thr[more]
    if hit_idx:
        idx = np.concatenate(hit_idx)
        node = np.concatenate(hit_node)
        thr = np.concatenate(hit_thr)
        out[idx] = _descend(t, size, node, thr, pred, right_first=True)
    return out


def _leftmost(t, size, l, th, pred, none):
    """For each query: the smallest i >= l[j] (i < size) whose leaf satisfies pred(leaf, th[j]); `none` if none."""
    out = np.full(l.shape[0], none, np.int64)
    idx = np.flatnonzero(l < size)
    node = l[idx] + size
    thr = th[idx]
    hit_idx, hit_node, hit_thr = [], [], []
    while idx.size:
        node = node // (node & -node)             # climb while a left child: same left end, larger block
        hit = pred(t[node], thr)
        if hit.any():
            hit_idx.append(idx[hit])
            hit_node.append(node[hit])
            hit_thr.append(thr[hit])
            miss = ~hit
            idx, node, thr = idx[miss], node[miss], thr[miss]
        more = ((node + 1) & node) != 0           # all ones: the last node of its level, nothing further right
        idx, node, thr = idx[more], node[more] + 1, thr[more]
    if hit_idx:
        idx = np.concatenate(hit_idx)
        node = np.concatenate(hit_node)
        thr = np.concatenate(hit_thr)
        out[idx] = _descend(t, size, node, thr, pred, right_first=False)
    return out


def _descend(t, size, node, thr, pred, right_first):
    node = node.copy()
    while True:
        inner = np.flatnonzero(node < size)
        if not inner.size:
            return node - size
        c = 2 * node[inner]
        if right_first:
            node[inner] = np.where(pred(t[c + 1], thr[inner]), c + 1, c)
        else:
            node[inner] = np.where(pred(t[c], thr[inner]), c, c + 1)


def _range_min(t, size, a, b):
    """Minimum of the leaves a[j] .. b[j] (inclusive, a <= b) of a minimum tree."""
    lo = a + size
    hi = b + size + 1
    res = np.full(a.shape[0], np.inf)
    while True:
        act = lo < hi
        if not act.any():
            return res
        o = act & ((lo & 1) == 1)
        res[o] = np.minimum(res[o], t[lo[o]])
        lo[o] += 1
        o = act & ((hi & 1) == 1)
        hi[o] -= 1
        res[o] = np.minimum(res[o], t[hi[o]])
        lo >>= 1
        hi >>= 1


def _by_trees(x, p, v, lo, hi):
    n = x.shape[0]
    size = 2
    while size < n:
        size *= 2
    tmax = _tree(x, size, -np.inf, np.maximum)
    # np.fmin ignores a NaN unless both are NaN: a node is NaN only if all its samples are, and no walked range
    # (which never holds a NaN) can contain such a node; the NaN leaves themselves fail every `<=` and `<`.
    tmin = _tree(x, size, np.inf, np.fmin)
    # left side: walked range [max(stop + 1, lo), p]
    stop, left = _walk(tmax, tmin, size, p, v, to_left=True)
    if lo is not None:
        cut = np.flatnonzero(stop + 1 < lo)      # the window ends the walk: minimum and base over [lo, p] instead
        if cut.size:
            m = _range_min(tmin, size, lo[cut], p[cut])
            left[cut] = _rightmost(tmin, size, p[cut], m, _at_most)
    # right side: walked range [p, min(stop - 1, hi)] (leaves past n - 1 are +inf in tmin: never a minimum)
    stop, right = _walk(tmax, tmin, size, p, v, to_left=False)
    if hi is not None:
        cut = np.flatnonzero(stop - 1 > hi)
        if cut.size:
            m = _range_min(tmin, size, p[cut], hi[cut])
            right[cut] = _leftmost(tmin, size, p[cut], m, _at_most, size)
    prom = v - np.maximum(x[left], x[right])
    return prom, left.astype(np.intp), right.astype(np.intp)


def _walk(tmax, tmin, size, p, v, to_left):
    """One side of SciPy's walk for every peak, without the window: (stop, base).

    stop: the nearest index beyond p on that side whose sample fails `<= v` (-1 or `size` if none). The search
    passes, nearest first, nodes of the maximum tree that hold no such sample; together they are exactly the
    samples between p and stop. Their minima (from the minimum tree) are compared with a strict `<`, starting from
    x[p], as SciPy's loop compares samples, so the node kept holds the minimum nearest to p; the base is the
    nearest leaf to p inside it with a value <= that minimum.
    """
    k = p.shape[0]
    best_val = v.copy()
    best_node = p + size
    if to_left:
        stop = np.full(k, -1, np.int64)
        idx = np.flatnonzero(p >= 1)
        node = p[idx] - 1 + size
    else:
        stop = np.full(k, size, np.int64)
        idx = np.flatnonzero(p + 1 < size)
        node = p[idx] + 1 + size
    thr = v[idx]
    hit_idx, hit_node = [], []

    def keep(i, nd):
        mv = tmin[nd]
        better = mv < best_val[i]
        best_val[i[better]] = mv[better]
        best_node[i[better]] = nd[better]

    while idx.size:
        if to_left:
            q = node + 1                          # climb while a right child: same right end, larger node
            node = q // (q & -q) - 1
            node[node == 0] = 1
        else:
            node = node // (node & -node)         # climb while a left child: same left end, larger node
        hit = _stops(tmax[node], thr)
        if hit.any():
            hit_idx.append(idx[hit])
            hit_node.append(node[hit])
            miss = ~hit
            idx, node, thr = idx[miss], node[miss], thr[miss]
        keep(idx, node)
        if to_left:
            more = (node & (node - 1)) != 0       # a power of two starts at 0: nothing further left
            idx, node, thr = idx[more], node[more] - 1, thr[more]
        else:
            more = ((node + 1) & node) != 0       # all ones: the last node of its level
            idx, node, thr = idx[more], node[more] + 1, thr[more]
    if hit_idx:
        idx = np.concatenate(hit_idx)
        node = np.concatenate(hit_node)
        while True:
            inner = np.flatnonzero(node < size)
            if not inner.size:
                break
            i = idx[inner]
            near = 2 * node[inner] + (1 if to_left else 0)    # the child nearer to p
            far = near - 1 if to_left else near + 1
            s = _stops(tmax[near], v[i])
            keep(i[~s], near[~s])                 # the nearer child holds no stop: all of it is walked
            node[inner] = np.where(s, near, far)
        stop[idx] = node - size
    node = best_node
    while True:
        inner = np.flatnonzero(node < size)
        if not inner.size:
            return stop, node - size
        near = 2 * node[inner] + (1 if to_left else 0)
        far = near - 1 if to_left else near + 1
        node[inner] = np.where(tmin[near] <= best_val[inner], near, far)
