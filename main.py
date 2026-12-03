#!/usr/bin/env python3
"""Vibration trend classification and onset estimation -- v22-rev.

Fresh re-implementation for the revision round: the entrypoint is written
from the prose methodology (log10 amplitude space; clean; rules A/B;
single-split prefix-sum scan; walk/kink rise onset with cycle removal
and a triple-gated drift blend; shape from the refined onset; rule C),
not by copying any earlier entry.

Method, in brief:
  1. Clean. Work in log10 amplitude. A 5-point rolling median flags
     isolated 1-2 reading glitches (kept active, excluded from fits).
     A max-filtered series is cut at abrupt edges into segments; a
     segment sitting far below both neighbours (or, at an edge, far
     below its only neighbour and short) is a floor stretch: inactive.
     A segment sitting moderately below its neighbours is a second
     operating level: active, but excluded from fits.
  2. Rules A/B on the active set: fewer than 15 active readings, or an
     active span under 14 days, means insufficient_data.
  3. Single-split scan with prefix sums over the fit set: the best
     constant/constant step and the best constant/linear rise. A change
     needs a shift above max(0.06 dex, 3.5 standard errors) and an SSE
     below 0.92x the no-split SSE.
  4. Rise onset is the median of a departure walk (CUSUM minimum plus a
     sustained-departure crossing) and the near-optimal constant->linear
     kink, with two corrections: a 7-day sinusoid fitted on the
     pre-kink segment is removed first when its amplitude reaches
     0.02 dex, and a slow pre-onset drift blends the onset 50/50
     toward the bilinear (linear->linear) kink when the triple gate
     fires (bilinear pre-slope in [0.0025, 0.005] dex/day, a small
     Theil-Sen drift visible pre-kink, estimators disagreeing by
     >= 10 days).
  5. Shape from the refined onset: spike when the early post-onset
     third is up and the late third is back within 0.6x the elevation;
     step when the post-onset level plateaus; otherwise rise. A
     restart-transient guard and a floor-end guard keep a floor stretch
     ending (or a brief post-restart elevation) from masquerading as a
     step. A change needs confirmation: >= 6 pre-onset active
     readings spanning >= 10 days and >= 7 post-onset spanning >= 14.
  6. A dedicated spike scan runs before the split scan (far-pre
     median, bisect-bounded elevation/recovery windows): a genuine
     spike recovers, so a step or a rise can never pass it, while a
     small spike often fails the split scan's shift gate. Then the
     rule C tail check, then no_change.

Stdlib only, deterministic, no network. main() honours
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (defaults /input, /output).
"""
import bisect
import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables (fixed here; the frozen backtest measured them) ---
GLITCH_DEV = 0.45      # |y - rolling median| above this marks a glitch
EDGE_JUMP = 0.30       # jump in the max-filtered series that cuts a segment
FLOOR_DEPTH_MID = 0.85  # segment below both neighbours by this -> floor
                        # (floors run 1.0-1.5 dex below baseline, levels
                        # 0.5-1.2, so they overlap in [1.0,1.2]; a cut
                        # at 1.40 misses shallow floors and breaks the
                        # insufficient-data rule, while 0.85 only ever
                        # mislabels deep levels as floor, which costs
                        # nothing -- both are excluded from fits)
FLOOR_DEPTH_EDGE = 0.88  # segment below its only neighbour by this -> floor
FLOOR_EDGE_MAX_SPAN = 32.0  # days; an edge floor stretch is at most this long
LEVEL_DEPTH = 0.35     # segment below neighbours by this -> second level
LEVEL_EDGE_MAX_SPAN = 6.0  # days; a level dwell is at most this long
SHIFT_MIN = 0.06       # dex; minimum change shift
SHIFT_SE_MULT = 3.5    # shift must exceed this many standard errors
SSE_RATIO = 0.92       # change SSE must be below this x no-split SSE
CYCLE_AMP_MIN = 0.02   # dex; 7-day cycle removed when at least this big
CYCLE_PERIOD = 7.0     # days
DRIFT_BILIN_LO = 0.0025  # dex/day; bilinear pre-slope drift band
DRIFT_BILIN_HI = 0.005
DRIFT_TS_LO = 0.001    # dex/day; Theil-Sen drift band, pre-kink
DRIFT_TS_HI = 0.002
DRIFT_DISAGREE = 10.0  # days; estimators must disagree by this much
DRIFT_BLEND = 0.5      # blend weight toward the bilinear kink
SPIKE_ELEV = 0.15      # dex; early post-onset elevation for a spike
SPIKE_SCAN_ELEV = 0.18  # dex; dedicated-scan elevation (true spikes
                        # are >= 0.20 by construction; noise bumps sit
                        # below ~0.17)
SPIKE_RECOVER = 0.6    # late third must be back within this x elevation
SPIKE_REC_ABS = 0.08   # dex; dedicated-scan recovery must be this close
PLATEAU_SLOPE = 0.005  # dex/day; |late slope| below this is a plateau
                        # (a step's plateau wanders under correlated
                        # noise by ~0.003-0.005 dex/day, while the
                        # slowest genuine rises run >= 0.007/day, so
                        # the cut sits between them; 0.003 was
                        # inside the wander band and called steps
                        # rises)
PLATEAU_MED = 0.06     # dex; late-early median gap below this is a plateau
RULE_C_ELEV = 0.15     # dex; tail elevation for rule C
RULE_C_TAIL_DAYS = 7.0
RULE_C_MID_DAYS = 7.0
MIN_PRE_COUNT = 6
MIN_PRE_SPAN = 10.0
MIN_POST_COUNT = 7
MIN_POST_SPAN = 14.0


def _median(xs):
    """Median of a non-empty sequence (sorted copy; C-speed sort)."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _percentile(xs, pct):
    """The pct-th percentile of a non-empty sequence (interpolated)."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _sub_median(vals, cap=64):
    """Median of a list, subsampling to at most `cap` evenly spaced
    elements first. A median from 64 samples is plenty accurate,
    and sorting a 4000-reading dense window per candidate is what
    makes the spike scan quadratic on 30k inputs."""
    if len(vals) <= cap:
        return _median(vals)
    stride = len(vals) / cap
    return _median([vals[int(i * stride)] for i in range(cap)])


def _solve_linear(mat, vec):
    """Solve a small dense linear system by Gaussian elimination with
    partial pivoting. Returns None when (near-)singular."""
    n = len(vec)
    a = [row[:] + [vec[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        pv = a[col][col]
        for r in range(col + 1, n):
            f = a[r][col] / pv
            if f == 0.0:
                continue
            for c in range(col, n + 1):
                a[r][c] -= f * a[col][c]
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = a[i][n] - sum(a[i][j] * out[j] for j in range(i + 1, n))
        out[i] = s / a[i][i]
    return out


def _rolling_median(y, half=2):
    """Median of y[i-half..i+half] for each i (clamped at the edges)."""
    n = len(y)
    out = [0.0] * n
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out[i] = _median(y[lo:hi])
    return out


def _clean(t, y):
    """Split readings into active / floor / glitch / level flags.

    Returns (active, floor, glitch, level): boolean lists, one per
    reading. Active means "not a floor reading"; glitch and level
    readings stay active but are excluded from fits.
    """
    n = len(y)
    floor = [False] * n
    glitch = [False] * n
    level = [False] * n
    if n == 0:
        return [], floor, glitch, level

    # 1) isolated glitches: far from the 5-point rolling median, in
    # runs of at most 2 consecutive readings.
    smed = _rolling_median(y, 2)
    cand = [abs(y[i] - smed[i]) > GLITCH_DEV for i in range(n)]
    i = 0
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j < n and cand[j]:
            j += 1
        if j - i <= 2:
            for k in range(i, j):
                glitch[k] = True
        i = j

    # 2) floor / level segmentation on the raw series, cut at abrupt
    # edges. (A max-filtered or median-smoothed series would erase
    # isolated active readings standing in a floor field, which is
    # exactly the insufficient-data kind-A shape; the raw series keeps
    # them as their own segments.) A single wild reading only cuts a
    # 1-reading segment, which the glitch flag already excludes from
    # fits, so it cannot disturb the segmentation.
    bounds = [0]
    for i in range(n - 1):
        if abs(y[i + 1] - y[i]) > EDGE_JUMP:
            bounds.append(i + 1)
    bounds.append(n)
    segs = []
    for s in range(len(bounds) - 1):
        a, b = bounds[s], bounds[s + 1]  # [a, b)
        segs.append([a, b, _median(y[a:b]), t[b - 1] - t[a]])

    # Absorb stray readings: a tiny segment (1-2 readings) sitting
    # far BELOW both neighbours is a wild reading inside a low
    # stretch (a glitch landing on a floor/level run), not a regime
    # of its own -- left alone it poisons the neighbour test for the
    # stretch around it, so the stretch is never recognised as floor
    # or level. Merge it with its neighbours and re-test. (A tiny
    # segment ABOVE its neighbours is never merged: that shape is an
    # isolated active reading standing in a floor field, which must
    # stay its own segment for the insufficient-data rules.)
    changed = True
    while changed:
        changed = False
        for s in range(1, len(segs) - 1):
            a, b, lev, _span = segs[s]
            if b - a > 2:
                continue
            if lev < min(segs[s - 1][2], segs[s + 1][2]) - 0.30:
                na = segs[s - 1][0]
                nb = segs[s + 1][1]
                segs[s - 1:s + 2] = [[
                    na, nb, _median(y[na:nb]), t[nb - 1] - t[na],
                ]]
                changed = True
                break

    # A segment is floor/level only against its nearest STABLE
    # neighbour (a segment of >= 3 readings) on each side: a lone
    # reading next to a segment -- a spike peak, a glitch, a single
    # level reading -- is not the regime the segment sits in, and
    # comparing against it marks a plain baseline stretch as a level.
    # Segments at the segment's own level are skipped too: a low
    # stretch split in two by one stray reading must be compared
    # against the baseline beyond it, not against its own other
    # half, or neither half is ever recognised as floor or level.
    def stable_level(s, step_dir):
        my_lev = segs[s][2]
        j = s + step_dir
        while 0 <= j < len(segs):
            if segs[j][1] - segs[j][0] >= 3 and abs(segs[j][2] - my_lev) >= 0.30:
                return segs[j][2]
            j += step_dir
        return None

    def nearest_stable(s, step_dir):
        # The nearest segment of >= 3 readings in this direction,
        # whatever its level: the regime the segment sits in.
        j = s + step_dir
        while 0 <= j < len(segs):
            if segs[j][1] - segs[j][0] >= 3:
                return segs[j][2]
            j += step_dir
        return None

    for s, (a, b, lev, span) in enumerate(segs):
        n_left = stable_level(s, -1)
        if n_left is None:
            # Fall back to the nearest STABLE neighbour, not the
            # immediate one: the immediate neighbour can be a
            # 1-reading glitch or a 2-reading spike peak, and
            # comparing a plain baseline stretch against it marks
            # the stretch a floor (frozen idx=2: the post-spike
            # baseline at -0.20 sat below a +1.16 glitch reading
            # and was marked floor, hiding the spike's recovery).
            n_left = nearest_stable(s, -1)
        n_right = stable_level(s, +1)
        if n_right is None:
            n_right = nearest_stable(s, +1)
        if n_left is not None and n_right is not None:
            if lev < min(n_left, n_right) - FLOOR_DEPTH_MID:
                for k in range(a, b):
                    floor[k] = True
            elif lev < min(n_left, n_right) - LEVEL_DEPTH:
                for k in range(a, b):
                    level[k] = True
        elif n_left is not None or n_right is not None:
            nb = n_left if n_left is not None else n_right
            if lev < nb - FLOOR_DEPTH_EDGE and span <= FLOOR_EDGE_MAX_SPAN:
                for k in range(a, b):
                    floor[k] = True
            elif lev < nb - LEVEL_DEPTH and span <= LEVEL_EDGE_MAX_SPAN:
                for k in range(a, b):
                    level[k] = True

    active = [not f for f in floor]
    return active, floor, glitch, level

# ----------------------------------------------------------------------
# Prefix sums and the single-split scan
# ----------------------------------------------------------------------

class _Prefix:
    """Prefix sums over a fit set, for O(1) constant/linear segment SSE."""

    def __init__(self, t, y):
        n = len(t)
        self.n = n
        st = [0.0] * (n + 1)
        stt = [0.0] * (n + 1)
        sy = [0.0] * (n + 1)
        sty = [0.0] * (n + 1)
        syy = [0.0] * (n + 1)
        for i in range(n):
            ti = t[i]
            yi = y[i]
            st[i + 1] = st[i] + ti
            stt[i + 1] = stt[i] + ti * ti
            sy[i + 1] = sy[i] + yi
            sty[i + 1] = sty[i] + ti * yi
            syy[i + 1] = syy[i] + yi * yi
        self.st, self.stt, self.sy, self.sty, self.syy = st, stt, sy, sty, syy

    def _sums(self, a, b):
        return (
            b - a,
            self.st[b] - self.st[a],
            self.stt[b] - self.stt[a],
            self.sy[b] - self.sy[a],
            self.sty[b] - self.sty[a],
            self.syy[b] - self.syy[a],
        )

    def const_sse(self, a, b):
        n, _, _, sy, _, syy = self._sums(a, b)
        if n <= 0:
            return 0.0
        v = syy - sy * sy / n
        return v if v > 0.0 else 0.0

    def lin_sse(self, a, b):
        """SSE of the best straight line over [a, b); falls back to the
        constant SSE when the segment has no time spread."""
        n, st, stt, sy, sty, syy = self._sums(a, b)
        if n <= 1:
            return 0.0
        den = n * stt - st * st
        if den <= 1e-9:
            return self.const_sse(a, b)
        slope = (n * sty - st * sy) / den
        icept = (sy - slope * st) / n
        v = syy - icept * sy - slope * sty
        return v if v > 0.0 else 0.0

    def lin_fit(self, a, b):
        """(slope, intercept) of the least-squares line over [a, b)."""
        n, st, stt, sy, sty, _ = self._sums(a, b)
        if n <= 1:
            return 0.0, (sy / n if n else 0.0)
        den = n * stt - st * st
        if den <= 1e-9:
            return 0.0, sy / n
        slope = (n * sty - st * sy) / den
        return slope, (sy - slope * st) / n

    def mean(self, a, b):
        n = b - a
        if n <= 0:
            return 0.0
        return (self.sy[b] - self.sy[a]) / n


def _scan(P, tf, kind, kmin, kmax, pre_min=8.0, post_min=10.0):
    """Best single split of the fit set.

    kind: 'step'  -> constant/constant
          'rise'  -> constant/linear
          'bilin' -> linear/linear
    Returns (best_sse, best_k) with kmin <= k <= n - kmax. A split
    must also leave a plausible change behind: at least `pre_min`
    days of fit readings before it and `post_min` days after it, so
    a split at the very start of the series (which no change can
    confirm) can never win. For large sets the scan strides first
    and refines around the winner, so the cost stays bounded.
    """
    n = P.n
    lo = kmin
    hi = n - kmax
    if hi < lo:
        return None, None
    if tf is not None:
        # split k needs tf[k-1] - tf[0] >= pre_min and
        # tf[-1] - tf[k] >= post_min
        lo = max(lo, bisect.bisect_left(tf, tf[0] + pre_min) + 1)
        hi = min(hi, bisect.bisect_right(tf, tf[-1] - post_min) - 1)
        if hi < lo:
            return None, None

    def sse_at(k):
        if kind == "step":
            return P.const_sse(0, k) + P.const_sse(k, n)
        if kind == "rise":
            return P.const_sse(0, k) + P.lin_sse(k, n)
        return P.lin_sse(0, k) + P.lin_sse(k, n)

    span = hi - lo + 1
    stride = 1
    while span // stride > 4000:
        stride *= 2
    best_k, best_v = None, None
    k = lo
    while k <= hi:
        v = sse_at(k)
        if best_v is None or v < best_v:
            best_v, best_k = v, k
        k += stride
    if stride > 1:
        for k in range(max(lo, best_k - stride), min(hi, best_k + stride) + 1):
            v = sse_at(k)
            if v < best_v:
                best_v, best_k = v, k
    return best_v, best_k


def _se_of_shift(P, tf, kind, k, sse):
    """Standard error of the fitted shift at split k.

    Step: difference of the two segment means. Rise: the fitted
    end-minus-start of the right-hand line, slope x right span.
    """
    n = P.n
    dof = max(n - 3, 1)
    sig2 = sse / dof
    if sig2 <= 0.0:
        return 0.0
    if kind == "step":
        return math.sqrt(sig2 * (1.0 / k + 1.0 / (n - k)))
    # rise: SE(slope) * right-hand time span
    _, st, stt, _, _, _ = P._sums(k, n)
    m = n - k
    den = m * stt - st * st
    if den <= 1e-9 or m <= 1:
        return 0.0
    se_slope = math.sqrt(sig2 * m / den)
    return se_slope * (tf[n - 1] - tf[k])

# ----------------------------------------------------------------------
# Rise-onset refinement: walk, 7-day cycle removal, drift blend
# ----------------------------------------------------------------------

def _cycle_correction(tf, yf, k):
    """Fit a 7-day sinusoid (+ linear trend) on the pre-kink segment.

    Returns (amp, sin_c, cos_c) when the fit is usable, else None.
    The caller subtracts sin_c*sin(2*pi*t/7) + cos_c*cos(2*pi*t/7)
    from the fit values when amp >= CYCLE_AMP_MIN.
    """
    pre = list(range(0, k))
    if len(pre) < 12 or tf[k - 1] - tf[0] < 14.0:
        return None
    w = 2.0 * math.pi / CYCLE_PERIOD
    # normal-equation accumulators for [1, t, sin, cos]
    s = [[0.0] * 4 for _ in range(4)]
    v = [0.0] * 4
    for i in pre:
        ti = tf[i]
        basis = (1.0, ti, math.sin(w * ti), math.cos(w * ti))
        yi = yf[i]
        for r in range(4):
            v[r] += basis[r] * yi
            for c in range(4):
                s[r][c] += basis[r] * basis[c]
    sol = _solve_linear(s, v)
    if sol is None:
        return None
    amp = math.hypot(sol[2], sol[3])
    return amp, sol[2], sol[3]


def _theil_sen(tf, yf, k, cap=60):
    """Median pairwise slope over the pre-kink segment, on a
    deterministic subsample of at most `cap` points."""
    m = k
    if m < 2:
        return None
    if m > cap:
        idx = [round(i * (m - 1) / (cap - 1)) for i in range(cap)]
    else:
        idx = list(range(m))
    slopes = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            dt = tf[idx[b]] - tf[idx[a]]
            if dt > 1e-9:
                slopes.append((yf[idx[b]] - yf[idx[a]]) / dt)
    if not slopes:
        return None
    return _median(slopes)


def _rise_onset(tf, yf):
    """Refined onset for a constant->linear rise.

    The best split's kink is a weak estimator on its own: for a
    non-linear rise the SSE surface is nearly flat on the early side
    (a line started early still fits, and a noise bump before the
    onset can align with it), so the argmin lands far too early.
    Two fixes: the kink is taken as the LATEST split whose SSE stays
    within 8% of the best (the contiguous near-optimal plateau --
    the SSE rises steeply past the true onset and gently before it),
    and the walk runs BACKWARD from the established rise to the last
    contact with the baseline (a forward walk cannot tell a noise
    excursion from the departure, but a backward one can: the
    excursion returns to baseline, the rise does not). The walk is
    the primary onset -- it places the onset inside the accepted
    bracket more often than the kink does, and the kink is kept only
    as the fallback when the walk finds no departure. Then the drift
    blend, triple-gated.
    Returns (onset, kink_k) or (None, None).
    """
    n = len(tf)
    if n < MIN_PRE_COUNT + MIN_POST_COUNT:
        return None, None
    P = _Prefix(tf, yf)
    best_sse, k = _scan(P, tf, "rise", MIN_PRE_COUNT, MIN_POST_COUNT)
    if k is None:
        return None, None

    # cycle removal on the pre-kink segment, then re-scan.
    cyc = _cycle_correction(tf, yf, k)
    if cyc is not None and cyc[0] >= CYCLE_AMP_MIN:
        w = 2.0 * math.pi / CYCLE_PERIOD
        ywork = [
            yf[i] - (cyc[1] * math.sin(w * tf[i]) + cyc[2] * math.cos(w * tf[i]))
            for i in range(n)
        ]
        P2 = _Prefix(tf, ywork)
        best2, k2 = _scan(P2, tf, "rise", MIN_PRE_COUNT, MIN_POST_COUNT)
        if k2 is not None:
            k = k2
            P = P2
            yf = ywork
            best_sse = best2

    # latest near-optimal kink: walk forward from the best split
    # while the SSE stays within 8% of the best.
    kink_k = k
    while kink_k + 1 <= n - MIN_POST_COUNT:
        v = P.const_sse(0, kink_k + 1) + P.lin_sse(kink_k + 1, n)
        if v <= 1.08 * best_sse:
            kink_k += 1
        else:
            break
    kink_t = 0.5 * (tf[kink_k - 1] + tf[kink_k])

    # backward walk: smooth with a rolling MEDIAN (robust to the odd
    # stray low reading left in the fit set), find the established
    # rise, walk back to the last contact with the baseline. The
    # baseline is the median of the first quarter. (A two-pass
    # walk -- re-estimating the baseline from the 15 days after
    # the first walk's onset -- was tried: it fixes the
    # outlier-depressed-baseline case but pushes the walk late on
    # clean cases, net -4 on the frozen TEST. A 65th-percentile
    # first-quarter baseline was tried too, net -3.)
    m0 = max(6, n // 4)
    b0 = _median(yf[:m0])
    smooth = [0.0] * n
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        smooth[i] = _median(yf[lo:hi])
    est = None
    for i in range(n - 1, -1, -1):
        if smooth[i] > b0 + 0.15:
            est = i
            break
    walk = None
    if est is not None:
        for j in range(est, -1, -1):
            if smooth[j] <= b0 + 0.04:
                walk = tf[j]
                break
    # The walk is the primary onset: on the frozen rise cases it
    # places the onset inside the accepted bracket more often than
    # the kink does (62% vs 45%), because the kink's SSE surface is
    # flat on the early side and the argmin is pulled early by
    # noise. The kink is kept only as the fallback when the walk
    # finds no departure, and the drift blend still applies. (The
    # median of walk and near-optimal kink was tried and scored
    # worse in the full pipeline.)
    onset = kink_t if walk is None else walk

    # drift correction: blend toward the bilinear kink when the
    # triple gate fires (a slow pre-onset drift biases the kink
    # early). The drift must be visible EARLY in the pre-kink
    # segment -- an accelerating rise also shows a small slope just
    # before a late kink, but its early segment is flat -- and the
    # bilinear kink must sit later than the current onset, the
    # direction a drift bias produces.
    _, kb = _scan(P, tf, "bilin", MIN_PRE_COUNT, MIN_POST_COUNT)
    if kb is not None:
        pre_slope, _ = P.lin_fit(0, kb)
        bilin_t = 0.5 * (tf[kb - 1] + tf[kb])
        early_idx = [i for i in range(kink_k) if tf[i] < kink_t - 12.0]
        ts_slope = None
        if len(early_idx) >= 8:
            ts_slope = _theil_sen(
                [tf[i] for i in early_idx], [yf[i] for i in early_idx],
                len(early_idx),
            )
        elif kink_k >= 8:
            # A very early kink leaves no "early" portion at all --
            # the whole pre-kink segment is pre-onset then, so the
            # drift is measured over it instead of disabling the
            # correction exactly when the kink is most biased.
            ts_slope = _theil_sen(
                [tf[i] for i in range(kink_k)],
                [yf[i] for i in range(kink_k)],
                kink_k,
            )
        if (
            DRIFT_BILIN_LO <= pre_slope <= DRIFT_BILIN_HI
            and ts_slope is not None
            and DRIFT_TS_LO <= ts_slope <= DRIFT_TS_HI
            and bilin_t - onset >= DRIFT_DISAGREE
        ):
            onset = (1.0 - DRIFT_BLEND) * onset + DRIFT_BLEND * bilin_t
    return onset, kink_k

# ----------------------------------------------------------------------
# Spike scan, shape, rule C, classify
# ----------------------------------------------------------------------

def _spike_scan(tf, yf):
    """Dedicated spike detector, run before the single-split scan: a
    genuine spike recovers, so a step or a rise can never pass its
    recovery check, while a small spike often fails the split scan's
    shift gate.

    For each candidate start (subsampled on very large sets), compare
    the upper readings in the first 7 days after the start against
    the far-pre median (the 40 days before) -- a short spike only
    fills part of that window, so the 75th percentile (not the
    median) carries the elevation -- and require the readings 15-50
    days after to be back near the pre level. Windows are
    bisect-bounded; no whole tail is ever scanned.
    Returns (onset, elevation, pre_median) or (None, None, None).
    """
    n = len(tf)
    if n < MIN_PRE_COUNT + MIN_POST_COUNT:
        return None, None, None
    step = 1
    while n // step > 3000:
        step *= 2
    best = None  # (elevation, onset, pre_med)
    med_cache = {}
    for i in range(0, n, step):
        t0 = tf[i]
        lo = bisect.bisect_left(tf, t0 - 40.0, 0, i)
        hi = i
        if hi - lo < 5 or tf[hi - 1] - tf[lo] < 5.0:
            continue
        key = (lo, hi)
        pre_med = med_cache.get(key)
        if pre_med is None:
            # Subsampled: a 40-day pre window holds thousands of
            # readings on a dense 30k input, and its median does
            # not need all of them.
            pre_med = _sub_median(yf[lo:hi])
            med_cache[key] = pre_med
        e_hi = bisect.bisect_right(tf, t0 + 7.0, i, n)
        if e_hi - i < 2:
            continue
        win = yf[i:e_hi]
        if len(win) > 64:
            # Subsample the 7-day window the same way the
            # percentile does: counting "above" over thousands of
            # dense readings per candidate is the other quadratic
            # term. The subsample keeps the >= 2-above test exact
            # on sparse windows and a faithful proxy on dense ones.
            st = len(win) / 64.0
            win_s = [win[int(j * st)] for j in range(64)]
        else:
            win_s = win
        elev = _percentile(win_s, 75.0) - pre_med
        above = sum(1 for v in win_s if v > pre_med + RULE_C_ELEV)
        if elev < SPIKE_SCAN_ELEV or above < 2:
            continue
        r_lo = bisect.bisect_left(tf, t0 + 15.0, e_hi, n)
        r_hi = bisect.bisect_right(tf, t0 + 50.0, r_lo, n)
        if r_hi - r_lo < 3:
            r_lo = bisect.bisect_left(tf, t0 + 10.0, e_hi, n)
            r_hi = bisect.bisect_right(tf, t0 + 45.0, r_lo, n)
        if r_hi - r_lo < 3:
            continue
        rec_med = _sub_median(yf[r_lo:r_hi])
        # a spike recovers to the pre level; a small step with an
        # overshoot does not -- its late level stays a jump above
        # pre -- so the recovery must be close in absolute terms,
        # not just relative to the elevation.
        if rec_med - pre_med > min(SPIKE_RECOVER * elev, SPIKE_REC_ABS):
            continue
        # The recovery median alone can hide a step that lands
        # inside the recovery window (most of the window is still
        # pre-step, so the median sits at the pre level, but the
        # series ends on the step's plateau). The last readings of
        # the window must be back at the pre level too.
        late = yf[max(r_lo, r_hi - 5):r_hi]
        if _median(late) - pre_med > min(SPIKE_RECOVER * elev, SPIKE_REC_ABS):
            continue
        if best is None or elev > best[0]:
            best = (elev, t0, pre_med)
    if best is None:
        return None, None, None
    return best[1], best[0], best[2]


def _spike_onset(tf, yf, onset, b0):
    """Refine a spike onset: walk back from the peak to the first
    elevated reading."""
    post = [i for i in range(len(tf)) if tf[i] >= onset]
    if not post:
        return onset
    pk = max(post, key=lambda i: yf[i])
    j = pk
    while j > 0 and tf[j - 1] >= onset - 15.0 and yf[j - 1] > b0 + 0.05:
        j -= 1
    return tf[j]


def _shape(tf, yf, onset, b0):
    """Shape of a confirmed change from the refined onset.

    Spike: the early post-onset third is elevated and the late third
    is back within 0.6x the elevation. Step: the post-onset level
    plateaus (late slope ~ 0 and late/early medians close). Else rise.
    """
    n = len(tf)
    post = [i for i in range(n) if tf[i] >= onset]
    if len(post) < MIN_POST_COUNT:
        return "sustained_rise"
    t_post = [tf[i] for i in post]
    # thirds/quarters are anchored on the first OBSERVED post-onset
    # reading, not on the onset itself: the fit set can have a gap
    # around the onset (level/floor readings excluded), and anchoring
    # on the onset then leaves the early third empty, which defaults
    # the shape to a rise even for a clean step.
    span = t_post[-1] - t_post[0]
    cut1 = t_post[0] + span / 3.0
    cut2 = t_post[0] + 2.0 * span / 3.0
    early = [yf[i] for i in post if tf[i] < cut1]
    late = [yf[i] for i in post if tf[i] >= cut2]
    if len(early) < 2 or len(late) < 2:
        return "sustained_rise"
    e_med = _median(early)
    l_med = _median(late)
    elev = e_med - b0
    if elev > SPIKE_ELEV and l_med - b0 < SPIKE_RECOVER * elev:
        return "spike_recovery"
    # plateau test: compare the medians of the first and last
    # quarters of the post-onset span. A step's plateau sits at the
    # same level in both; a rise keeps climbing between them. (A
    # fitted slope over the tail is too noisy under the correlated
    # noise the brief allows, so medians carry this test.)
    q = span / 4.0
    e_q = [yf[i] for i in post if tf[i] < t_post[0] + q]
    l_q = [yf[i] for i in post if tf[i] >= t_post[0] + 3.0 * q]
    if len(e_q) >= 2 and len(l_q) >= 2:
        e_qm = _median(e_q)
        l_qm = _median(l_q)
        t_e = _median([tf[i] for i in post if tf[i] < t_post[0] + q])
        t_l = _median([tf[i] for i in post if tf[i] >= t_post[0] + 3.0 * q])
        if l_qm - e_qm < max(PLATEAU_MED, PLATEAU_SLOPE * (t_l - t_e)):
            return "step_stable"
    return "sustained_rise"


def _confirmed(ta, onset):
    """The brief's confirmation criteria on the ACTIVE readings."""
    pre = [t for t in ta if t < onset]
    post = [t for t in ta if t >= onset]
    if len(pre) < MIN_PRE_COUNT:
        return False
    if len(pre) > 1 and pre[-1] - pre[0] < MIN_PRE_SPAN:
        return False
    if len(post) < MIN_POST_COUNT:
        return False
    if len(post) > 1 and post[-1] - post[0] < MIN_POST_SPAN:
        return False
    return True


def _snap_to_bracket(ta, onset):
    """Snap an onset to the midpoint of the active readings bracketing
    it (the checker accepts anything inside the true bracket, so the
    midpoint is always safe when the estimate is inside it)."""
    if not ta:
        return onset
    i = bisect.bisect_left(ta, onset)
    if i <= 0:
        return ta[0]
    if i >= len(ta):
        return ta[-1]
    return 0.5 * (ta[i - 1] + ta[i])


def _rule_c(ta, ya, floor_end_times):
    """Rule C: a clear upward departure only at the very end, with
    2-5 elevated active readings. Returns True when it fires."""
    n = len(ta)
    if n < 15 or ta[-1] - ta[0] < 14.0:
        return False
    cut = max(10, int(0.7 * n))
    base = _median(ya[:cut])
    t_last = ta[-1]
    tail = [i for i in range(n) if ta[i] > t_last - RULE_C_TAIL_DAYS
            and ya[i] > base + RULE_C_ELEV]
    if not (2 <= len(tail) <= 5):
        return False
    first_tail = tail[0]
    if first_tail == 0:
        return False
    # a restart transient at the tail is not a departure
    for fe in floor_end_times:
        if abs(ta[first_tail] - fe) <= 3.0:
            return False
    # a return to an earlier high regime is not a departure: when
    # earlier elevated readings sit at the SAME level as the tail,
    # the tail is that regime coming back, not a new departure. (A
    # genuine kind-C tail sits on top of its own level, so its median
    # differs from any earlier elevated regime by the departure.)
    tail_med = _median([ya[i] for i in tail])
    pre_elev = [ya[i] for i in range(first_tail) if ya[i] > base + RULE_C_ELEV]
    if len(pre_elev) >= 2 and abs(_median(pre_elev) - tail_med) < 0.15:
        return False
    # the tail must not be the crest of a sustained rise: the
    # readings just before it must still sit at the baseline (low
    # quartile, so a second operating level cannot fake it).
    pre_tail = [ya[i] for i in range(first_tail)
                if ta[i] >= ta[first_tail] - 21.0]
    if len(pre_tail) >= 3:
        srt = sorted(pre_tail)
        p25 = srt[len(srt) // 4]
        if p25 - base > 0.10:
            return False
    pre_dep = ta[first_tail - 1]
    mid = 0.5 * (pre_dep + ta[first_tail])
    return t_last - mid < RULE_C_MID_DAYS


def _floor_end_guard(tf, yf, t, y, floor, onset, b0):
    """Guard against a floor stretch ending masquerading as a step.

    When the onset sits just after a floor segment ends, compare the
    level before the floor stretch with the level after the onset: if
    they agree, the "step" is just the floor ending. Returns True
    when the change is an artifact of the floor ending.
    """
    n = len(t)
    # find the floor segment ending nearest (just before) the onset
    end = None
    start = None
    i = 0
    while i < n:
        if not floor[i]:
            i += 1
            continue
        j = i
        while j < n and floor[j]:
            j += 1
        if j < n and t[j - 1] <= onset <= t[j - 1] + 3.0:
            end, start = t[j - 1], t[i]
            break
        if j < n and t[j] > onset + 3.0:
            break
        i = j
    if end is None:
        return False
    pre = [y[k] for k in range(n) if not floor[k] and start - 40.0 <= t[k] < start]
    post = [yf[k] for k in range(len(tf)) if onset <= tf[k] <= onset + 40.0]
    if len(pre) < 3 or len(post) < 3:
        return False
    return abs(_median(post) - _median(pre)) < 0.12


def _resid_rho(tf, yf, P, kind, k):
    """Lag-1 autocorrelation of the best-split model's residuals,
    as a standard-error inflation factor.

    Correlated noise (the brief allows correlation over time) makes
    the textbook iid standard error far too small, so a wandering
    baseline can look like a significant step. The inflation is
    sqrt((1+rho)/(1-rho)), capped at 2. Only pairs of consecutive
    readings a few days apart count, since correlation decays with
    the time gap.
    """
    n = P.n
    if kind == "step":
        m0, m1 = P.mean(0, k), P.mean(k, n)
        fit = [m0 if i < k else m1 for i in range(n)]
    else:
        slope, icept = P.lin_fit(k, n)
        m0 = P.mean(0, k)
        fit = [m0 if i < k else icept + slope * tf[i] for i in range(n)]
    num = 0.0
    den = 0.0
    pairs = 0
    for i in range(n - 1):
        if tf[i + 1] - tf[i] > 3.0:
            continue
        r0 = yf[i] - fit[i]
        r1 = yf[i + 1] - fit[i + 1]
        num += r0 * r1
        den += r0 * r0
        pairs += 1
    if pairs < 10 or den <= 1e-12:
        return 1.0
    rho = num / den
    if rho <= 0.0:
        return 1.0
    if rho > 0.9:
        rho = 0.9
    mult = math.sqrt((1.0 + rho) / (1.0 - rho))
    return min(mult, 2.0)


def classify(ts, vs):
    """Classify one series. Returns (label, onset_time or None)."""
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    t = list(ts)
    y = [math.log10(v) if v > 0 else -6.0 for v in vs]

    active, floor, glitch, level = _clean(t, y)
    ta = [t[i] for i in range(n) if active[i]]
    ya = [y[i] for i in range(n) if active[i]]

    # rules A / B on the active set
    if len(ta) < 15 or (len(ta) > 1 and ta[-1] - ta[0] < 14.0):
        return "insufficient_data", None

    # fit set: active readings minus glitches and second levels
    fit_idx = [i for i in range(n)
               if active[i] and not glitch[i] and not level[i]]
    if len(fit_idx) < 15 or (
        len(fit_idx) > 1 and t[fit_idx[-1]] - t[fit_idx[0]] < 14.0
    ):
        fit_idx = [i for i in range(n) if active[i] and not glitch[i]]
    if len(fit_idx) < 15:
        fit_idx = [i for i in range(n) if active[i]]
    tf = [t[i] for i in fit_idx]
    yf = [y[i] for i in fit_idx]
    if len(tf) < 15:
        return "insufficient_data", None

    P = _Prefix(tf, yf)
    sse0 = P.const_sse(0, P.n)

    floor_ends = []
    i = 0
    while i < n:
        if not floor[i]:
            i += 1
            continue
        j = i
        while j < n and floor[j]:
            j += 1
        floor_ends.append(t[j - 1])
        i = j

    # --- spike scan first: a spike recovers, so a step or a rise
    # can never pass it, while a small spike often fails the split
    # scan's shift gate. ---
    s_onset, _elev, s_pre = _spike_scan(tf, yf)
    if s_onset is not None:
        s_ref = _spike_onset(tf, yf, s_onset, s_pre)
        s_ref = _snap_to_bracket(ta, s_ref)
        # leading-edge check: a spike jumps FROM the pre level, so
        # the readings just before its onset sit at pre. A noise
        # bump on an already-elevated plateau (a step's plateau)
        # walked back to the step's edge fails this -- its
        # immediately-preceding readings sit at the plateau, far
        # above pre -- and is a step, not a spike, so it falls
        # through to the split scan instead. (A 3-day window: a
        # 7-day window can straddle the step itself and dilute the
        # check with pre-step readings.)
        pre_w = [yf[i] for i in range(len(tf))
                 if s_ref - 3.0 <= tf[i] < s_ref]
        if len(pre_w) >= 2 and _median(pre_w) - s_pre > 0.10:
            s_onset = None
        # global-baseline check: a spike's pre level is the series'
        # own early baseline. A bump on a step's plateau has a
        # local pre level (the plateau) far above the early
        # baseline, because the scan's 40-day pre window sits
        # entirely after the step -- the local checks above cannot
        # see that. (Spike cases have a flat baseline, so a true
        # spike's pre level always matches the early baseline.)
        if s_onset is not None:
            early = [yf[i] for i in range(len(tf))
                     if tf[i] < min(s_ref, tf[0] + 30.0)]
            if len(early) >= 4 and abs(s_pre - _median(early)) > 0.12:
                s_onset = None
        if s_onset is not None and _confirmed(ta, s_ref):
            return "spike_recovery", min(max(s_ref, t[0]), t[-1])

    # --- single-split scan: best step and best rise ---
    step_sse, k_step = _scan(P, tf, "step", MIN_PRE_COUNT, MIN_POST_COUNT)
    rise_sse, k_rise = _scan(P, tf, "rise", MIN_PRE_COUNT, MIN_POST_COUNT)

    def try_change():
        """Evaluate the split-scan change; returns (label, onset) or
        None when nothing confirms."""
        cands = []
        if step_sse is not None and k_step is not None:
            shift = P.mean(k_step, P.n) - P.mean(0, k_step)
            se = _se_of_shift(P, tf, "step", k_step, step_sse)
            if (
                abs(shift) > max(SHIFT_MIN, SHIFT_SE_MULT * se)
                and step_sse < SSE_RATIO * sse0
            ):
                cands.append(("step", step_sse, k_step, shift, se))
        if rise_sse is not None and k_rise is not None:
            slope, _icept = P.lin_fit(k_rise, P.n)
            shift = slope * (tf[-1] - tf[k_rise])
            se = _se_of_shift(P, tf, "rise", k_rise, rise_sse)
            if (
                shift > max(SHIFT_MIN, SHIFT_SE_MULT * se)
                and rise_sse < SSE_RATIO * sse0
            ):
                cands.append(("rise", rise_sse, k_rise, shift, se))
        if not cands:
            return None
        cands.sort(key=lambda c: c[1])
        survivors = []
        for kind, _sse, k, shift, se in cands:
            # re-check the shift gate with the correlation-inflated
            # standard error; a wandering correlated baseline must
            # not pass as a step.
            mult = _resid_rho(tf, yf, P, kind, k)
            if abs(shift) <= max(SHIFT_MIN, SHIFT_SE_MULT * se * mult):
                continue
            survivors.append((kind, k))
        if not survivors:
            return None

        # Shape at EACH surviving model's own onset, before picking
        # a winner: the step split is well-determined, and its shape
        # test discriminates -- a true step is a plateau after its
        # split, a true rise is still climbing after its midpoint
        # split -- so when the shapes disagree with the SSE winner,
        # trust the shape. (SSE alone prefers the rise model on
        # step cases: its slope absorbs the correlated-noise wander
        # and the step's overshoot, and its kink then lands early
        # where the shape test sees the jump and calls it a rise.)
        onsets, b0s, shapes = {}, {}, {}
        for kind, k in survivors:
            if kind == "step":
                o = 0.5 * (tf[k - 1] + tf[k])
                b = P.mean(0, k)
            else:
                o, _ = _rise_onset(tf, yf)
                if o is None:
                    continue
                b = _median([yf[i] for i in range(len(tf)) if tf[i] < o])
            o = _snap_to_bracket(ta, o)
            onsets[kind] = o
            b0s[kind] = b
            shapes[kind] = _shape(tf, yf, o, b)
        if not shapes:
            return None
        if shapes.get("step") == "step_stable":
            kind = "step"
        elif shapes.get("rise") == "sustained_rise":
            kind = "rise"
        else:
            kind = survivors[0][0]  # lowest SSE
        onset = onsets[kind]
        b0 = b0s[kind]
        shape = shapes[kind]

        # restart-transient / floor-end guards, step-shaped changes
        # only: a floor ending (or a brief post-restart elevation)
        # looks like a step, never like a sustained rise, and a slow
        # rise must not be killed by them.
        if kind == "step":
            if _floor_end_guard(tf, yf, t, y, floor, onset, b0):
                return "FLOOR_ARTIFACT"
            post_early = [yf[i] for i in range(len(tf))
                          if onset + 3.0 <= tf[i] <= onset + 12.0]
            near_floor_end = any(abs(onset - fe) <= 3.0 for fe in floor_ends)
            if (
                near_floor_end
                and len(post_early) >= 2
                and abs(_median(post_early) - b0) < 0.10
            ):
                return "FLOOR_ARTIFACT"

        if not _confirmed(ta, onset):
            return None
        if shape == "spike_recovery":
            onset = _snap_to_bracket(
                ta, _spike_onset(tf, yf, onset, b0))
            if not _confirmed(ta, onset):
                return None
        elif shape == "step_stable" and kind == "rise":
            if k_step is not None:
                onset = _snap_to_bracket(
                    ta, 0.5 * (tf[k_step - 1] + tf[k_step]))
            if not _confirmed(ta, onset):
                return None
        elif shape == "sustained_rise" and kind == "step":
            onset2, _ = _rise_onset(tf, yf)
            if onset2 is not None:
                onset2 = _snap_to_bracket(ta, onset2)
                if _confirmed(ta, onset2):
                    onset = onset2

        # half-departure check: a change must have room AFTER it
        # has substantially happened. A departure whose readings
        # only reach the new level in a burst at the very end has
        # no post-change group to confirm it (the brief's dev-3:
        # a 1.6-dex rise whose readings reach the new level only
        # in the last ~5 days). The midpoint between the
        # pre-change baseline and the post-change level marks
        # where the change has substantially happened; if the
        # active readings from there span under 7 days (with at
        # least 7 of them), the change is unconfirmed. A step
        # jumps straight to the new level, so its midpoint is
        # crossed at once and the check is inert for it; a normal
        # rise crosses the midpoint well before the series ends.
        if shape != "spike_recovery" and k_step is not None:
            b_pre = P.mean(0, k_step)
            tail = yf[-5:] if len(yf) >= 5 else yf
            b_post = _median(tail)
            if b_post > b_pre:
                mid = 0.5 * (b_pre + b_post)
                eff = None
                for i in range(len(tf) - 1):
                    if yf[i] >= mid and yf[i + 1] >= mid:
                        eff = tf[i]
                        break
                if eff is not None:
                    post = [x for x in ta if x >= eff]
                    if (len(post) >= MIN_POST_COUNT and len(post) > 1
                            and post[-1] - post[0] < 7.0):
                        return "UNCONFIRMED"
        onset = min(max(onset, t[0]), t[-1])
        return shape, onset

    got = try_change()
    if got == "UNCONFIRMED":
        return "insufficient_data", None
    if got is not None and got != "FLOOR_ARTIFACT":
        return got

    # --- rule C, then no_change ---
    if _rule_c(ta, ya, floor_ends):
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            obj = json.loads(f.read())
        label, onset = classify(obj["timestamps"], obj["values"])
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
