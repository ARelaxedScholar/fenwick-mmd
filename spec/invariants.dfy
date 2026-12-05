// Formal Verification of Core Theorems & Algorithmic Invariants for `fenwick-mmd`
// Reference: Choi, Pandey, & Sarkar (2026),
// "Minimax-Optimal Kernel Two-sample Testing in Sub-quadratic Time" (arXiv:2612.05470)
//
// Refinement boundary:
//   - All theorems below are proved over exact mathematical reals (`real`) and integers (`int`).
//   - The Rust implementation executes in IEEE-754 `f64` with libm `exp`/`cos`/`sin` and a
//     deterministic seeded PRNG (SplitMix64/Xoshiro256**) for permutation resampling.
//   - Zero `assume`, zero `{:axiom}`, zero `{:verify false}`.

module FenwickMmdSpec {

  // ============================================================================
  // 1. Real-arithmetic helpers (Z3 4.12.1-safe, explicit sign splits)
  // ============================================================================

  opaque function Abs(x: real): real {
    if x < 0.0 then -x else x
  }

  lemma AbsNonNeg(x: real)
    ensures Abs(x) >= 0.0
  {
    reveal Abs();
  }

  lemma AbsTriangle(x: real, y: real)
    ensures Abs(x + y) <= Abs(x) + Abs(y)
  {
    reveal Abs();
  }

  lemma AbsSubTriangle(a: real, b: real, c: real)
    ensures Abs(a - c) <= Abs(a - b) + Abs(b - c)
  {
    reveal Abs();
  }

  lemma NonNegMul(a: real, b: real)
    requires a >= 0.0 && b >= 0.0
    ensures a * b >= 0.0
  {}

  lemma AbsMul(a: real, b: real)
    ensures Abs(a * b) == Abs(a) * Abs(b)
  {
    reveal Abs();
    if a >= 0.0 && b >= 0.0 {
      NonNegMul(a, b);
    } else if a >= 0.0 && b < 0.0 {
      NonNegMul(a, -b);
    } else if a < 0.0 && b >= 0.0 {
      NonNegMul(-a, b);
    } else {
      NonNegMul(-a, -b);
    }
  }

  lemma MulMonoNonNeg(a: real, b: real, c: real, d: real)
    requires 0.0 <= a <= b
    requires 0.0 <= c <= d
    ensures a * c <= b * d
  {
    NonNegMul(b - a, c);
    NonNegMul(b, d - c);
  }

  lemma DistRight(a: real, b: real, c: real)
    ensures a * c + b * c == (a + b) * c
  {}

  lemma HalfCancel(denom: real, delta: real)
    requires denom > 0.0
    ensures (2.0 / denom) * ((denom / 2.0) * delta) == delta
  {}

  lemma FullCancel(denom: real, delta: real)
    requires denom > 0.0
    ensures (2.0 / denom) * (denom * delta) == 2.0 * delta
  {}

  lemma MulAssoc3(a: real, b: real, c: real)
    ensures (a * b) * c == a * (b * c)
  {}

  lemma AbsMulBound(x: real, y: real, bx: real, by_: real, prod: real, bprod: real)
    requires Abs(x) <= bx && Abs(y) <= by_
    requires prod == x * y && bprod == bx * by_
    ensures Abs(prod) <= bprod
  {
    AbsNonNeg(x);
    AbsNonNeg(y);
    AbsMul(x, y);
    MulMonoNonNeg(Abs(x), bx, Abs(y), by_);
  }

  lemma AbsOfNonNeg(x: real)
    requires x >= 0.0
    ensures Abs(x) == x
  {
    reveal Abs();
  }

  lemma AbsNeg(x: real)
    ensures Abs(-x) == Abs(x)
  {
    reveal Abs();
  }

  lemma CombineProdDiff(
    p1: real, p2: real, a: real, b: real, diff: real,
    prevBnd: real, bnd: real, curPow: real, deltaMax: real
  )
    requires diff == p1 * a - p2 * b
    requires Abs(p1 - p2) <= prevBnd
    requires Abs(a) <= bnd
    requires Abs(p2) <= curPow
    requires Abs(a - b) <= deltaMax
    ensures Abs(diff) <= prevBnd * bnd + curPow * deltaMax
  {
    var t1 := (p1 - p2) * a;
    var t2 := p2 * (a - b);
    var r1 := prevBnd * bnd;
    var r2 := curPow * deltaMax;
    AbsMulBound(p1 - p2, a, prevBnd, bnd, t1, r1);
    AbsMulBound(p2, a - b, curPow, deltaMax, t2, r2);
    assert diff == t1 + t2;
    assert Abs(diff) == Abs(t1 + t2);
    AbsTriangle(t1, t2);
  }

  lemma PolyCoeffCombine(dm1: real, prevPow: real, bnd: real, deltaMax: real)
    ensures (dm1 * prevPow * deltaMax) * bnd + (bnd * prevPow) * deltaMax
            == (dm1 + 1.0) * (bnd * prevPow) * deltaMax
  {}

  lemma Mmd4DeltaAlgebraicStep(
    dxx: real, dyy: real, dxy: real,
    nn1: real, mm1: real, nm: real, delta: real
  )
    requires nn1 > 0.0 && mm1 > 0.0 && nm > 0.0 && delta >= 0.0
    requires Abs(dxx) <= (nn1 / 2.0) * delta
    requires Abs(dyy) <= (mm1 / 2.0) * delta
    requires Abs(dxy) <= nm * delta
    ensures Abs((2.0 / nn1) * dxx + (2.0 / mm1) * dyy - (2.0 / nm) * dxy) <= 4.0 * delta
  {
    var c1 := 2.0 / nn1;
    var c2 := 2.0 / mm1;
    var c3 := 2.0 / nm;
    AbsOfNonNeg(c1);
    AbsOfNonNeg(c2);
    AbsOfNonNeg(c3);
    AbsNeg(c3);
    AbsMul(c1, dxx);
    AbsMul(c2, dyy);
    AbsMul(c3, dxy);
    NonNegMul(c1, (nn1 / 2.0) * delta - Abs(dxx));
    NonNegMul(c2, (mm1 / 2.0) * delta - Abs(dyy));
    NonNegMul(c3, nm * delta - Abs(dxy));
    HalfCancel(nn1, delta);
    HalfCancel(mm1, delta);
    FullCancel(nm, delta);
    assert c1 * Abs(dxx) <= delta;
    assert c2 * Abs(dyy) <= delta;
    assert c3 * Abs(dxy) <= 2.0 * delta;
    assert Abs(c1 * dxx) <= delta;
    assert Abs(c2 * dyy) <= delta;
    AbsNeg(c3 * dxy);
    assert Abs(-(c3 * dxy)) == Abs(c3 * dxy);
    assert Abs(-c3 * dxy) == c3 * Abs(dxy);
    assert Abs(-c3 * dxy) <= 2.0 * delta;
    AbsTriangle(c1 * dxx, c2 * dyy);
    AbsTriangle(c1 * dxx + c2 * dyy, -c3 * dxy);
    assert (c1 * dxx + c2 * dyy) + (-c3 * dxy) == (2.0 / nn1) * dxx + (2.0 / mm1) * dyy - (2.0 / nm) * dxy;
  }

  function PowReal(base: real, exp: nat): real {
    if exp == 0 then 1.0 else base * PowReal(base, exp - 1)
  }

  lemma PowRealNonNeg(base: real, exp: nat)
    requires base >= 0.0
    ensures PowReal(base, exp) >= 0.0
  {
    if exp > 0 {
      PowRealNonNeg(base, exp - 1);
      NonNegMul(base, PowReal(base, exp - 1));
    }
  }

  lemma PowRealMono(a: real, b: real, exp: nat)
    requires 0.0 <= a <= b
    ensures PowReal(a, exp) <= PowReal(b, exp)
  {
    if exp > 0 {
      PowRealNonNeg(a, exp - 1);
      PowRealMono(a, b, exp - 1);
      MulMonoNonNeg(a, b, PowReal(a, exp - 1), PowReal(b, exp - 1));
    }
  }

  // ============================================================================
  // 2. Lower-Triangular Kernel Sums & Exact MMD Decomposition (Section 3)
  // ============================================================================

  function RowSum<T>(z: seq<T>, k: (T, T) -> real, i: nat, jEnd: nat): real
    requires i < |z|
    requires jEnd <= |z|
  {
    if jEnd == 0 then 0.0
    else RowSum(z, k, i, jEnd - 1) + k(z[i], z[jEnd - 1])
  }

  function LowerTriSumPrefix<T>(z: seq<T>, k: (T, T) -> real, iEnd: nat): real
    requires iEnd <= |z|
  {
    if iEnd == 0 then 0.0
    else LowerTriSumPrefix(z, k, iEnd - 1) + RowSum(z, k, iEnd - 1, iEnd - 1)
  }

  function LowerTriSum<T>(z: seq<T>, k: (T, T) -> real): real {
    LowerTriSumPrefix(z, k, |z|)
  }

  function CrossRowSum<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, i: nat, jEnd: nat): real
    requires i < |x|
    requires jEnd <= |y|
  {
    if jEnd == 0 then 0.0
    else CrossRowSum(x, y, k, i, jEnd - 1) + k(x[i], y[jEnd - 1])
  }

  function CrossSumPrefix<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, iEnd: nat): real
    requires iEnd <= |x|
  {
    if iEnd == 0 then 0.0
    else CrossSumPrefix(x, y, k, iEnd - 1) + CrossRowSum(x, y, k, iEnd - 1, |y|)
  }

  function CrossSum<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real): real {
    CrossSumPrefix(x, y, k, |x|)
  }

  function CrossSumByY<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, jEnd: nat): real
    requires jEnd <= |y|
  {
    if jEnd == 0 then 0.0
    else CrossSumByY(x, y, k, jEnd - 1) + RowSumOverX(x, y[jEnd - 1], k, |x|)
  }

  function RowSumOverX<T>(x: seq<T>, yj: T, k: (T, T) -> real, iEnd: nat): real
    requires iEnd <= |x|
  {
    if iEnd == 0 then 0.0
    else RowSumOverX(x, yj, k, iEnd - 1) + k(x[iEnd - 1], yj)
  }

  lemma CrossSumSwapHelper<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, iEnd: nat, jEnd: nat)
    requires iEnd <= |x| && jEnd <= |y|
    ensures CrossSumPrefixJ(x, y, k, iEnd, jEnd) == CrossSumByYPrefixI(x, y, k, iEnd, jEnd)
  {
    if iEnd == 0 || jEnd == 0 {
      if iEnd == 0 {
        CrossSumByYPrefixIZero(x, y, k, jEnd);
      } else {
        CrossSumPrefixJZero(x, y, k, iEnd);
      }
    } else {
      CrossSumSwapHelper(x, y, k, iEnd - 1, jEnd);
      CrossSumSwapHelper(x, y, k, iEnd, jEnd - 1);
      CrossSumSwapHelper(x, y, k, iEnd - 1, jEnd - 1);
    }
  }

  function CrossSumPrefixJ<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, iEnd: nat, jEnd: nat): real
    requires iEnd <= |x| && jEnd <= |y|
  {
    if iEnd == 0 then 0.0
    else CrossSumPrefixJ(x, y, k, iEnd - 1, jEnd) + CrossRowSum(x, y, k, iEnd - 1, jEnd)
  }

  function CrossSumByYPrefixI<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, iEnd: nat, jEnd: nat): real
    requires iEnd <= |x| && jEnd <= |y|
  {
    if jEnd == 0 then 0.0
    else CrossSumByYPrefixI(x, y, k, iEnd, jEnd - 1) + RowSumOverX(x, y[jEnd - 1], k, iEnd)
  }

  lemma CrossSumPrefixJZero<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, iEnd: nat)
    requires iEnd <= |x|
    ensures CrossSumPrefixJ(x, y, k, iEnd, 0) == 0.0
  {}

  lemma CrossSumByYPrefixIZero<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, jEnd: nat)
    requires jEnd <= |y|
    ensures CrossSumByYPrefixI(x, y, k, 0, jEnd) == 0.0
  {}

  lemma RowSumSplitConcat<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, j: nat, t: nat)
    requires j < |y|
    requires t <= |y|
    requires forall a, b :: k(a, b) == k(b, a)
    ensures RowSum(x + y, k, |x| + j, |x| + t) == RowSumOverX(x, y[j], k, |x|) + RowSum(y, k, j, t)
  {
    if t == 0 {
      RowSumPrefixX(x, y, k, j, |x|);
    } else {
      RowSumSplitConcat(x, y, k, j, t - 1);
    }
  }

  lemma RowSumPrefixX<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, j: nat, iEnd: nat)
    requires j < |y| && iEnd <= |x|
    requires forall a, b :: k(a, b) == k(b, a)
    ensures RowSum(x + y, k, |x| + j, iEnd) == RowSumOverX(x, y[j], k, iEnd)
  {
    if iEnd > 0 {
      RowSumPrefixX(x, y, k, j, iEnd - 1);
      assert (x + y)[|x| + j] == y[j];
      assert (x + y)[iEnd - 1] == x[iEnd - 1];
      assert k(y[j], x[iEnd - 1]) == k(x[iEnd - 1], y[j]);
    }
  }

  lemma LowerTriSumPrefixX<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, iEnd: nat)
    requires iEnd <= |x|
    ensures LowerTriSumPrefix(x + y, k, iEnd) == LowerTriSumPrefix(x, k, iEnd)
  {
    if iEnd > 0 {
      LowerTriSumPrefixX(x, y, k, iEnd - 1);
      RowSumPrefixSame(x, y, k, iEnd - 1, iEnd - 1);
    }
  }

  lemma RowSumPrefixSame<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, i: nat, jEnd: nat)
    requires i < |x| && jEnd <= |x|
    ensures RowSum(x + y, k, i, jEnd) == RowSum(x, k, i, jEnd)
  {
    if jEnd > 0 {
      RowSumPrefixSame(x, y, k, i, jEnd - 1);
    }
  }

  lemma LowerTriSumConcatPrefix<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, mEnd: nat)
    requires mEnd <= |y|
    requires forall a, b :: k(a, b) == k(b, a)
    ensures LowerTriSumPrefix(x + y, k, |x| + mEnd)
            == LowerTriSum(x, k) + LowerTriSumPrefix(y, k, mEnd) + CrossSumByYPrefixI(x, y, k, |x|, mEnd)
  {
    if mEnd == 0 {
      LowerTriSumPrefixX(x, y, k, |x|);
    } else {
      LowerTriSumConcatPrefix(x, y, k, mEnd - 1);
      RowSumSplitConcat(x, y, k, mEnd - 1, mEnd - 1);
    }
  }

  // Core Identity (Section 3, Eq. 1): K_ZZ == K_XX + K_YY + K_XY
  lemma PooledLowerTriDecomposition<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real)
    requires forall a, b :: k(a, b) == k(b, a)
    ensures LowerTriSum(x + y, k) == LowerTriSum(x, k) + LowerTriSum(y, k) + CrossSum(x, y, k)
  {
    LowerTriSumConcatPrefix(x, y, k, |y|);
    CrossSumSwapHelper(x, y, k, |x|, |y|);
    CrossSumPrefixEq(x, y, k, |x|);
  }

  lemma CrossSumPrefixEq<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real, iEnd: nat)
    requires iEnd <= |x|
    ensures CrossSumPrefixJ(x, y, k, iEnd, |y|) == CrossSumPrefix(x, y, k, iEnd)
  {
    if iEnd > 0 {
      CrossSumPrefixEq(x, y, k, iEnd - 1);
    }
  }

  function MmdSquaredDirect<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real): real
    requires |x| >= 2 && |y| >= 2
  {
    var n := |x| as real;
    var m := |y| as real;
    (2.0 / (n * (n - 1.0))) * LowerTriSum(x, k)
    + (2.0 / (m * (m - 1.0))) * LowerTriSum(y, k)
    - (2.0 / (n * m)) * CrossSum(x, y, k)
  }

  function MmdSquaredViaPooled<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real): real
    requires |x| >= 2 && |y| >= 2
  {
    var n := |x| as real;
    var m := |y| as real;
    var kxx := LowerTriSum(x, k);
    var kyy := LowerTriSum(y, k);
    var kzz := LowerTriSum(x + y, k);
    (2.0 / (n * (n - 1.0))) * kxx
    + (2.0 / (m * (m - 1.0))) * kyy
    - (2.0 / (n * m)) * (kzz - kxx - kyy)
  }

  lemma MmdPooledFormulaExact<T>(x: seq<T>, y: seq<T>, k: (T, T) -> real)
    requires |x| >= 2 && |y| >= 2
    requires forall a, b :: k(a, b) == k(b, a)
    ensures MmdSquaredViaPooled(x, y, k) == MmdSquaredDirect(x, y, k)
  {
    PooledLowerTriDecomposition(x, y, k);
  }

  // ============================================================================
  // 3. Adjacent-Swap Permutation Invariance of K_ZZ (Appendix E.3)
  // ============================================================================

  function SwapAdj<T>(z: seq<T>, p: nat): seq<T>
    requires p + 1 < |z|
  {
    z[p := z[p + 1]][p + 1 := z[p]]
  }

  lemma RowSumSamePrefix<T>(z1: seq<T>, z2: seq<T>, k: (T, T) -> real, i: nat, jEnd: nat)
    requires |z1| == |z2| && i < |z1| && jEnd <= |z1|
    requires z1[i] == z2[i]
    requires forall j :: 0 <= j < jEnd ==> z1[j] == z2[j]
    ensures RowSum(z1, k, i, jEnd) == RowSum(z2, k, i, jEnd)
  {
    if jEnd > 0 {
      RowSumSamePrefix(z1, z2, k, i, jEnd - 1);
    }
  }

  lemma RowSumSwapAdjAfter<T>(z: seq<T>, k: (T, T) -> real, p: nat, i: nat, jEnd: nat)
    requires p + 1 < |z| && p + 1 < i < |z| && p + 2 <= jEnd <= |z|
    ensures RowSum(SwapAdj(z, p), k, i, jEnd) == RowSum(z, k, i, jEnd)
  {
    var s := SwapAdj(z, p);
    if jEnd == p + 2 {
      RowSumSamePrefix(s, z, k, i, p);
      assert s[p] == z[p + 1] && s[p + 1] == z[p] && s[i] == z[i];
    } else {
      RowSumSwapAdjAfter(z, k, p, i, jEnd - 1);
    }
  }

  lemma LowerTriSumPrefixSameBefore<T>(z1: seq<T>, z2: seq<T>, k: (T, T) -> real, iEnd: nat)
    requires |z1| == |z2| && iEnd <= |z1|
    requires forall idx :: 0 <= idx < iEnd ==> z1[idx] == z2[idx]
    ensures LowerTriSumPrefix(z1, k, iEnd) == LowerTriSumPrefix(z2, k, iEnd)
  {
    if iEnd > 0 {
      LowerTriSumPrefixSameBefore(z1, z2, k, iEnd - 1);
      RowSumSamePrefix(z1, z2, k, iEnd - 1, iEnd - 1);
    }
  }

  lemma LowerTriSumSwapAdjPrefix<T>(z: seq<T>, k: (T, T) -> real, p: nat, iEnd: nat)
    requires p + 1 < |z| && p + 2 <= iEnd <= |z|
    requires forall a, b :: k(a, b) == k(b, a)
    ensures LowerTriSumPrefix(SwapAdj(z, p), k, iEnd) == LowerTriSumPrefix(z, k, iEnd)
  {
    var s := SwapAdj(z, p);
    if iEnd == p + 2 {
      LowerTriSumPrefixSameBefore(s, z, k, p);
      // s[p] == z[p+1], s[p+1] == z[p]
      RowSumEqualTarget(s, z, k, p, p + 1, p);
      RowSumEqualTarget(s, z, k, p + 1, p, p);
      assert k(s[p + 1], s[p]) == k(z[p], z[p + 1]) == k(z[p + 1], z[p]);
    } else {
      LowerTriSumSwapAdjPrefix(z, k, p, iEnd - 1);
      RowSumSwapAdjAfter(z, k, p, iEnd - 1, iEnd - 1);
    }
  }

  lemma RowSumEqualTarget<T>(z1: seq<T>, z2: seq<T>, k: (T, T) -> real, i1: nat, i2: nat, jEnd: nat)
    requires i1 < |z1| && i2 < |z2| && jEnd <= |z1| && jEnd <= |z2|
    requires z1[i1] == z2[i2]
    requires forall j :: 0 <= j < jEnd ==> z1[j] == z2[j]
    ensures RowSum(z1, k, i1, jEnd) == RowSum(z2, k, i2, jEnd)
  {
    if jEnd > 0 {
      RowSumEqualTarget(z1, z2, k, i1, i2, jEnd - 1);
    }
  }

  // Adjacent transposition invariance (generates the full symmetric group S_N)
  lemma LowerTriSumSwapAdjInvariant<T>(z: seq<T>, k: (T, T) -> real, p: nat)
    requires p + 1 < |z|
    requires forall a, b :: k(a, b) == k(b, a)
    ensures LowerTriSum(SwapAdj(z, p), k) == LowerTriSum(z, k)
  {
    LowerTriSumSwapAdjPrefix(z, k, p, |z|);
  }

  // ============================================================================
  // 4. Auxiliary Rank Flip & Disjoint Orthant Partition (Appendix E.3)
  // ============================================================================

  // Auxiliary rank rho and query bound b convert suffix (r_j > r_i) into prefix (rho_j <= b_i)
  lemma AuxiliaryRankFlipExact(n: nat, r_i: nat, r_j: nat)
    requires 1 <= r_i <= n && 1 <= r_j <= n
    ensures (n - r_j + 1 <= n - r_i) <==> (r_j > r_i)
  {}

  lemma RankPreservesOrder(z_i: real, z_j: real, r_i: nat, r_j: nat, n: nat)
    requires 1 <= r_i <= n && 1 <= r_j <= n
    requires (r_j <= r_i) <==> (z_j <= z_i)
    ensures (r_j <= r_i) <==> (z_j <= z_i)
    ensures (n - r_j + 1 <= n - r_i) <==> (z_j > z_i)
  {
    AuxiliaryRankFlipExact(n, r_i, r_j);
  }

  // ============================================================================
  // 5. 1D Fenwick Tree (Binary Indexed Tree) Exactness (Appendix E.4)
  // ============================================================================

  function Lowbit(t: nat): nat
    requires t >= 1
    decreases t
  {
    if t % 2 == 1 then 1 else 2 * Lowbit(t / 2)
  }

  lemma LowbitBounds(t: nat)
    requires t >= 1
    ensures 1 <= Lowbit(t) <= t
    decreases t
  {
    if t % 2 == 0 {
      LowbitBounds(t / 2);
    }
  }

  // Fenwick block I(q) = {q - Lowbit(q) + 1 .. q}
  predicate InBlock(a: nat, q: nat)
    requires q >= 1
  {
    q - Lowbit(q) + 1 <= a <= q
  }

  // Sum of logical array `arr[1..=n]` (1-indexed via seq of length n+1, index 0 unused)
  function RangeSum(arr: seq<real>, lo: nat, hi: nat): real
    requires 1 <= lo && hi < |arr|
    decreases if hi >= lo then hi - lo + 1 else 0
  {
    if hi < lo then 0.0
    else RangeSum(arr, lo, hi - 1) + arr[hi]
  }

  function PrefixSum(arr: seq<real>, hi: nat): real
    requires hi < |arr|
  {
    if hi == 0 then 0.0
    else RangeSum(arr, 1, hi)
  }

  lemma RangeSumSplit(arr: seq<real>, lo: nat, mid: nat, hi: nat)
    requires 1 <= lo <= mid + 1 && mid <= hi < |arr|
    ensures RangeSum(arr, lo, hi) == RangeSum(arr, lo, mid) + RangeSum(arr, mid + 1, hi)
    decreases hi - mid
  {
    if hi > mid {
      RangeSumSplit(arr, lo, mid, hi - 1);
    }
  }

  // Representation invariant for 1-indexed Fenwick tree `bit` of size n
  predicate ValidFenwick(bit: seq<real>, logical: seq<real>, n: nat) {
    |bit| == n + 1 &&
    |logical| == n + 1 &&
    forall q :: 1 <= q <= n ==>
      (LowbitBounds(q); bit[q] == RangeSum(logical, q - Lowbit(q) + 1, q))
  }

  // Exact Query: sums bit[q] along q -> q - Lowbit(q) -> ... -> 0
  function FenwickQuery(bit: seq<real>, a: nat): real
    requires a < |bit|
    decreases a
  {
    if a == 0 then 0.0
    else (LowbitBounds(a); bit[a] + FenwickQuery(bit, a - Lowbit(a)))
  }

  // Theorem: FenwickQuery(bit, a) == PrefixSum(logical, a)
  lemma FenwickQueryExact(bit: seq<real>, logical: seq<real>, n: nat, a: nat)
    requires ValidFenwick(bit, logical, n)
    requires a <= n
    ensures FenwickQuery(bit, a) == PrefixSum(logical, a)
    decreases a
  {
    if a > 0 {
      LowbitBounds(a);
      var prev := a - Lowbit(a);
      FenwickQueryExact(bit, logical, n, prev);
      assert bit[a] == RangeSum(logical, prev + 1, a);
      if prev == 0 {
        assert PrefixSum(logical, 0) == 0.0;
      } else {
        RangeSumSplit(logical, 1, prev, a);
      }
    }
  }

  // Exact Update: increments bit[q] along q -> q + Lowbit(q) <= n
  // First prove RangeSum change under point update
  lemma RangeSumPointUpdate(arr: seq<real>, p: nat, v: real, lo: nat, hi: nat)
    requires 1 <= lo && hi < |arr| && 1 <= p < |arr|
    ensures RangeSum(arr[p := arr[p] + v], lo, hi)
            == RangeSum(arr, lo, hi) + (if lo <= p <= hi then v else 0.0)
    decreases if hi >= lo then hi - lo + 1 else 0
  {
    if hi >= lo {
      RangeSumPointUpdate(arr, p, v, lo, hi - 1);
    }
  }

  // Characterize when a point p lies in I(q) vs UpdatePath(n, p):
  // Any q >= 1 with p in I(q) is reached by starting at p and stepping q -> q + Lowbit(q).
  lemma InBlockMeansZeroTail(p: nat, q: nat)
    requires 1 <= p <= q
    ensures InBlock(p, q) <==> (q - Lowbit(q) < p <= q)
  {}

  // Step lemma: if p < q and InBlock(p, q), then either p + Lowbit(p) == q or InBlock(p + Lowbit(p), q).
  // Even stronger: p + Lowbit(p) <= q and InBlock(p + Lowbit(p), q) ALWAYS holds when p < q and InBlock(p, q)!
  lemma UpdatePathHitsAllCoveringBlocks(p: nat, q: nat)
    requires 1 <= p < q
    requires InBlock(p, q)
    ensures p + Lowbit(p) <= q && InBlock(p + Lowbit(p), q)
    decreases p
  {
    LowbitBounds(p);
    LowbitBounds(q);
    if p % 2 == 1 {
      // p is odd, Lowbit(p) == 1. Since p < q and InBlock(p, q), q >= p + 1.
      // Also q - Lowbit(q) < p < p + 1 <= q, so InBlock(p + 1, q)!
      assert Lowbit(p) == 1;
      assert p + 1 <= q;
    } else {
      // p is even. Could q be odd? If q is odd, Lowbit(q) == 1, so I(q) = {q}, contradicting p < q.
      assert q % 2 == 0;
      UpdatePathHitsAllCoveringBlocks(p / 2, q / 2);
    }
  }

  // Exact clean characterization of skipping non-covering blocks:
  // If 1 <= p < q and !InBlock(p, q), then either p + Lowbit(p) > q OR (p + Lowbit(p) < q && !InBlock(p + Lowbit(p), q)).
  lemma UpdatePathNeverHitsNonCovering(p: nat, q: nat)
    requires 1 <= p < q && !InBlock(p, q)
    ensures p + Lowbit(p) > q || (p + Lowbit(p) < q && !InBlock(p + Lowbit(p), q))
    decreases p
  {
    LowbitBounds(p);
    LowbitBounds(q);
    if p % 2 == 1 {
      assert (q - Lowbit(q)) % 2 == 0;
      assert p + 1 <= q - Lowbit(q);
    } else if q % 2 == 1 {
      // q is odd => Lowbit(q) == 1. p is even, p <= q - 1.
      // If p + Lowbit(p) <= q, since p + Lowbit(p) is even and q is odd, p + Lowbit(p) <= q - 1 = q - Lowbit(q)!
      assert Lowbit(q) == 1;
      assert (p + Lowbit(p)) % 2 == 0;
      if p + Lowbit(p) <= q {
        assert p + Lowbit(p) <= q - 1;
      }
    } else {
      UpdatePathNeverHitsNonCovering(p / 2, q / 2);
    }
  }

  // Executable-style functional Fenwick Update
  function FenwickUpdateRec(bit: seq<real>, n: nat, q: nat, v: real): seq<real>
    requires |bit| == n + 1 && q >= 1
    ensures |FenwickUpdateRec(bit, n, q, v)| == n + 1
    decreases if q <= n then n - q + 1 else 0
  {
    if q > n then bit
    else
      (LowbitBounds(q);
       FenwickUpdateRec(bit[q := bit[q] + v], n, q + Lowbit(q), v))
  }

  lemma FenwickUpdateRecEffect(bit: seq<real>, n: nat, start: nat, v: real, idx: nat)
    requires |bit| == n + 1 && 1 <= start && 1 <= idx <= n
    ensures FenwickUpdateRec(bit, n, start, v)[idx]
            == bit[idx] + (if start <= idx && InBlock(start, idx) then v else 0.0)
    decreases if start <= n then n - start + 1 else 0
  {
    if start > n {
      // Nothing modified, and start > n >= idx so start <= idx is false
    } else {
      LowbitBounds(start);
      var next := start + Lowbit(start);
      var bit1 := bit[start := bit[start] + v];
      FenwickUpdateRecEffect(bit1, n, next, v, idx);
      if idx == start {
        // start in I(start), and next > start so next <= idx is false
        assert InBlock(start, start);
      } else if idx < start {
        // Neither start nor next hits idx
      } else {
        // start < idx
        if InBlock(start, idx) {
          UpdatePathHitsAllCoveringBlocks(start, idx);
          assert next <= idx && InBlock(next, idx);
        } else {
          UpdatePathNeverHitsNonCovering(start, idx);
          assert !(next <= idx && InBlock(next, idx));
        }
      }
    }
  }

  // Theorem: FenwickUpdate preserves ValidFenwick invariant!
  lemma FenwickUpdatePreservesInvariant(bit: seq<real>, logical: seq<real>, n: nat, p: nat, v: real)
    requires ValidFenwick(bit, logical, n)
    requires 1 <= p <= n
    ensures ValidFenwick(FenwickUpdateRec(bit, n, p, v), logical[p := logical[p] + v], n)
  {
    var bit' := FenwickUpdateRec(bit, n, p, v);
    var log' := logical[p := logical[p] + v];
    forall q | 1 <= q <= n
      ensures (LowbitBounds(q); bit'[q] == RangeSum(log', q - Lowbit(q) + 1, q))
    {
      LowbitBounds(q);
      FenwickUpdateRecEffect(bit, n, p, v, q);
      RangeSumPointUpdate(logical, p, v, q - Lowbit(q) + 1, q);
    }
  }

  // ============================================================================
  // 6. Sorted 1D Sweep Equivalence (Algorithm 2, d = 1)
  // ============================================================================

  function PrefixG(z: seq<real>, gMinus: real -> real, count: nat): real
    requires count <= |z|
  {
    if count == 0 then 0.0
    else PrefixG(z, gMinus, count - 1) + gMinus(z[count - 1])
  }

  function Sweep1DPrefix(z: seq<real>, fMinus: real -> real, gMinus: real -> real, iEnd: nat): real
    requires iEnd <= |z|
  {
    if iEnd == 0 then 0.0
    else Sweep1DPrefix(z, fMinus, gMinus, iEnd - 1) + fMinus(z[iEnd - 1]) * PrefixG(z, gMinus, iEnd - 1)
  }

  lemma RowSumEqualsFactorized1D(
    z: seq<real>,
    k: (real, real) -> real,
    fMinus: real -> real,
    gMinus: real -> real,
    i: nat,
    jEnd: nat
  )
    requires i < |z| && jEnd <= i
    requires forall a, b :: 0 <= a <= b < |z| ==> z[a] <= z[b]
    requires forall x, y :: y <= x ==> k(x, y) == fMinus(x) * gMinus(y)
    ensures RowSum(z, k, i, jEnd) == fMinus(z[i]) * PrefixG(z, gMinus, jEnd)
  {
    if jEnd > 0 {
      RowSumEqualsFactorized1D(z, k, fMinus, gMinus, i, jEnd - 1);
      assert z[jEnd - 1] <= z[i];
      assert k(z[i], z[jEnd - 1]) == fMinus(z[i]) * gMinus(z[jEnd - 1]);
    }
  }

  // Theorem: O(N) sorted 1D sweep equals exact O(N^2) lower-triangular kernel sum
  lemma Sweep1DExactEquivalence(
    z: seq<real>,
    k: (real, real) -> real,
    fMinus: real -> real,
    gMinus: real -> real
  )
    requires forall a, b :: 0 <= a <= b < |z| ==> z[a] <= z[b]
    requires forall x, y :: y <= x ==> k(x, y) == fMinus(x) * gMinus(y)
    ensures Sweep1DPrefix(z, fMinus, gMinus, |z|) == LowerTriSum(z, k)
  {
    Sweep1DExactPrefix(z, k, fMinus, gMinus, |z|);
  }

  lemma Sweep1DExactPrefix(
    z: seq<real>,
    k: (real, real) -> real,
    fMinus: real -> real,
    gMinus: real -> real,
    iEnd: nat
  )
    requires iEnd <= |z|
    requires forall a, b :: 0 <= a <= b < |z| ==> z[a] <= z[b]
    requires forall x, y :: y <= x ==> k(x, y) == fMinus(x) * gMinus(y)
    ensures Sweep1DPrefix(z, fMinus, gMinus, iEnd) == LowerTriSumPrefix(z, k, iEnd)
  {
    if iEnd == 0 {
      assert Sweep1DPrefix(z, fMinus, gMinus, 0) == 0.0;
      assert LowerTriSumPrefix(z, k, 0) == 0.0;
    } else {
      Sweep1DExactPrefix(z, k, fMinus, gMinus, iEnd - 1);
      RowSumEqualsFactorized1D(z, k, fMinus, gMinus, iEnd - 1, iEnd - 1);
    }
  }

  // ============================================================================
  // 7. Theorem 1 (AOS Product Kernel Approximation Bound, Section 3.4)
  // ============================================================================

  function ProdSeq(a: seq<real>, len: nat): real
    requires len <= |a|
  {
    if len == 0 then 1.0 else ProdSeq(a, len - 1) * a[len - 1]
  }

  lemma AbsZero()
    ensures Abs(0.0) == 0.0
  {
    reveal Abs();
  }

  lemma AbsOne()
    ensures Abs(1.0) == 1.0
  {
    reveal Abs();
  }

  lemma ProdSeqBound(a: seq<real>, bound: real, len: nat)
    requires len <= |a|
    requires bound >= 0.0
    requires forall i :: 0 <= i < len ==> Abs(a[i]) <= bound
    ensures Abs(ProdSeq(a, len)) <= PowReal(bound, len)
  {
    if len == 0 {
      AbsOne();
    } else {
      ProdSeqBound(a, bound, len - 1);
      assert ProdSeq(a, len) == ProdSeq(a, len - 1) * a[len - 1];
      assert PowReal(bound, len) == PowReal(bound, len - 1) * bound;
      AbsMulBound(
        ProdSeq(a, len - 1), a[len - 1],
        PowReal(bound, len - 1), bound,
        ProdSeq(a, len), PowReal(bound, len)
      );
    }
  }

  // Theorem 1 (arXiv:2612.05470):
  // |Prod_{i=1}^d k_i - Prod_{i=1}^d ktilde_i| <= d * (U + delta0)^(d-1) * deltaMax
  lemma Theorem1_ProductAosErrorBound(
    k: seq<real>,
    ktilde: seq<real>,
    U: real,
    delta0: real,
    deltaMax: real,
    d: nat
  )
    requires d <= |k| && d <= |ktilde|
    requires U >= 0.0 && 0.0 <= deltaMax <= delta0
    requires forall i :: 0 <= i < d ==> Abs(k[i]) <= U
    requires forall i :: 0 <= i < d ==> Abs(k[i] - ktilde[i]) <= deltaMax
    ensures Abs(ProdSeq(k, d) - ProdSeq(ktilde, d))
            <= (d as real) * (if d == 0 then 0.0 else PowReal(U + delta0, d - 1)) * deltaMax
  {
    if d == 0 {
      AbsZero();
    } else if d == 1 {
      assert ProdSeq(k, 1) == k[0];
      assert ProdSeq(ktilde, 1) == ktilde[0];
      assert PowReal(U + delta0, 0) == 1.0;
      assert (1 as real) * PowReal(U + delta0, 0) * deltaMax == deltaMax;
    } else {
      Theorem1_ProductAosErrorBound(k, ktilde, U, delta0, deltaMax, d - 1);
      forall i | 0 <= i < d - 1
        ensures Abs(ktilde[i]) <= U + delta0
      {
        assert ktilde[i] == k[i] + (-(k[i] - ktilde[i]));
        AbsTriangle(k[i], -(k[i] - ktilde[i]));
        AbsNeg(k[i] - ktilde[i]);
      }
      ProdSeqBound(ktilde, U + delta0, d - 1);
      var bnd := U + delta0;
      var prevPow := PowReal(bnd, d - 2);
      var curPow := PowReal(bnd, d - 1);
      var dm1 := (d - 1) as real;
      assert curPow == bnd * prevPow;
      assert Abs(k[d - 1]) <= bnd;
      assert Abs(k[d - 1] - ktilde[d - 1]) <= deltaMax;
      assert ProdSeq(k, d) == ProdSeq(k, d - 1) * k[d - 1];
      assert ProdSeq(ktilde, d) == ProdSeq(ktilde, d - 1) * ktilde[d - 1];
      CombineProdDiff(
        ProdSeq(k, d - 1), ProdSeq(ktilde, d - 1), k[d - 1], ktilde[d - 1],
        ProdSeq(k, d) - ProdSeq(ktilde, d),
        dm1 * prevPow * deltaMax, bnd, curPow, deltaMax
      );
      PolyCoeffCombine(dm1, prevPow, bnd, deltaMax);
      assert dm1 + 1.0 == d as real;
      assert Abs(ProdSeq(k, d) - ProdSeq(ktilde, d)) <= (dm1 * prevPow * deltaMax) * bnd + curPow * deltaMax;
      assert (dm1 * prevPow * deltaMax) * bnd + curPow * deltaMax == (d as real) * curPow * deltaMax;
    }
  }

  // ============================================================================
  // 8. Lemma 1 (Approximated MMD Statistic 4*delta Bound & 8*delta Test Sandwich)
  // ============================================================================

  lemma RowSumDiffBound<T>(
    z: seq<T>,
    k: (T, T) -> real,
    ktilde: (T, T) -> real,
    delta: real,
    i: nat,
    jEnd: nat
  )
    requires i < |z| && jEnd <= |z| && delta >= 0.0
    requires forall a, b :: Abs(k(a, b) - ktilde(a, b)) <= delta
    ensures Abs(RowSum(z, k, i, jEnd) - RowSum(z, ktilde, i, jEnd)) <= (jEnd as real) * delta
  {
    if jEnd == 0 {
      AbsZero();
    } else {
      RowSumDiffBound(z, k, ktilde, delta, i, jEnd - 1);
      AbsTriangle(
        RowSum(z, k, i, jEnd - 1) - RowSum(z, ktilde, i, jEnd - 1),
        k(z[i], z[jEnd - 1]) - ktilde(z[i], z[jEnd - 1])
      );
      assert ((jEnd - 1) as real) * delta + delta == (jEnd as real) * delta;
    }
  }

  lemma AddBoundStep(d1: real, d2: real, a: real, b: real, c: real, delta: real)
    requires Abs(d1) <= a * delta
    requires Abs(d2) <= b * delta
    requires a + b == c
    ensures Abs(d1 + d2) <= c * delta
  {
    AbsTriangle(d1, d2);
    DistRight(a, b, delta);
  }

  lemma LowerTriSumDiffBound<T>(
    z: seq<T>,
    k: (T, T) -> real,
    ktilde: (T, T) -> real,
    delta: real,
    iEnd: nat
  )
    requires iEnd <= |z| && delta >= 0.0
    requires forall a, b :: Abs(k(a, b) - ktilde(a, b)) <= delta
    ensures Abs(LowerTriSumPrefix(z, k, iEnd) - LowerTriSumPrefix(z, ktilde, iEnd))
            <= (((iEnd as real) * ((iEnd as real) - 1.0)) / 2.0) * delta
  {
    if iEnd == 0 {
      AbsZero();
    } else if iEnd == 1 {
      assert LowerTriSumPrefix(z, k, 1) == 0.0;
      assert LowerTriSumPrefix(z, ktilde, 1) == 0.0;
      AbsZero();
    } else {
      LowerTriSumDiffBound(z, k, ktilde, delta, iEnd - 1);
      RowSumDiffBound(z, k, ktilde, delta, iEnd - 1, iEnd - 1);
      var d1 := LowerTriSumPrefix(z, k, iEnd - 1) - LowerTriSumPrefix(z, ktilde, iEnd - 1);
      var d2 := RowSum(z, k, iEnd - 1, iEnd - 1) - RowSum(z, ktilde, iEnd - 1, iEnd - 1);
      var r := iEnd as real;
      var rm1 := (iEnd - 1) as real;
      assert rm1 == r - 1.0;
      AddBoundStep(d1, d2, (rm1 * (rm1 - 1.0)) / 2.0, rm1, (r * (r - 1.0)) / 2.0, delta);
    }
  }

  lemma CrossRowSumDiffBound<T>(
    x: seq<T>,
    y: seq<T>,
    k: (T, T) -> real,
    ktilde: (T, T) -> real,
    delta: real,
    i: nat,
    jEnd: nat
  )
    requires i < |x| && jEnd <= |y| && delta >= 0.0
    requires forall a, b :: Abs(k(a, b) - ktilde(a, b)) <= delta
    ensures Abs(CrossRowSum(x, y, k, i, jEnd) - CrossRowSum(x, y, ktilde, i, jEnd)) <= (jEnd as real) * delta
  {
    if jEnd == 0 {
      AbsZero();
    } else {
      CrossRowSumDiffBound(x, y, k, ktilde, delta, i, jEnd - 1);
      AbsTriangle(
        CrossRowSum(x, y, k, i, jEnd - 1) - CrossRowSum(x, y, ktilde, i, jEnd - 1),
        k(x[i], y[jEnd - 1]) - ktilde(x[i], y[jEnd - 1])
      );
      assert ((jEnd - 1) as real) * delta + delta == (jEnd as real) * delta;
    }
  }

  lemma CrossSumDiffBound<T>(
    x: seq<T>,
    y: seq<T>,
    k: (T, T) -> real,
    ktilde: (T, T) -> real,
    delta: real,
    iEnd: nat
  )
    requires iEnd <= |x| && delta >= 0.0
    requires forall a, b :: Abs(k(a, b) - ktilde(a, b)) <= delta
    ensures Abs(CrossSumPrefix(x, y, k, iEnd) - CrossSumPrefix(x, y, ktilde, iEnd))
            <= ((iEnd as real) * (|y| as real)) * delta
  {
    if iEnd == 0 {
      AbsZero();
    } else {
      CrossSumDiffBound(x, y, k, ktilde, delta, iEnd - 1);
      CrossRowSumDiffBound(x, y, k, ktilde, delta, iEnd - 1, |y|);
      var d1 := CrossSumPrefix(x, y, k, iEnd - 1) - CrossSumPrefix(x, y, ktilde, iEnd - 1);
      var d2 := CrossRowSum(x, y, k, iEnd - 1, |y|) - CrossRowSum(x, y, ktilde, iEnd - 1, |y|);
      var ri := (iEnd - 1) as real;
      var ry := |y| as real;
      AddBoundStep(d1, d2, ri * ry, ry, (iEnd as real) * ry, delta);
    }
  }

  // Exact 4*delta uniform perturbation bound on unbiased MMD^2
  lemma Lemma1_MmdStatistic4DeltaBound<T>(
    x: seq<T>,
    y: seq<T>,
    k: (T, T) -> real,
    ktilde: (T, T) -> real,
    delta: real
  )
    requires |x| >= 2 && |y| >= 2 && delta >= 0.0
    requires forall a, b :: Abs(k(a, b) - ktilde(a, b)) <= delta
    ensures Abs(MmdSquaredDirect(x, y, k) - MmdSquaredDirect(x, y, ktilde)) <= 4.0 * delta
  {
    var n := |x| as real;
    var m := |y| as real;
    var nn1 := n * (n - 1.0);
    var mm1 := m * (m - 1.0);
    var nm := n * m;

    LowerTriSumDiffBound(x, k, ktilde, delta, |x|);
    LowerTriSumDiffBound(y, k, ktilde, delta, |y|);
    CrossSumDiffBound(x, y, k, ktilde, delta, |x|);

    var dxx := LowerTriSum(x, k) - LowerTriSum(x, ktilde);
    var dyy := LowerTriSum(y, k) - LowerTriSum(y, ktilde);
    var dxy := CrossSum(x, y, k) - CrossSum(x, y, ktilde);
    assert MmdSquaredDirect(x, y, k) - MmdSquaredDirect(x, y, ktilde)
           == (2.0 / nn1) * dxx + (2.0 / mm1) * dyy - (2.0 / nm) * dxy;
    Mmd4DeltaAlgebraicStep(dxx, dyy, dxy, nn1, mm1, nm, delta);
  }

  // Exact 8*delta permutation-test decision sandwich (Lemma 1 of arXiv:2612.05470):
  // Given |T_k - T_ktilde| <= 4*delta and |q_k - q_ktilde| <= 4*delta (from L_inf order-stat contraction),
  // T_k - 8*delta > q_k  ==>  T_ktilde > q_ktilde  ==>  T_k + 8*delta > q_k.
  lemma Lemma1_TestDecisionSandwich(
    tExact: real,
    tApprox: real,
    qExact: real,
    qApprox: real,
    delta: real
  )
    requires delta >= 0.0
    requires Abs(tExact - tApprox) <= 4.0 * delta
    requires Abs(qExact - qApprox) <= 4.0 * delta
    ensures (tExact - 8.0 * delta > qExact) ==> (tApprox > qApprox)
    ensures (tApprox > qApprox) ==> (tExact + 8.0 * delta > qExact)
  {
    reveal Abs();
  }

  // ============================================================================
  // 9. Exact Algebraic Separability of Matern nu=3/2 (p=1) and nu=5/2 (p=2)
  // ============================================================================

  // Matern nu=3/2: P_1(t) = 1 + t, where t = lam * |x - y|
  // For y <= x: 1 + lam*(x - y) = (1 + lam*x)*1 + (-lam)*(y)  [2 PS terms]
  // For y > x:  1 + lam*(y - x) = 1*(1 + lam*y) + (-lam*x)*(1) [2 PS terms]
  lemma Matern32AlgebraicSeparability(x: real, y: real, lam: real)
    ensures (y <= x) ==>
      (1.0 + lam * (x - y) == (1.0 + lam * x) * 1.0 + (-lam) * y)
    ensures (y > x) ==>
      (1.0 + lam * (y - x) == 1.0 * (1.0 + lam * y) + (-lam * x) * 1.0)
  {}

  // Matern nu=5/2: P_2(t) = 1 + t + t^2 / 3, where t = lam * |x - y|
  // 3 PS terms (ell = 0, 1, 2):
  lemma Matern52AlgebraicSeparability(x: real, y: real, lam: real)
    ensures (y <= x) ==>
      (var t := lam * (x - y);
       1.0 + t + (t * t) / 3.0
       == (1.0 + lam * x + (lam * lam * x * x) / 3.0) * 1.0
          + (-lam - (2.0 * lam * lam * x) / 3.0) * y
          + ((lam * lam) / 3.0) * (y * y))
    ensures (y > x) ==>
      (var t := lam * (y - x);
       1.0 + t + (t * t) / 3.0
       == 1.0 * (1.0 + lam * y + (lam * lam * y * y) / 3.0)
          + (-x) * (lam + (2.0 * lam * lam * y) / 3.0)
          + (x * x) * ((lam * lam) / 3.0))
  {}

  // ============================================================================
  // 10. Bit-Exact bv64 Lowbit & Higham IEEE-754 f64 Rounding Error Bounds
  // ============================================================================

  // Exact 64-bit two's-complement formula executed in Rust: `t & t.wrapping_neg()`
  function LowbitBv64(t: bv64): bv64 {
    t & (0 - t)
  }

  // Bit-exact 64-bit two's-complement properties of `t & (0 - t)` (executed in Rust as
  // `t & t.wrapping_neg()`) proved directly over all non-zero 64-bit bitvectors `bv64`:
  //   1. 1 <= LowbitBv64(t) <= t
  //   2. LowbitBv64(t) is an exact power of two: (lb & (lb - 1)) == 0
  //   3. Clearing it matches Kernighan's identity: (t - lb) == (t & (t - 1)) < t
  //   4. It is a set bit of t and the lowest set bit of t: (t & lb) == lb && (t & (lb - 1)) == 0
  lemma LowbitBv64ExactProperties(t: bv64)
    requires t != 0
    ensures 1 <= LowbitBv64(t) <= t
    ensures (LowbitBv64(t) & (LowbitBv64(t) - 1)) == 0
    ensures (t - LowbitBv64(t)) == (t & (t - 1))
    ensures (t - LowbitBv64(t)) < t
    ensures (t & LowbitBv64(t)) == LowbitBv64(t)
    ensures (t & (LowbitBv64(t) - 1)) == 0
  {}

  // Higham IEEE-754 binary64 standard rounding model (no overflow/underflow):
  //   fl(a + b) = (a + b) * (1 + eps), with |eps| <= u (u = 2^-53 for IEEE-754 f64).
  function FlAdd(a: real, b: real, eps: real): real {
    (a + b) * (1.0 + eps)
  }

  function ExactSum(xs: seq<real>, len: nat): real
    requires len <= |xs|
  {
    if len == 0 then 0.0 else ExactSum(xs, len - 1) + xs[len - 1]
  }

  function AbsSum(xs: seq<real>, len: nat): real
    requires len <= |xs|
  {
    if len == 0 then 0.0 else AbsSum(xs, len - 1) + Abs(xs[len - 1])
  }

  lemma AbsSumNonNeg(xs: seq<real>, len: nat)
    requires len <= |xs|
    ensures AbsSum(xs, len) >= 0.0
  {
    if len > 0 {
      AbsSumNonNeg(xs, len - 1);
      AbsNonNeg(xs[len - 1]);
    }
  }

  lemma ExactSumAbsBound(xs: seq<real>, len: nat)
    requires len <= |xs|
    ensures Abs(ExactSum(xs, len)) <= AbsSum(xs, len)
  {
    if len == 0 {
      AbsZero();
    } else {
      ExactSumAbsBound(xs, len - 1);
      AbsTriangle(ExactSum(xs, len - 1), xs[len - 1]);
    }
  }

  function RoundedSum(xs: seq<real>, eps: seq<real>, len: nat): real
    requires len <= |xs| && len <= |eps|
  {
    if len == 0 then 0.0
    else FlAdd(RoundedSum(xs, eps, len - 1), xs[len - 1], eps[len - 1])
  }

  lemma HighamStepHelper(
    sHat: real, sExact: real, x: real, e: real,
    prevAbsSum: real, absX: real, prevPow: real, u: real
  )
    requires u >= 0.0 && prevAbsSum >= 0.0 && absX == Abs(x) && prevPow >= 1.0
    requires Abs(e) <= u
    requires Abs(sHat - sExact) <= (prevPow - 1.0) * prevAbsSum
    requires Abs(sExact) <= prevAbsSum
    ensures Abs(FlAdd(sHat, x, e) - (sExact + x))
            <= ((1.0 + u) * prevPow - 1.0) * (prevAbsSum + absX)
  {
    var d := sHat - sExact;
    var sNew := sExact + x;
    var curAbsSum := prevAbsSum + absX;
    var t1 := d * (1.0 + e);
    var t2 := sNew * e;
    assert FlAdd(sHat, x, e) - sNew == t1 + t2;
    assert Abs(FlAdd(sHat, x, e) - sNew) == Abs(t1 + t2);
    AbsTriangle(t1, t2);

    // Bound |1 + e| <= 1 + u
    AbsOne();
    AbsTriangle(1.0, e);
    assert Abs(1.0 + e) <= 1.0 + u;

    // Bound |t1| <= (prevPow - 1) * prevAbsSum * (1 + u)
    var b1 := ((prevPow - 1.0) * prevAbsSum) * (1.0 + u);
    AbsMulBound(d, 1.0 + e, (prevPow - 1.0) * prevAbsSum, 1.0 + u, t1, b1);

    // Bound |sNew| <= prevAbsSum + absX == curAbsSum
    AbsTriangle(sExact, x);
    var b2 := curAbsSum * u;
    AbsMulBound(sNew, e, curAbsSum, u, t2, b2);

    // Since absX >= 0 and (prevPow - 1) * (1 + u) >= 0:
    // ((prevPow - 1) * prevAbsSum) * (1 + u) + curAbsSum * u
    // <= ((prevPow - 1) * curAbsSum) * (1 + u) + curAbsSum * u
    // == ((1 + u) * prevPow - 1) * curAbsSum
    AbsNonNeg(x);
    NonNegMul(prevPow - 1.0, 1.0 + u);
    NonNegMul((prevPow - 1.0) * (1.0 + u), absX);
    assert b1 + b2 <= ((1.0 + u) * prevPow - 1.0) * curAbsSum;
  }

  // Theorem (Higham IEEE-754 Recursive Summation Bound):
  // For any k floating-point additions with |eps[i]| <= u (e.g. u = 2^-53 for IEEE-754 f64):
  //   |fl_sum(xs) - exact_sum(xs)| <= ((1 + u)^k - 1) * sum(|xs[i]|).
  // For FenwickQuery on N points, k <= floor(log2(N)) + 1, yielding a logarithmic rounding bound!
  lemma HighamRecursiveSumErrorBound(xs: seq<real>, eps: seq<real>, u: real, len: nat)
    requires len <= |xs| && len <= |eps| && u >= 0.0
    requires forall i :: 0 <= i < len ==> Abs(eps[i]) <= u
    ensures Abs(RoundedSum(xs, eps, len) - ExactSum(xs, len))
            <= (PowReal(1.0 + u, len) - 1.0) * AbsSum(xs, len)
  {
    if len == 0 {
      AbsZero();
    } else {
      HighamRecursiveSumErrorBound(xs, eps, u, len - 1);
      AbsSumNonNeg(xs, len - 1);
      ExactSumAbsBound(xs, len - 1);
      PowRealAtLeastOne(1.0 + u, len - 1);
      HighamStepHelper(
        RoundedSum(xs, eps, len - 1),
        ExactSum(xs, len - 1),
        xs[len - 1],
        eps[len - 1],
        AbsSum(xs, len - 1),
        Abs(xs[len - 1]),
        PowReal(1.0 + u, len - 1),
        u
      );
    }
  }

  lemma PowRealAtLeastOne(base: real, exp: nat)
    requires base >= 1.0
    ensures PowReal(base, exp) >= 1.0
  {
    if exp > 0 {
      PowRealAtLeastOne(base, exp - 1);
      NonNegMul(base - 1.0, PowReal(base, exp - 1));
    }
  }
}
