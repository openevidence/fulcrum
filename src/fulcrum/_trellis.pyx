# cython: language_level=3, wraparound=False
"""Inner loops for the row stream, and for the trees of abundance. All buffers are supplied by the caller."""
import cython
from libc.math cimport frexp, ldexp
from libc.stdint cimport int16_t, int32_t, int64_t, uint8_t, uint64_t
from libc.string cimport memcpy


ctypedef fused Count:
    int32_t
    int64_t
    float
    double


ctypedef fused Index:
    int32_t
    int64_t


ctypedef fused Delta:
    int16_t
    int32_t
    int64_t


cdef inline uint64_t mixed(uint64_t z) noexcept nogil:
    z = (z ^ (z >> 30)) * <uint64_t>0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * <uint64_t>0x94D049BB133111EB
    return z ^ (z >> 31)


cpdef inline double uniform(uint64_t cell, uint64_t gene, uint64_t phase) noexcept nogil:
    return <double>((mixed(cell + gene) + phase) >> 11) * 1.1102230246251565e-16 + 5.551115123125783e-17


@cython.cdivision(True)
cpdef inline double quantile(double n, double u, double p, double first) noexcept nogil:
    """The short binomial recurrence in depth.kept, including its rounding order."""
    cdef double r = p
    cdef int k = 0
    if p > 0.5:
        r = 1.0 - p
        u = 1.0 - u
    if n == 1.0:
        k = u > 1.0 - r
    else:
        while u > first and k < n:
            u -= first
            k += 1
            first = first * (n - k + 1) / k * r / (1.0 - r)
    return n - k if p > 0.5 else k


def scan(const int64_t[::1] starts, const int64_t[::1] ends,
         const int64_t[::1] escape, const uint8_t[::1] code,
         const int16_t[::1] short_gap, const Index[::1] col,
         const Count[::1] val, const int32_t[::1] gap, const uint8_t[::1] number,
         const double[::1] keep, const int64_t[::1] row, const double[:, ::1] first,
         const uint64_t[::1] cells, const uint64_t[::1] genes, uint64_t phase,
         Py_ssize_t columns, Count[::1] result, Index[::1] idx, int64_t[::1] ptr,
         Count[::1] original, bint packed, bint moving, bint drop):
    """Visit requested rows in order. Keep large counts for the full NumPy law."""
    cdef Py_ssize_t t, i, j, pos = 0, loc = 0, n = 0, extra = 0, width = first.shape[1]
    cdef uint8_t symbol
    cdef double p = 1., u
    cdef Count x, y
    cdef uint64_t cell = 0
    cdef bint few = short_gap.shape[0] > 0
    with nogil:
        ptr[0] = 0
        for i in range(starts.shape[0]):
            j = -1
            if packed:
                pos = escape[i]
            if moving:
                p = keep[i]
                cell = cells[i]
                loc = row[i]
            for t in range(starts[i], ends[i]):
                if packed:
                    symbol = code[t]
                    if symbol:
                        j += gap[symbol]
                        x = number[symbol]
                    else:
                        j += short_gap[pos] if few else col[pos]
                        x = val[pos]
                        pos += 1
                else:
                    j = col[t]
                    x = val[t]
                if j < 0 or j >= columns:
                    raise ValueError("Column outside count matrix")
                y = x
                if p < 1.:
                    if 0 <= x <= width - 1 and x == <Py_ssize_t>x:
                        u = uniform(cell, genes[j], phase)
                        y = <Count>quantile(x, u, p, first[loc, <Py_ssize_t>x])
                    else:
                        extra += 1
                if not drop:
                    original[n] = x
                if not drop or y or not moving:
                    result[n] = y
                    idx[n] = <Index>j
                    n += 1
            ptr[i + 1] = n
    return n, extra


def encode(const int64_t[::1] ptr, const int32_t[::1] col, const Count[::1] count,
           uint8_t[::1] code, int64_t[::1] escape, uint64_t[::1] cells, uint64_t[::1] genes):
    """Pack a canonical block directly into its output, retaining both count hashes."""
    cdef Py_ssize_t i, j, t, k = 0, g, n
    cdef uint64_t z
    cdef Count x
    with nogil:
        escape[0] = 0
        for i in range(ptr.shape[0] - 1):
            j = -1
            z = 0
            for t in range(ptr[i], ptr[i + 1]):
                x = count[t]
                g = col[t] - j
                j = col[t]
                z += mixed(<uint64_t>x)
                if 1 <= x <= 8 and g > 0:
                    n = <Py_ssize_t>x
                    if x == n and g <= (1 << (8 - n)):
                        code[t] = <uint8_t>((2 * g - 1) << (n - 1))
                        continue
                code[t] = 0
                k += 1
            escape[i + 1] = k
            cells[i] = mixed(z)
            for t in range(ptr[i], ptr[i + 1]):
                genes[col[t]] += (<uint64_t>count[t]) * cells[i]
    return k


def exceptions(const int64_t[::1] ptr, const int32_t[::1] col, const Count[::1] count,
               const uint8_t[::1] code, Delta[::1] delta, Count[::1] values):
    """Copy each escape at the original count width, including 64-bit integers."""
    cdef Py_ssize_t i, t, k = 0, j
    with nogil:
        for i in range(ptr.shape[0] - 1):
            for t in range(ptr[i], ptr[i + 1]):
                if not code[t]:
                    j = col[t - 1] if t > ptr[i] else -1
                    delta[k] = <Delta>(col[t] - j)
                    values[k] = count[t]
                    k += 1
    return k


@cython.cdivision(True)
cdef inline double covariance(double a, double b) noexcept nogil:
    return a * a / max(a + b, 1.e-300)


def moments(const Count[::1] before, const Count[::1] after, const Index[::1] ids,
            const int64_t[::1] ptr, const float[::1] w,
            const double[:, ::1] h, const double[:, ::1] a1, const double[:, ::1] a2,
            const double[:, ::1] g, const double[:, ::1] b1, const double[:, ::1] b2,
            const double[::1] hp, const double[::1] ap1, const double[::1] ap2,
            const double[::1] hn, const double[::1] bn1, const double[::1] bn2,
            double[:, ::1] out, float[::1] change):
    """Two factorial terms for old/new and new/new, in the original CSR order."""
    cdef Py_ssize_t i, j, u, v, t, high = 0
    cdef double s1, s2, t1, t2, single, pair, n, first, second, common, same
    with nogil:
        for i in range(ptr.shape[0] - 1):
            first = second = common = same = 0.
            for t in range(ptr[i], ptr[i + 1]):
                n = after[t]
                if 0 <= before[t] <= h.shape[1] - 1 and before[t] == <Py_ssize_t>before[t]:
                    u = <Py_ssize_t>before[t]
                    v = <Py_ssize_t>after[t]
                    change[t] = <float>(g[i, v] - h[i, u])
                    if not v:
                        continue
                    s1, s2, t1, t2 = a1[i, u], a2[i, u], b1[i, v], b2[i, v]
                else:
                    j = high
                    high += 1
                    change[t] = <float>(hn[j] - hp[j])
                    if not n:
                        continue
                    s1, s2, t1, t2 = ap1[j], ap2[j], bn1[j], bn2[j]
                if w.shape[0]:
                    single = w[ids[t]] * n
                    if Count is float:
                        # g_h, n_h and their successive products are float32 in with_fewer.
                        single = <float>single
                        pair = <float>(single * <float>(n - 1.))
                        pair = <float>(pair / 2.)
                    else:
                        pair = single * (n - 1.) / 2.
                    first += single * s1 * t1
                    second += pair * s2 * t2
                    common += single * t1 * t1
                    same += pair * t2 * t2
            out[i, 0] = covariance(first, second)
            out[i, 1] = covariance(common, same)
    return high


def noise(const Count[::1] x, const Index[::1] ids, const int64_t[::1] ptr,
          const double[::1] weight, const double[:, ::1] one, const double[:, ::1] two,
          const double[::1] large1, const double[::1] large2,
          double[::1] row, double[:, ::1] columns):
    """First and second factorial parts, in the order of two sparse bincounts."""
    cdef Py_ssize_t i, j, t, n, high = 0
    cdef double a, b, c, d
    with nogil:
        for i in range(ptr.shape[0] - 1):
            a = b = 0.
            for t in range(ptr[i], ptr[i + 1]):
                j = ids[t]
                if 0 <= x[t] <= one.shape[1] - 1 and x[t] == <Py_ssize_t>x[t]:
                    n = <Py_ssize_t>x[t]
                    c = one[i, n]
                    d = two[i, n]
                else:
                    c = large1[high]
                    d = large2[high]
                    high += 1
                columns[0, j] += c
                columns[1, j] += d
                a += c * weight[j]
                b += d * weight[j]
            row[i] = covariance(a, b)
    return high


ctypedef fused Real:
    float
    double


cdef inline double scaled(double x, double power) noexcept nogil:
    """ldexp(x, power), guarded against NaN and 32-bit int overflow for extreme evidence."""
    cdef uint64_t bits
    cdef double two
    if not (power <= 1023.):
        return x * power
    if power < -2100.:
        return 0.0 * x
    if power < -1022.:
        return ldexp(x, <int>power)
    bits = <uint64_t>(1023 + <int64_t>power) << 52
    memcpy(&two, &bits, 8)
    return x * two


cdef inline double split(double x, double *power) noexcept nogil:
    """frexp(x) of a positive number; its exponent is added to power (guarded for subnormals/Inf/NaN)."""
    cdef uint64_t bits, exp_bits
    cdef int more
    memcpy(&bits, &x, 8)
    exp_bits = (bits >> 52) & <uint64_t>0x7FF
    if exp_bits == 0x7FF:
        return x
    if exp_bits == 0 or (bits >> 63):
        x = frexp(x, &more)
        power[0] += more
        return x
    power[0] += <double>(<int64_t>exp_bits - 1022)
    bits = (bits & <uint64_t>0x000FFFFFFFFFFFFF) | (<uint64_t>1022 << 52)
    memcpy(&x, &bits, 8)
    return x


@cython.cdivision(True)
def chances(const double[:, ::1] grew, const double[:, ::1] power, const double[::1] alone, const double[::1] go,
            const int64_t[::1] left, const int64_t[::1] right, const int64_t[::1] up, double[:, ::1] room, Real[:, ::1] stays, Real[:, ::1] moves):
    """abundance.Forest.chances in the same order of operations: nodes by height and the roots last, as many draws at a time as fit in a quarter of the width of room."""
    cdef Py_ssize_t V = grew.shape[0], R = room.shape[0], S = grew.shape[1], wide = room.shape[1] // 4, first = 0, n, v, s
    if (
        R < V
        or power.shape[0] < V or power.shape[1] < S
        or alone.shape[0] < V or go.shape[0] < V
        or left.shape[0] < V or right.shape[0] < V or up.shape[0] < V
        or stays.shape[0] < V or stays.shape[1] < S
        or moves.shape[0] < V or moves.shape[1] < S
        or (V > 0 and S > 0 and wide < 1)
    ):
        raise ValueError("Invalid buffer dimensions for chances()")
    if V == 0 or S == 0:
        return
    for v in range(V):
        if left[v] < 0 or left[v] >= R or right[v] < 0 or right[v] >= R or up[v] < 0 or up[v] >= R:
            raise IndexError("Tree node index out of bounds in chances()")
    cdef double here, over, both, top, p, r
    cdef const double *g
    cdef const double *e
    cdef Real *y
    cdef Real *z
    cdef double *own
    cdef double *a
    cdef double *b
    cdef double *k
    cdef double *x
    cdef double *above
    with nogil:
        while first < S:
            n = min(wide, S - first)
            for v in range(V):
                own, a, b, p, r = &room[v, 0], &room[left[v], 0], &room[right[v], 0], alone[v], go[v]
                k, x, g, e = own + wide, own + 2 * wide, &grew[v, first], &power[v, first]
                for s in range(n):
                    x[s] = scaled(1., -e[s]) + g[s]
                if r == 0.:
                    for s in range(n):
                        own[s] = p * x[s]
                        k[s] = e[s]
                else:
                    for s in range(n):
                        both = a[wide + s] + b[wide + s]
                        top = both if both > e[s] else e[s]
                        k[s] = top
                        own[s] = split(scaled(p * x[s], e[s] - top) + scaled(a[s] * b[s] * r, both - top), &k[s])
            for v in range(V, R):
                for s in range(n):
                    room[v, 3 * wide + s] = 1.
            for v in range(V - 1, -1, -1):
                own, above, p = &room[v, 0], &room[up[v], 3 * wide], alone[v]
                k, x, g, e, y, z = own + wide, own + 2 * wide, &grew[v, first], &power[v, first], &stays[v, first], &moves[v, first]
                for s in range(n):
                    here = scaled(p * x[s] / own[s], e[s] - k[s])
                    over = above[s]
                    own[3 * wide + s] = over * (1. - here)
                    here = here * over / x[s]
                    y[s] = <Real>scaled(here, -e[s])
                    z[s] = <Real>(here * g[s])
            first += wide


def accumulate(const int64_t[::1] starts, const int64_t[::1] ends,
               const int64_t[::1] escape, const uint8_t[::1] code,
               const int16_t[::1] short_gap, const Index[::1] col,
               const Count[::1] val, const int32_t[::1] gap, const uint8_t[::1] number,
               const double[::1] keep, const int64_t[::1] row, const double[:, ::1] first,
               const uint64_t[::1] cells, const uint64_t[::1] genes, uint64_t phase,
               const int64_t[::1] donors, const double[::1] depths,
               Py_ssize_t columns, Real[:, ::1] C,
               double[::1] total_g, double[::1] cross, double[::1] square,
               int64_t[::1] extra_row, int64_t[::1] extra_col, double[::1] extra_val,
               bint packed, bint moving):
    """Stream rows directly into leaf donor-by-gene table C and gene moments without temporary CSR/COO buffers."""
    cdef Py_ssize_t n_rows = starts.shape[0], n_donors = C.shape[0], width = first.shape[1]
    cdef Py_ssize_t cap = extra_row.shape[0], code_len = code.shape[0], raw_len
    cdef Py_ssize_t esc_len = 0, t, i, j, d, pos = 0, loc = 0, extra = 0
    cdef uint8_t symbol
    cdef double p = 1., u, dep, yd
    cdef Count x, y
    cdef uint64_t cell = 0
    cdef bint few = short_gap.shape[0] > 0

    if (
        columns < 0
        or ends.shape[0] < n_rows
        or donors.shape[0] < n_rows
        or depths.shape[0] < n_rows
        or C.shape[1] < columns
        or total_g.shape[0] < columns
        or cross.shape[0] < columns
        or square.shape[0] < columns
    ):
        raise ValueError("Invalid buffer dimensions for accumulate()")
    if packed:
        if escape.shape[0] < n_rows or gap.shape[0] < 256 or number.shape[0] < 256:
            raise ValueError("Invalid packed buffer dimensions for accumulate()")
        esc_len = short_gap.shape[0] if few else col.shape[0]
        if val.shape[0] < esc_len:
            esc_len = val.shape[0]
        raw_len = code_len
    else:
        raw_len = col.shape[0] if col.shape[0] < val.shape[0] else val.shape[0]
    if moving:
        if (
            keep.shape[0] < n_rows
            or row.shape[0] < n_rows
            or cells.shape[0] < n_rows
            or genes.shape[0] < columns
            or extra_col.shape[0] < cap
            or extra_val.shape[0] < cap
        ):
            raise ValueError("Invalid thinning buffer dimensions for accumulate()")
    for i in range(n_rows):
        if donors[i] < 0 or donors[i] >= n_donors:
            raise IndexError("Donor index out of bounds in accumulate()")
        if starts[i] < 0 or ends[i] < starts[i] or ends[i] > raw_len:
            raise IndexError("Row slice out of bounds in accumulate()")
        if packed and (escape[i] < 0 or escape[i] > esc_len):
            raise IndexError("Escape pointer out of bounds in accumulate()")
        if moving and (row[i] < 0 or row[i] >= first.shape[0]):
            raise IndexError("Probability row index out of bounds in accumulate()")

    with nogil:
        for i in range(n_rows):
            j = -1
            d = donors[i]
            dep = depths[i]
            if packed:
                pos = escape[i]
            if moving:
                p = keep[i]
                cell = cells[i]
                loc = row[i]
            for t in range(starts[i], ends[i]):
                if packed:
                    symbol = code[t]
                    if symbol:
                        j += gap[symbol]
                        x = number[symbol]
                    else:
                        if pos >= esc_len:
                            with gil:
                                raise IndexError("Escape stream out of bounds in accumulate()")
                        j += short_gap[pos] if few else col[pos]
                        x = val[pos]
                        pos += 1
                else:
                    j = col[t]
                    x = val[t]
                if j < 0 or j >= columns:
                    with gil:
                        raise ValueError("Column outside count matrix")
                if moving and p < 1.:
                    if 0 <= x <= width - 1 and x == <Py_ssize_t>x:
                        u = uniform(cell, genes[j], phase)
                        y = <Count>quantile(x, u, p, first[loc, <Py_ssize_t>x])
                    else:
                        if extra < cap:
                            extra_row[extra] = i
                            extra_col[extra] = <int64_t>j
                            extra_val[extra] = <double>x
                        extra += 1
                        continue
                else:
                    y = x
                if not moving or y:
                    yd = <double>y
                    C[d, j] += <Real>y
                    total_g[j] += yd
                    cross[j] += dep * yd
                    square[j] += yd * yd
    return extra


def collect_extra(const int64_t[::1] starts, const int64_t[::1] ends,
                  const int64_t[::1] escape, const uint8_t[::1] code,
                  const int16_t[::1] short_gap, const Index[::1] col,
                  const Count[::1] val, const int32_t[::1] gap, const uint8_t[::1] number,
                  const double[::1] keep, Py_ssize_t width, Py_ssize_t columns,
                  int64_t[::1] extra_row, int64_t[::1] extra_col, double[::1] extra_val,
                  bint packed):
    """Collect large-count entries (> MANY) when a chunk exceeded the initial scratch cap."""
    cdef Py_ssize_t n_rows = starts.shape[0], cap = extra_row.shape[0], raw_len, esc_len = 0
    cdef Py_ssize_t t, i, j, pos = 0, extra = 0
    cdef uint8_t symbol
    cdef double p
    cdef Count x
    cdef bint few = short_gap.shape[0] > 0

    if (
        columns < 0
        or ends.shape[0] < n_rows
        or keep.shape[0] < n_rows
        or extra_col.shape[0] < cap
        or extra_val.shape[0] < cap
    ):
        raise ValueError("Invalid buffer dimensions for collect_extra()")
    if packed:
        if escape.shape[0] < n_rows or gap.shape[0] < 256 or number.shape[0] < 256:
            raise ValueError("Invalid packed buffer dimensions for collect_extra()")
        esc_len = short_gap.shape[0] if few else col.shape[0]
        if val.shape[0] < esc_len:
            esc_len = val.shape[0]
        raw_len = code.shape[0]
    else:
        raw_len = col.shape[0] if col.shape[0] < val.shape[0] else val.shape[0]
    for i in range(n_rows):
        if starts[i] < 0 or ends[i] < starts[i] or ends[i] > raw_len:
            raise IndexError("Row slice out of bounds in collect_extra()")
        if packed and (escape[i] < 0 or escape[i] > esc_len):
            raise IndexError("Escape pointer out of bounds in collect_extra()")

    with nogil:
        for i in range(n_rows):
            j = -1
            if packed:
                pos = escape[i]
            p = keep[i]
            if p >= 1.:
                continue
            for t in range(starts[i], ends[i]):
                if packed:
                    symbol = code[t]
                    if symbol:
                        j += gap[symbol]
                        x = number[symbol]
                    else:
                        if pos >= esc_len:
                            with gil:
                                raise IndexError("Escape stream out of bounds in collect_extra()")
                        j += short_gap[pos] if few else col[pos]
                        x = val[pos]
                        pos += 1
                else:
                    j = col[t]
                    x = val[t]
                if j < 0 or j >= columns:
                    with gil:
                        raise ValueError("Column outside count matrix")
                if not (0 <= x <= width - 1 and x == <Py_ssize_t>x):
                    if extra >= cap:
                        with gil:
                            raise ValueError("Extra buffer overflow in collect_extra()")
                    extra_row[extra] = i
                    extra_col[extra] = <int64_t>j
                    extra_val[extra] = <double>x
                    extra += 1
    return extra


def accumulate_tail(const int64_t[::1] row_idx, const int64_t[::1] col_idx, const double[::1] vals,
                    const int64_t[::1] donors, const double[::1] depths,
                    Real[:, ::1] C, double[::1] total_g, double[::1] cross, double[::1] square):
    """Accumulate thinned large-count (> MANY) entries into C and gene moments."""
    cdef Py_ssize_t n_k = row_idx.shape[0], n_donors = C.shape[0]
    cdef Py_ssize_t n_rd = donors.shape[0] if donors.shape[0] < depths.shape[0] else depths.shape[0]
    cdef Py_ssize_t n_cols = C.shape[1]
    cdef Py_ssize_t k, i, d, j
    cdef double yd

    if total_g.shape[0] < n_cols:
        n_cols = total_g.shape[0]
    if cross.shape[0] < n_cols:
        n_cols = cross.shape[0]
    if square.shape[0] < n_cols:
        n_cols = square.shape[0]
    if col_idx.shape[0] != n_k or vals.shape[0] != n_k:
        raise ValueError("Mismatched tail array lengths in accumulate_tail()")
    for k in range(n_k):
        i = row_idx[k]
        if i < 0 or i >= n_rd:
            raise IndexError("Row index out of bounds in accumulate_tail()")
        d = donors[i]
        if d < 0 or d >= n_donors:
            raise IndexError("Donor index out of bounds in accumulate_tail()")
        j = col_idx[k]
        if j < 0 or j >= n_cols:
            raise IndexError("Column index out of bounds in accumulate_tail()")

    with nogil:
        for k in range(n_k):
            yd = vals[k]
            if yd != 0.:
                i = row_idx[k]
                d = donors[i]
                j = col_idx[k]
                C[d, j] += <Real>yd
                total_g[j] += yd
                cross[j] += depths[i] * yd
                square[j] += yd * yd


from libc.math cimport exp as c_exp, log as c_log, sqrt as c_sqrt, fabs as c_fabs, INFINITY as C_INF, isfinite as c_isfinite


def leaf_moments_f32(const float[:, ::1] Z, const int64_t[::1] at,
                     double[::1] n_out, double[:, ::1] sums_out,
                     float[:, ::1] C_f32, double[::1] tr_out):
    """Two-pass zero-allocation cell-to-leaf count, sum, and within-leaf variance accumulator (bounds-checked)."""
    cdef Py_ssize_t N = Z.shape[0], K = Z.shape[1], DM = n_out.shape[0]
    cdef Py_ssize_t i, k, idx
    cdef double diff, acc, cnt
    cdef bint oob = False

    if (
        at.shape[0] != N
        or sums_out.shape[0] < DM or sums_out.shape[1] < K
        or C_f32.shape[0] < DM or C_f32.shape[1] < K
        or tr_out.shape[0] < DM
    ):
        raise ValueError("Invalid buffer dimensions for leaf_moments_f32()")
    if N == 0 or DM == 0:
        return
    with nogil:
        for i in range(N):
            idx = at[i]
            if idx < 0 or idx >= DM:
                oob = True
                break
    if oob:
        raise IndexError("Cell leaf/donor index out of bounds in leaf_moments_f32()")

    with nogil:
        for i in range(N):
            idx = at[i]
            n_out[idx] += 1.0
            for k in range(K):
                sums_out[idx, k] += <double>Z[i, k]
        for idx in range(DM):
            cnt = n_out[idx]
            if cnt < 1.0:
                cnt = 1.0
            for k in range(K):
                C_f32[idx, k] = <float>(sums_out[idx, k] / cnt)
        for i in range(N):
            idx = at[i]
            acc = 0.0
            for k in range(K):
                diff = <double>Z[i, k] - <double>C_f32[idx, k]
                acc += diff * diff
            tr_out[idx] += acc


cdef inline double _lower_quarter_buf(double* buf, Py_ssize_t cnt) noexcept nogil:
    cdef Py_ssize_t i, j, low, hi
    cdef double key, at_pos, frac
    if cnt <= 0:
        return 0.0
    for i in range(1, cnt):
        key = buf[i]
        j = i - 1
        while j >= 0 and buf[j] > key:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = key
    at_pos = 0.25 * <double>(cnt - 1 if cnt > 1 else 0)
    low = <Py_ssize_t>at_pos
    hi = low + (1 if at_pos > <double>low else 0)
    if hi >= cnt:
        hi = cnt - 1
    frac = at_pos - <double>low
    return buf[low] + frac * (buf[hi] - buf[low])


@cython.cdivision(True)
def align_tile_sor(
    Py_ssize_t i0,
    Py_ssize_t i1,
    Py_ssize_t j0,
    Py_ssize_t j1,
    const uint8_t[::1] active,
    const int64_t[::1] unit_code,
    const int64_t[::1] group_code,
    const uint8_t[::1] local_flag,
    const double[:, ::1] G_raw,
    const double[:, ::1] G_cent,
    const double[:, :, ::1] C,
    const double[:, ::1] sq,
    const double[:, ::1] sqc,
    const double[:, ::1] W,
    const double[:, ::1] lW,
    const double[:, ::1] own,
    const int32_t[:, ::1] act_leaves,
    const int32_t[::1] act_counts,
    const double[::1] gap,
    const int64_t[::1] label,
    bint has_label,
    double unit_val,
    int max_turns,
    double close_tol,
    double[:, ::1] D2_p,
    double[::1] K_nz_val,
    int32_t[::1] K_nz_col,
    int32_t[::1] K_row_ptr,
    double[::1] scratch_vec,
    double[:, :, ::1] moved_i,
    double[:, ::1] matched_i,
    double[:, ::1] lost_i,
    double[:, ::1] wider_i,
    double[:, :, ::1] moved_j,
    double[:, ::1] matched_j,
    double[:, ::1] lost_j,
    double[:, ::1] wider_j,
):
    """Exact L1-resident Barzilai-Borwein/Aitken Unbalanced Sinkhorn over donor tile [i0..i1) x [j0..j1).
    - Prunes entries strictly via an unconditional Holder dual-potential sandwich bound (zero tuning constants;
      guarantees relative row/col transport contribution < exp(-46) while skipping underflowed z < -700).
    - Guards Aitken composite-map extrapolation inside [-650, min(rho*(lb + log(1e300)), 650)] with unrelaxed
      final turn and exact unrelaxed stopping residual < close_tol.
    - Accumulates strictly into tile-sized (i1-i0, M, K) and (j1-j0, M, K) buffers (zero O(D) per-tile zeroing).
    """
    cdef Py_ssize_t D = C.shape[0], M = C.shape[1], K = C.shape[2]
    cdef Py_ssize_t ni = i1 - i0, nj = j1 - j0
    cdef Py_ssize_t uk_span = M if M > K else K
    cdef Py_ssize_t need_scratch = 20 * M + uk_span + M * K
    cdef bint diag_tile = (i0 == j0 and i1 == j1)
    cdef Py_ssize_t ia, ib, loc_i, loc_j, ma, nb, na_cnt, nb_cnt, r, c, k, p_idx, p_start, p_end, nnz_k, cnt_raw, cnt_cent
    cdef int turn
    cdef bint e_ab, e_ba, aitken_ok
    cdef double d2, d2c, raw_q, cent_q, half_v, alike_v, reach_v, tau_v, eps_v, inv_eps, rho_v, omega, one_m_om
    cdef double sqrt_unit = c_sqrt(unit_val), mx_top, z_exp, kv, uk, tf_v, tg_v, nf_v, step_unrel, df_v, dg_v, g_new, g_hi
    cdef double p_mn, got_m, got_n, alone_m, per_m, w_m, cnt_ab, cnt_ba, own_sum, denom_w
    cdef double sum_wa, sum_wb, log_sum_wa, log_sum_wb, log_vna, log_vnb, c1_h, c2_h, row_rel, col_rel, v_up
    cdef Py_ssize_t v_na, v_nb, row_off, col_off, r_star, c_star
    cdef double LOG_1E300 = 690.7755278982137
    cdef double EXP_50 = 5.184705528587072e21

    if (
        i0 < 0 or i1 < i0 or i1 > D
        or j0 < 0 or j1 < j0 or j1 > D
        or (i0 == j0 and i1 != j1)
        or M > 46340
        or active.shape[0] < D or unit_code.shape[0] < D or group_code.shape[0] < D or local_flag.shape[0] < D
        or act_counts.shape[0] < D or gap.shape[0] < D
        or sq.shape[0] < D or sq.shape[1] < M
        or sqc.shape[0] < D or sqc.shape[1] < M
        or W.shape[0] < D or W.shape[1] < M
        or lW.shape[0] < D or lW.shape[1] < M
        or own.shape[0] < D or own.shape[1] < M
        or act_leaves.shape[0] < D or act_leaves.shape[1] < M
        or G_raw.shape[0] < ni * M or G_raw.shape[1] < nj * M
        or G_cent.shape[0] < ni * M or G_cent.shape[1] < nj * M
        or D2_p.shape[0] < M or D2_p.shape[1] < M
        or K_nz_val.shape[0] < M * M or K_nz_col.shape[0] < M * M or K_row_ptr.shape[0] < M + 1
        or scratch_vec.shape[0] < need_scratch
        or moved_i.shape[0] < ni or moved_i.shape[1] < M or moved_i.shape[2] < K
        or matched_i.shape[0] < ni or matched_i.shape[1] < M
        or lost_i.shape[0] < ni or lost_i.shape[1] < M
        or wider_i.shape[0] < ni or wider_i.shape[1] < M
        or moved_j.shape[0] < nj or moved_j.shape[1] < M or moved_j.shape[2] < K
        or matched_j.shape[0] < nj or matched_j.shape[1] < M
        or lost_j.shape[0] < nj or lost_j.shape[1] < M
        or wider_j.shape[0] < nj or wider_j.shape[1] < M
        or (has_label and label.shape[0] < M)
    ):
        raise ValueError("Invalid buffer or tile dimensions for align_tile_sor()")
    if ni == 0 or nj == 0 or M == 0 or K == 0:
        return
    for ia in range(i0, i1):
        na_cnt = act_counts[ia]
        if na_cnt < 0 or na_cnt > M:
            raise IndexError("act_counts out of bounds in align_tile_sor()")
        for r in range(na_cnt):
            if act_leaves[ia, r] < 0 or act_leaves[ia, r] >= M:
                raise IndexError("act_leaves index out of bounds in align_tile_sor()")
    if not diag_tile:
        for ib in range(j0, j1):
            nb_cnt = act_counts[ib]
            if nb_cnt < 0 or nb_cnt > M:
                raise IndexError("act_counts out of bounds in align_tile_sor()")
            for c in range(nb_cnt):
                if act_leaves[ib, c] < 0 or act_leaves[ib, c] >= M:
                    raise IndexError("act_leaves index out of bounds in align_tile_sor()")

    cdef double* raw_min_r = &scratch_vec[0]
    cdef double* raw_min_c = &scratch_vec[M]
    cdef double* cent_min_r = &scratch_vec[2 * M]
    cdef double* cent_min_c = &scratch_vec[3 * M]
    cdef double* sort_arr = &scratch_vec[4 * M]
    cdef double* top_r = &scratch_vec[6 * M]
    cdef double* base_r = &scratch_vec[7 * M]
    cdef double* f_r = &scratch_vec[8 * M]
    cdef double* g_c = &scratch_vec[9 * M]
    cdef double* u_r = &scratch_vec[10 * M]
    cdef double* v_c = &scratch_vec[11 * M]
    cdef double* la_r = &scratch_vec[12 * M]
    cdef double* lb_c = &scratch_vec[13 * M]
    cdef double* p_col_sum = &scratch_vec[14 * M]
    cdef double* own_col_sum = &scratch_vec[15 * M]
    cdef double* lo_a = &scratch_vec[16 * M]
    cdef double* hi_a = &scratch_vec[17 * M]
    cdef double* lo_b = &scratch_vec[18 * M]
    cdef double* hi_b = &scratch_vec[19 * M]
    cdef double* uk_acc = &scratch_vec[20 * M]
    cdef double* mv_c_acc = &scratch_vec[20 * M + uk_span]

    with nogil:
        for ia in range(i0, i1):
            if not active[ia]:
                continue
            loc_i = ia - i0
            na_cnt = act_counts[ia]
            row_off = loc_i * M
            for ib in range(j0 if j0 > ia + 1 else ia + 1, j1):
                if not active[ib]:
                    continue
                e_ab = (unit_code[ia] != unit_code[ib]) and ((not local_flag[ia]) or (group_code[ia] == group_code[ib]))
                e_ba = (unit_code[ib] != unit_code[ia]) and ((not local_flag[ib]) or (group_code[ib] == group_code[ia]))
                if not (e_ab or e_ba):
                    continue
                loc_j = ib - j0
                nb_cnt = act_counts[ib]
                cnt_ab = 1.0 if e_ab else 0.0
                cnt_ba = 1.0 if e_ba else 0.0

                if na_cnt == 0 or nb_cnt == 0:
                    if cnt_ab > 0.0:
                        for r in range(na_cnt):
                            lost_i[loc_i, act_leaves[ia, r]] += cnt_ab
                    if cnt_ba > 0.0:
                        for c in range(nb_cnt):
                            if diag_tile:
                                lost_i[loc_j, act_leaves[ib, c]] += cnt_ba
                            else:
                                lost_j[loc_j, act_leaves[ib, c]] += cnt_ba
                    continue

                col_off = loc_j * M
                for r in range(na_cnt):
                    raw_min_r[r] = C_INF
                    cent_min_r[r] = C_INF
                for c in range(nb_cnt):
                    raw_min_c[c] = C_INF
                    cent_min_c[c] = C_INF

                for r in range(na_cnt):
                    ma = act_leaves[ia, r]
                    for c in range(nb_cnt):
                        nb = act_leaves[ib, c]
                        if has_label and label[ma] != label[nb]:
                            D2_p[r, c] = C_INF
                            continue
                        d2 = sq[ia, ma] + sq[ib, nb] - 2.0 * G_raw[row_off + ma, col_off + nb]
                        if d2 < 0.0:
                            d2 = 0.0
                        d2c = sqc[ia, ma] + sqc[ib, nb] - 2.0 * G_cent[row_off + ma, col_off + nb]
                        if d2c < 0.0:
                            d2c = 0.0
                        D2_p[r, c] = d2
                        if d2 < raw_min_r[r]:
                            raw_min_r[r] = d2
                        if d2 < raw_min_c[c]:
                            raw_min_c[c] = d2
                        if d2c < cent_min_r[r]:
                            cent_min_r[r] = d2c
                        if d2c < cent_min_c[c]:
                            cent_min_c[c] = d2c

                cnt_raw = 0
                cnt_cent = 0
                for r in range(na_cnt):
                    if c_isfinite(raw_min_r[r]):
                        sort_arr[cnt_raw] = c_sqrt(raw_min_r[r])
                        cnt_raw += 1
                for c in range(nb_cnt):
                    if c_isfinite(raw_min_c[c]):
                        sort_arr[cnt_raw] = c_sqrt(raw_min_c[c])
                        cnt_raw += 1

                if cnt_raw == 0:
                    if cnt_ab > 0.0:
                        for r in range(na_cnt):
                            lost_i[loc_i, act_leaves[ia, r]] += cnt_ab
                    if cnt_ba > 0.0:
                        for c in range(nb_cnt):
                            if diag_tile:
                                lost_i[loc_j, act_leaves[ib, c]] += cnt_ba
                            else:
                                lost_j[loc_j, act_leaves[ib, c]] += cnt_ba
                    continue

                raw_q = _lower_quarter_buf(sort_arr, cnt_raw)
                for r in range(na_cnt):
                    if c_isfinite(cent_min_r[r]):
                        sort_arr[cnt_cent] = c_sqrt(cent_min_r[r])
                        cnt_cent += 1
                for c in range(nb_cnt):
                    if c_isfinite(cent_min_c[c]):
                        sort_arr[cnt_cent] = c_sqrt(cent_min_c[c])
                        cnt_cent += 1
                cent_q = _lower_quarter_buf(sort_arr, cnt_cent)

                half_v = 0.5 * (gap[ia] + gap[ib])
                if half_v < sqrt_unit:
                    half_v = sqrt_unit
                half_v *= 0.5
                denom_w = half_v if half_v > 1e-12 else 1e-12
                alike_v = 1.0 - (cent_q / denom_w) * (cent_q / denom_w)
                if alike_v < 0.0:
                    alike_v = 0.0
                reach_v = (raw_q if raw_q < half_v else half_v) + alike_v * ((raw_q - half_v) if raw_q > half_v else 0.0)
                if (not c_isfinite(reach_v)) or reach_v < sqrt_unit:
                    reach_v = sqrt_unit
                tau_v = 4.0 * reach_v * reach_v
                if tau_v < 4.0 * unit_val:
                    tau_v = 4.0 * unit_val
                eps_v = 0.1 * tau_v
                if eps_v < unit_val:
                    eps_v = unit_val
                inv_eps = 1.0 / eps_v
                rho_v = tau_v / (tau_v + eps_v)

                # Unconditional Holder dual-potential sandwich bounds for exact zero-loss CSR pruning!
                v_na = 0
                sum_wa = 0.0
                for r in range(na_cnt):
                    ma = act_leaves[ia, r]
                    la_r[r] = lW[ia, ma]
                    if c_isfinite(raw_min_r[r]) and c_isfinite(la_r[r]):
                        v_na += 1
                        sum_wa += W[ia, ma]
                v_nb = 0
                sum_wb = 0.0
                for c in range(nb_cnt):
                    nb = act_leaves[ib, c]
                    lb_c[c] = lW[ib, nb]
                    if c_isfinite(raw_min_c[c]) and c_isfinite(lb_c[c]):
                        v_nb += 1
                        sum_wb += W[ib, nb]

                log_sum_wa = c_log(sum_wa if sum_wa > 1.0 else 1.0)
                log_sum_wb = c_log(sum_wb if sum_wb > 1.0 else 1.0)
                log_vna = c_log(<double>(v_na if v_na > 1 else 1))
                log_vnb = c_log(<double>(v_nb if v_nb > 1 else 1))
                c1_h = rho_v / (1.0 - rho_v * rho_v + 1e-30)
                c2_h = rho_v / (1.0 + rho_v)

                for r in range(na_cnt):
                    if c_isfinite(raw_min_r[r]) and c_isfinite(la_r[r]):
                        lo_a[r] = c1_h * (la_r[r] - log_sum_wa) - c2_h * log_vnb
                        top_r[r] = -raw_min_r[r] * inv_eps
                        base_r[r] = (1.0 - rho_v) * top_r[r]
                        f_r[r] = 0.0
                    else:
                        lo_a[r] = -C_INF
                        top_r[r] = 0.0
                        base_r[r] = 0.0
                        f_r[r] = -C_INF

                for c in range(nb_cnt):
                    if c_isfinite(raw_min_c[c]) and c_isfinite(lb_c[c]):
                        lo_b[c] = c1_h * (lb_c[c] - log_sum_wb) - c2_h * log_vna
                        g_c[c] = 0.0
                    else:
                        lo_b[c] = -C_INF
                        g_c[c] = -C_INF
                    sort_arr[c] = 0.0

                # 1-step nearest-partner upper bounds hi_b[c] and hi_a[r] (using u_r[r] for lo_b[c*] and v_c[c] for lo_a[r*] before Sinkhorn!)
                for r in range(na_cnt):
                    if c_isfinite(f_r[r]):
                        c_star = 0
                        mx_top = C_INF
                        for c in range(nb_cnt):
                            if c_isfinite(g_c[c]) and D2_p[r, c] < mx_top:
                                mx_top = D2_p[r, c]
                                c_star = c
                        u_r[r] = lo_b[c_star]
                        hi_a[r] = rho_v * (la_r[r] + raw_min_r[r] * inv_eps - lo_b[c_star])
                        v_up = rho_v * (la_r[r] + LOG_1E300 - top_r[r])
                        if v_up < hi_a[r]:
                            hi_a[r] = v_up
                    else:
                        u_r[r] = -C_INF
                        hi_a[r] = -C_INF

                for c in range(nb_cnt):
                    if c_isfinite(g_c[c]):
                        r_star = 0
                        mx_top = C_INF
                        for r in range(na_cnt):
                            if c_isfinite(f_r[r]) and D2_p[r, c] < mx_top:
                                mx_top = D2_p[r, c]
                                r_star = r
                        v_c[c] = lo_a[r_star]
                        hi_b[c] = rho_v * (lb_c[c] + raw_min_c[c] * inv_eps - lo_a[r_star])
                        v_up = rho_v * (lb_c[c] + LOG_1E300)
                        if v_up < hi_b[c]:
                            hi_b[c] = v_up
                    else:
                        v_c[c] = -C_INF
                        hi_b[c] = -C_INF

                nnz_k = 0
                K_row_ptr[0] = 0
                for r in range(na_cnt):
                    if c_isfinite(f_r[r]):
                        mx_top = top_r[r]
                        for c in range(nb_cnt):
                            if c_isfinite(g_c[c]) and c_isfinite(D2_p[r, c]):
                                z_exp = -D2_p[r, c] * inv_eps - mx_top
                                if z_exp >= -700.0:
                                    row_rel = z_exp + hi_b[c] - u_r[r]
                                    col_rel = (-D2_p[r, c] + raw_min_c[c]) * inv_eps + hi_a[r] - v_c[c]
                                    if row_rel >= -46.0 or col_rel >= -46.0 or D2_p[r, c] <= raw_min_c[c] + 1e-12:
                                        K_nz_val[nnz_k] = c_exp(z_exp)
                                        K_nz_col[nnz_k] = <int32_t>c
                                        nnz_k += 1
                    K_row_ptr[r + 1] = <int32_t>nnz_k

                for c in range(nb_cnt):
                    v_c[c] = 1.0 if c_isfinite(g_c[c]) else 0.0

                # Exact Barzilai-Borwein / Aitken delta^2 accelerated Sinkhorn on composite map G(g) = T2(T1(g))
                omega = 1.0 / (1.0 - rho_v * rho_v + 1e-12)
                if omega > 12.0:
                    omega = 12.0
                for turn in range(max_turns):
                    step_unrel = 0.0
                    for c in range(nb_cnt):
                        uk_acc[c] = 0.0
                    for r in range(na_cnt):
                        if c_isfinite(f_r[r]):
                            kv = 0.0
                            p_start = K_row_ptr[r]
                            p_end = K_row_ptr[r + 1]
                            for p_idx in range(p_start, p_end):
                                kv += K_nz_val[p_idx] * v_c[K_nz_col[p_idx]]
                            if kv < 1e-300:
                                kv = 1e-300
                            tf_v = rho_v * (la_r[r] - c_log(kv)) + base_r[r]
                            df_v = c_fabs(tf_v - f_r[r])
                            if df_v > step_unrel:
                                step_unrel = df_v
                            f_r[r] = tf_v
                            u_r[r] = c_exp(tf_v if tf_v <= 650.0 else 650.0)
                            for p_idx in range(p_start, p_end):
                                uk_acc[K_nz_col[p_idx]] += u_r[r] * K_nz_val[p_idx]
                        else:
                            u_r[r] = 0.0

                    kv = 0.0
                    uk = 0.0
                    for c in range(nb_cnt):
                        if c_isfinite(g_c[c]):
                            nf_v = uk_acc[c]
                            if nf_v < 1e-300:
                                nf_v = 1e-300
                            tg_v = rho_v * (lb_c[c] - c_log(nf_v))
                            dg_v = tg_v - g_c[c]
                            if c_fabs(dg_v) > step_unrel:
                                step_unrel = c_fabs(dg_v)
                            sort_arr[M + c] = dg_v
                            if (turn & 1) == 1 and turn < 60 and turn < max_turns - 1:
                                df_v = sort_arr[c] - dg_v
                                kv += sort_arr[c] * df_v
                                uk += df_v * df_v
                        else:
                            sort_arr[M + c] = 0.0

                    if turn > 0 and step_unrel < close_tol:
                        for c in range(nb_cnt):
                            if c_isfinite(g_c[c]):
                                g_new = g_c[c] + sort_arr[M + c]
                                g_hi = rho_v * (lb_c[c] + LOG_1E300)
                                if g_hi > 650.0:
                                    g_hi = 650.0
                                if g_new > g_hi:
                                    g_new = g_hi
                                elif g_new < -650.0:
                                    g_new = -650.0
                                g_c[c] = g_new
                                v_c[c] = c_exp(g_new)
                        break

                    one_m_om = 1.0
                    if (turn & 1) == 1 and turn < 60 and turn < max_turns - 1 and uk > 1e-30:
                        one_m_om = kv / uk
                        if one_m_om < 1.0:
                            one_m_om = 1.0
                        elif one_m_om > omega:
                            one_m_om = omega
                        if one_m_om > 1.0:
                            aitken_ok = True
                            for c in range(nb_cnt):
                                if c_isfinite(g_c[c]):
                                    g_new = g_c[c] + one_m_om * sort_arr[M + c]
                                    g_hi = rho_v * (lb_c[c] + LOG_1E300)
                                    if g_hi > 650.0:
                                        g_hi = 650.0
                                    if (not c_isfinite(g_new)) or g_new > g_hi or g_new < -650.0:
                                        aitken_ok = False
                                        break
                            if not aitken_ok:
                                one_m_om = 1.0

                    for c in range(nb_cnt):
                        if c_isfinite(g_c[c]):
                            dg_v = sort_arr[M + c]
                            sort_arr[c] = dg_v
                            g_new = g_c[c] + one_m_om * dg_v
                            g_hi = rho_v * (lb_c[c] + LOG_1E300)
                            if g_hi > 650.0:
                                g_hi = 650.0
                            if g_new > g_hi:
                                g_new = g_hi
                            elif g_new < -650.0:
                                g_new = -650.0
                            g_c[c] = g_new
                            v_c[c] = c_exp(g_new)

                # Single sparse pass over K_nz accumulates BOTH ia and ib moments simultaneously!
                for c in range(nb_cnt):
                    p_col_sum[c] = 0.0
                    own_col_sum[c] = 0.0
                    if cnt_ba > 0.0:
                        for k in range(K):
                            mv_c_acc[c * K + k] = 0.0

                for r in range(na_cnt):
                    ma = act_leaves[ia, r]
                    got_m = 0.0
                    own_sum = 0.0
                    p_start = K_row_ptr[r]
                    p_end = K_row_ptr[r + 1]
                    if cnt_ab > 0.0:
                        for k in range(K):
                            uk_acc[k] = 0.0
                    for p_idx in range(p_start, p_end):
                        c = K_nz_col[p_idx]
                        nb = act_leaves[ib, c]
                        p_mn = u_r[r] * K_nz_val[p_idx] * v_c[c]
                        if p_mn > EXP_50:
                            p_mn = EXP_50
                        got_m += p_mn
                        own_sum += p_mn * own[ib, nb]
                        p_col_sum[c] += p_mn
                        own_col_sum[c] += p_mn * own[ia, ma]
                        if p_mn > 1e-30:
                            if cnt_ab > 0.0:
                                for k in range(K):
                                    uk_acc[k] += p_mn * C[ib, nb, k]
                            if cnt_ba > 0.0:
                                for k in range(K):
                                    mv_c_acc[c * K + k] += p_mn * C[ia, ma, k]

                    if cnt_ab > 0.0:
                        denom_w = W[ia, ma] if W[ia, ma] > 1e-12 else 1e-12
                        alone_m = 1.0 - got_m / denom_w
                        if alone_m < 0.0:
                            alone_m = 0.0
                        elif alone_m > 1.0:
                            alone_m = 1.0
                        lost_i[loc_i, ma] += alone_m * cnt_ab
                        if got_m > 1e-30:
                            w_m = (1.0 - alone_m) * cnt_ab
                            matched_i[loc_i, ma] += w_m
                            per_m = got_m
                            nf_v = own_sum / per_m
                            if nf_v < 1e-12:
                                nf_v = 1e-12
                            denom_w = own[ia, ma] if own[ia, ma] > 1e-12 else 1e-12
                            wider_i[loc_i, ma] += 0.5 * c_log(nf_v / denom_w) * w_m
                            for k in range(K):
                                moved_i[loc_i, ma, k] += (C[ia, ma, k] - uk_acc[k] / per_m) * w_m

                if cnt_ba > 0.0:
                    for c in range(nb_cnt):
                        nb = act_leaves[ib, c]
                        got_n = p_col_sum[c]
                        denom_w = W[ib, nb] if W[ib, nb] > 1e-12 else 1e-12
                        alone_m = 1.0 - got_n / denom_w
                        if alone_m < 0.0:
                            alone_m = 0.0
                        elif alone_m > 1.0:
                            alone_m = 1.0
                        if diag_tile:
                            lost_i[loc_j, nb] += alone_m * cnt_ba
                        else:
                            lost_j[loc_j, nb] += alone_m * cnt_ba
                        if got_n > 1e-30:
                            w_m = (1.0 - alone_m) * cnt_ba
                            per_m = got_n
                            nf_v = own_col_sum[c] / per_m
                            if nf_v < 1e-12:
                                nf_v = 1e-12
                            denom_w = own[ib, nb] if own[ib, nb] > 1e-12 else 1e-12
                            if diag_tile:
                                matched_i[loc_j, nb] += w_m
                                wider_i[loc_j, nb] += 0.5 * c_log(nf_v / denom_w) * w_m
                                for k in range(K):
                                    moved_i[loc_j, nb, k] += (C[ib, nb, k] - mv_c_acc[c * K + k] / per_m) * w_m
                            else:
                                matched_j[loc_j, nb] += w_m
                                wider_j[loc_j, nb] += 0.5 * c_log(nf_v / denom_w) * w_m
                                for k in range(K):
                                    moved_j[loc_j, nb, k] += (C[ib, nb, k] - mv_c_acc[c * K + k] / per_m) * w_m
