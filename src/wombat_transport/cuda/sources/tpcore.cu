#define WOMBAT_MAX_LON 144
#define WOMBAT_MAX_LAT 91
#define WOMBAT_MAX_LEV 47

template <typename T>
__device__ __forceinline__ T wabs(T value) {
    return value < static_cast<T>(0) ? -value : value;
}

template <typename T>
__device__ __forceinline__ T wmin(T left, T right) {
    return left < right ? left : right;
}

template <typename T>
__device__ __forceinline__ T wmax(T left, T right) {
    return left > right ? left : right;
}

template <typename T>
__device__ __forceinline__ T wmin3(T a, T b, T c) {
    return wmin(a, wmin(b, c));
}

template <typename T>
__device__ __forceinline__ T wmax3(T a, T b, T c) {
    return wmax(a, wmax(b, c));
}

__device__ __forceinline__ int wnint(float value) {
    return __float2int_rn(value);
}

__device__ __forceinline__ int wnint(double value) {
    return __double2int_rn(value);
}

__device__ __forceinline__ int wmod(int value, int modulus) {
    const int result = value % modulus;
    return result < 0 ? result + modulus : result;
}

template <typename T>
__device__ __forceinline__ int tracer_index(
    int active_tracer,
    int lev,
    int lat,
    int lon,
    int nlev,
    int nlat,
    int nlon,
    int lane_width
) {
    const int block = active_tracer / lane_width;
    const int lane = active_tracer % lane_width;
    return (
        ((block * nlev + lev) * nlat + lat) * nlon + lon
    ) * lane_width + lane;
}

template <typename T>
__device__ __forceinline__ T ppm_slope(
    T qm2,
    T qm1,
    T q0,
    T qp1,
    T qp2,
    T r24
) {
    const T tmp = (
        static_cast<T>(8) * (qp1 - qm1) + qm2 - qp2
    ) * r24;
    const T pmax = wmax3(qm1, q0, qp1) - q0;
    const T pmin = q0 - wmin3(qm1, q0, qp1);
    const T bounded = wmin(wabs(tmp), wmin(pmin, pmax));
    return tmp >= static_cast<T>(0) ? bounded : -bounded;
}

template <typename T>
__device__ __forceinline__ void ppm_cell(
    T qm1,
    T q0,
    T qp1,
    T wm1,
    T w0,
    T wp1,
    T r13,
    T& w1_out,
    T& w2_out,
    T& a6_out
) {
    T w1 = static_cast<T>(0.5) * (qm1 + q0) + (wm1 - w0) * r13;
    T w2 = static_cast<T>(0.5) * (q0 + qp1) + (w0 - wp1) * r13;
    T a6 = static_cast<T>(3) * (q0 + q0 - (w1 + w2));
    if (w0 == static_cast<T>(0)) {
        a6 = static_cast<T>(0);
        w1 = q0;
        w2 = q0;
    } else {
        const T da1 = w2 - w1;
        const T da2 = da1 * da1;
        const T a6da = a6 * da1;
        if (a6da < -da2) {
            a6 = static_cast<T>(3) * (w1 - q0);
            w2 = w1 - a6;
        } else if (a6da > da2) {
            a6 = static_cast<T>(3) * (w2 - q0);
            w1 = w2 - a6;
        }
    }
    w1_out = w1;
    w2_out = w2;
    a6_out = a6;
}

template <typename T>
__global__ void tpcore_horizontal_poles(
    T* __restrict__ q,
    const T* __restrict__ delp1,
    const T* __restrict__ area_1d,
    int tracer_count,
    int nlev,
    int nlat,
    int nlon,
    int lane_width
) {
    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int lane = work % lane_width;
    const int level = work / lane_width;
    const int active_tracer = block * lane_width + lane;
    if (level >= nlev || active_tracer >= tracer_count) {
        return;
    }
    const int level_base = ((block * nlev + level) * nlat * nlon) * lane_width + lane;
    const int row_stride = nlon * lane_width;
    const int scalar_offset = level * nlat * nlon;
    T south_denom = static_cast<T>(0);
    T north_denom = static_cast<T>(0);
    T south = static_cast<T>(0);
    T north = static_cast<T>(0);
    for (int j = 0; j < 2; ++j) {
        const T area = area_1d[j];
        const int q_row = level_base + j * row_stride;
        const int s_row = scalar_offset + j * nlon;
        for (int i = 0; i < nlon; ++i) {
            const T weight = delp1[s_row + i] * area;
            south_denom += weight;
            south += q[q_row + i * lane_width] * weight;
        }
    }
    for (int j = nlat - 2; j < nlat; ++j) {
        const T area = area_1d[j];
        const int q_row = level_base + j * row_stride;
        const int s_row = scalar_offset + j * nlon;
        for (int i = 0; i < nlon; ++i) {
            const T weight = delp1[s_row + i] * area;
            north_denom += weight;
            north += q[q_row + i * lane_width] * weight;
        }
    }
    south /= south_denom;
    north /= north_denom;
    for (int j = 0; j < 2; ++j) {
        const int q_row = level_base + j * row_stride;
        for (int i = 0; i < nlon; ++i) {
            q[q_row + i * lane_width] = south;
        }
    }
    for (int j = nlat - 2; j < nlat; ++j) {
        const int q_row = level_base + j * row_stride;
        for (int i = 0; i < nlon; ++i) {
            q[q_row + i * lane_width] = north;
        }
    }
}

template <typename T>
__device__ __forceinline__ T compute_qqv_at(
    const T* __restrict__ q,
    const T* __restrict__ va,
    int level_base,
    int scalar_row,
    int row_stride,
    int j,
    int i,
    int nlat,
    int lane_width
) {
    const int col_base = level_base + i * lane_width;
    const T q_center = q[col_base + j * row_stride];
    const T va_value = va[scalar_row + i];
    const int jv = static_cast<int>(static_cast<T>(j + 1) - va_value) - 1;
    const int jvp1 = jv + 1;
    T vdiff = static_cast<T>(0);
    if (jv >= 0 && jv < nlat) {
        vdiff += (jv == j) ? q_center : q[col_base + jv * row_stride];
    }
    if (jvp1 >= 0 && jvp1 < nlat) {
        vdiff -= (jvp1 == j) ? q_center : q[col_base + jvp1 * row_stride];
    }
    return q_center + static_cast<T>(0.5) * va_value * vdiff;
}

template <typename T>
__device__ __forceinline__ T zonal_slope_from_q(
    const T* __restrict__ q,
    const T* __restrict__ va,
    int level_base,
    int scalar_row,
    int row_stride,
    int j,
    int i,
    int nlat,
    int nlon,
    int lane_width,
    T r24
) {
    const int im2 = wmod(i - 2, nlon);
    const int im1 = wmod(i - 1, nlon);
    const int ip1 = wmod(i + 1, nlon);
    const int ip2 = wmod(i + 2, nlon);
    return ppm_slope(
        compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, im2, nlat, lane_width),
        compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, im1, nlat, lane_width),
        compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, i, nlat, lane_width),
        compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, ip1, nlat, lane_width),
        compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, ip2, nlat, lane_width),
        r24
    );
}

template <typename T>
__global__ void tpcore_horizontal_zonal_fused(
    const T* __restrict__ q,
    T* __restrict__ dq,
    T* __restrict__ qqu,
    T* __restrict__ q_x,
    const T* __restrict__ delp1,
    const T* __restrict__ pu,
    const T* __restrict__ xmass,
    const T* __restrict__ cx,
    const T* __restrict__ ua,
    const T* __restrict__ va,
    const long long* __restrict__ jn,
    const long long* __restrict__ js,
    int tracer_count,
    int nlev,
    int nlat,
    int nlon,
    int lane_width
) {
    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int lane = work % lane_width;
    const int row = work / lane_width;
    const int active_tracer = block * lane_width + lane;
    if (row >= nlev * nlat || active_tracer >= tracer_count) {
        return;
    }
    const int level = row / nlat;
    const int j = row - level * nlat;

    const int horizontal = nlat * nlon;
    const int level_base = ((block * nlev + level) * horizontal) * lane_width + lane;
    const int row_stride = nlon * lane_width;
    const int row_base = level_base + j * row_stride;
    const int scalar_row = level * horizontal + j * nlon;

    const int j1p = 2;
    const int j2p = nlat - 3;
    if (j < j1p || j > j2p) {
        for (int i = 0; i < nlon; ++i) {
            const int off = row_base + i * lane_width;
            const T q_center = q[off];
            dq[off] = q_center * delp1[scalar_row + i];
            qqu[off] = q_center;
        }
        return;
    }

    const int jn_level = static_cast<int>(jn[level]);
    const int js_level = static_cast<int>(js[level]);
    const int jvan = wmax(1, nlat / 18);
    const bool local_courant = j > js_level && j < jn_level;
    const bool edge_row = j == j1p || j == j2p;
    const bool near_edge_row = j <= j1p + jvan || j >= j2p - jvan;
    const T r13 = static_cast<T>(1) / static_cast<T>(3);
    const T r23 = static_cast<T>(2) / static_cast<T>(3);
    const T r24 = static_cast<T>(1) / static_cast<T>(24);

    if (local_courant && !edge_row) {
        const T v_m4 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(-4, nlon), nlat, lane_width);
        const T v_m3 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(-3, nlon), nlat, lane_width);
        T v_m2 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(-2, nlon), nlat, lane_width);
        T v_m1 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(-1, nlon), nlat, lane_width);
        T v_0 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, 0, nlat, lane_width);
        T v_p1 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(1, nlon), nlat, lane_width);
        T v_p2 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(2, nlon), nlat, lane_width);

        const T w0_m2 = ppm_slope(v_m4, v_m3, v_m2, v_m1, v_0, r24);
        T w0_m1 = ppm_slope(v_m3, v_m2, v_m1, v_0, v_p1, r24);
        T w0_0 = ppm_slope(v_m2, v_m1, v_0, v_p1, v_p2, r24);

        T prev_w1 = static_cast<T>(0);
        T prev_w2 = static_cast<T>(0);
        T prev_a6 = static_cast<T>(0);
        if (!near_edge_row) {
            ppm_cell(
                v_m2, v_m1, v_0, w0_m2, w0_m1, w0_0, r13,
                prev_w1, prev_w2, prev_a6
            );
        }

        T flux_0 = static_cast<T>(0);
        T prev_flux = static_cast<T>(0);
        T prev_q_delp = static_cast<T>(0);
        for (int i = 0; i < nlon; ++i) {
            const int ip3 = i + 3 < nlon ? i + 3 : wmod(i + 3, nlon);
            const T v_p3 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, ip3, nlat, lane_width);
            const T w0_p1 = ppm_slope(v_m1, v_0, v_p1, v_p2, v_p3, r24);

            const T c = cx[scalar_row + i];
            T flux_i;
            if (!near_edge_row) {
                T curr_w1;
                T curr_w2;
                T curr_a6;
                ppm_cell(
                    v_m1, v_0, v_p1, w0_m1, w0_0, w0_p1, r13,
                    curr_w1, curr_w2, curr_a6
                );
                if (c > static_cast<T>(0)) {
                    flux_i = prev_w2 + static_cast<T>(0.5) * c * (
                        prev_w1 - prev_w2 +
                        prev_a6 * (static_cast<T>(1) - r23 * c)
                    );
                } else {
                    flux_i = curr_w1 - static_cast<T>(0.5) * c * (
                        curr_w2 - curr_w1 +
                        curr_a6 * (static_cast<T>(1) + r23 * c)
                    );
                }
                prev_w1 = curr_w1;
                prev_w2 = curr_w2;
                prev_a6 = curr_a6;
            } else {
                const int iu_raw = static_cast<int>(static_cast<T>(i + 1) - c) - 1;
                const int iu_rel = iu_raw - i;
                const T sign_value = c >= static_cast<T>(0)
                    ? static_cast<T>(1) : static_cast<T>(-1);
                T v_iu;
                T w0_iu;
                if (iu_rel == 0) {
                    v_iu = v_0;
                    w0_iu = w0_0;
                } else if (iu_rel == -1) {
                    v_iu = v_m1;
                    w0_iu = w0_m1;
                } else if (iu_rel == 1) {
                    v_iu = v_p1;
                    w0_iu = w0_p1;
                } else {
                    const int iu = wmod(iu_raw, nlon);
                    v_iu = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, iu, nlat, lane_width);
                    w0_iu = zonal_slope_from_q(
                        q, va, level_base, scalar_row, row_stride, j, iu, nlat, nlon, lane_width, r24
                    );
                }
                flux_i = v_iu + w0_iu * (sign_value - c);
            }
            flux_i *= xmass[scalar_row + i];

            const int cell_off = row_base + i * lane_width;
            const T q_center = q[cell_off];
            const T curr_q_delp = q_center * delp1[scalar_row + i];
            if (i == 0) {
                flux_0 = flux_i;
            } else {
                dq[row_base + (i - 1) * lane_width] = prev_q_delp + (prev_flux - flux_i);
            }
            prev_q_delp = curr_q_delp;
            prev_flux = flux_i;

            const T ua_value = ua[scalar_row + i];
            const int iu_qqu = static_cast<int>(
                static_cast<T>(i + 1) - ua_value
            ) - 1;
            const int iu_qqu_mod = wmod(iu_qqu, nlon);
            const int ip1_qqu = wmod(iu_qqu + 1, nlon);
            qqu[cell_off] = q_center + static_cast<T>(0.5) * ua_value * (
                q[row_base + iu_qqu_mod * lane_width] - q[row_base + ip1_qqu * lane_width]
            );

            const int iu0 = wnint(ua_value);
            const T ru = static_cast<T>(iu0) - ua_value;
            T v_im1;
            T v_i;
            T v_ip1;
            if (iu0 == 0) {
                v_im1 = v_m1;
                v_i = v_0;
                v_ip1 = v_p1;
            } else if (iu0 == 1) {
                v_im1 = v_m2;
                v_i = v_m1;
                v_ip1 = v_0;
            } else if (iu0 == -1) {
                v_im1 = v_0;
                v_i = v_p1;
                v_ip1 = v_p2;
            } else {
                const int iu = i - iu0;
                v_im1 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(iu - 1, nlon), nlat, lane_width);
                v_i = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(iu, nlon), nlat, lane_width);
                v_ip1 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(iu + 1, nlon), nlat, lane_width);
            }
            const T a1_x = static_cast<T>(0.5) * (v_ip1 + v_im1) - v_i;
            const T b1_x = static_cast<T>(0.5) * (v_ip1 - v_im1);
            q_x[cell_off] = q_center + (ru * (a1_x * ru + b1_x) + v_i - v_0);

            w0_m1 = w0_0;
            w0_0 = w0_p1;
            v_m2 = v_m1;
            v_m1 = v_0;
            v_0 = v_p1;
            v_p1 = v_p2;
            v_p2 = v_p3;
        }
        dq[row_base + (nlon - 1) * lane_width] = prev_q_delp + (prev_flux - flux_0);
        return;
    }

    T flux_0 = static_cast<T>(0);
    T prev_flux = static_cast<T>(0);
    T prev_q_delp = static_cast<T>(0);
    for (int i = 0; i < nlon; ++i) {
        const int cell_off = row_base + i * lane_width;
        const T q_center = q[cell_off];
        const T ua_value = ua[scalar_row + i];

        T qqu_value;
        if (!local_courant) {
            const int iu0 = static_cast<int>(ua_value);
            const T ru = ua_value - static_cast<T>(iu0);
            const int iu = i - iu0;
            const int iu_mod = wmod(iu, nlon);
            const T q_i = q[row_base + iu_mod * lane_width];
            if (ua_value >= static_cast<T>(0)) {
                const int im1 = wmod(iu - 1, nlon);
                qqu_value = q_center + static_cast<T>(0.5) * (
                    q_i + ru * (q[row_base + im1 * lane_width] - q_i) - q_center
                );
            } else {
                const int ip1 = wmod(iu + 1, nlon);
                qqu_value = q_center + static_cast<T>(0.5) * (
                    q_i + ru * (q_i - q[row_base + ip1 * lane_width]) - q_center
                );
            }
        } else {
            const int iu = static_cast<int>(
                static_cast<T>(i + 1) - ua_value
            ) - 1;
            const int iu_mod = wmod(iu, nlon);
            const int ip1 = wmod(iu + 1, nlon);
            qqu_value = q_center + static_cast<T>(0.5) * ua_value * (
                q[row_base + iu_mod * lane_width] - q[row_base + ip1 * lane_width]
            );
        }
        qqu[cell_off] = qqu_value;

        const int iu0 = wnint(ua_value);
        const T ru = static_cast<T>(iu0) - ua_value;
        const int iu_x = i - iu0;
        const T v_im1 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(iu_x - 1, nlon), nlat, lane_width);
        const T v_i = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(iu_x, nlon), nlat, lane_width);
        const T v_ip1 = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, wmod(iu_x + 1, nlon), nlat, lane_width);
        const T v_center = (iu0 == 0)
            ? v_i
            : compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, i, nlat, lane_width);
        const T a1_x = static_cast<T>(0.5) * (v_ip1 + v_im1) - v_i;
        const T b1_x = static_cast<T>(0.5) * (v_ip1 - v_im1);
        q_x[cell_off] = q_center + (ru * (a1_x * ru + b1_x) + v_i - v_center);

        const T c = cx[scalar_row + i];
        T flux_i;
        if (local_courant) {
            const int iu = wmod(
                static_cast<int>(static_cast<T>(i + 1) - c) - 1,
                nlon
            );
            const T v_iu = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, iu, nlat, lane_width);
            if (edge_row) {
                flux_i = v_iu;
            } else {
                const T sign_value = c >= static_cast<T>(0)
                    ? static_cast<T>(1) : static_cast<T>(-1);
                const T w0_iu = zonal_slope_from_q(
                    q, va, level_base, scalar_row, row_stride, j, iu, nlat, nlon, lane_width, r24
                );
                flux_i = v_iu + w0_iu * (sign_value - c);
            }
            flux_i *= xmass[scalar_row + i];
        } else {
            const int ic = static_cast<int>(c);
            const int isav = i - ic;
            const int iu = wmod(
                static_cast<int>(static_cast<T>(i + 1) - c) - 1,
                nlon
            );
            const T rc = c - static_cast<T>(ic);
            const T sign_value = rc >= static_cast<T>(0)
                ? static_cast<T>(1) : static_cast<T>(-1);
            const T v_iu = compute_qqv_at(q, va, level_base, scalar_row, row_stride, j, iu, nlat, lane_width);
            T value;
            if (edge_row) {
                value = rc * v_iu;
            } else {
                const T w0_iu = zonal_slope_from_q(
                    q, va, level_base, scalar_row, row_stride, j, iu, nlat, nlon, lane_width, r24
                );
                value = rc * (v_iu + w0_iu * (sign_value - rc));
            }
            if (c > static_cast<T>(1)) {
                for (int ix = isav; ix < i; ++ix) {
                    value += compute_qqv_at(
                        q, va, level_base, scalar_row, row_stride, j, wmod(ix, nlon), nlat, lane_width
                    );
                }
            } else if (c < static_cast<T>(-1)) {
                for (int ix = i; ix < isav; ++ix) {
                    value -= compute_qqv_at(
                        q, va, level_base, scalar_row, row_stride, j, wmod(ix, nlon), nlat, lane_width
                    );
                }
            }
            flux_i = pu[scalar_row + i] * value;
        }
        const T curr_q_delp = q_center * delp1[scalar_row + i];
        if (i == 0) {
            flux_0 = flux_i;
        } else {
            dq[row_base + (i - 1) * lane_width] = prev_q_delp + (prev_flux - flux_i);
        }
        prev_q_delp = curr_q_delp;
        prev_flux = flux_i;
    }
    dq[row_base + (nlon - 1) * lane_width] = prev_q_delp + (prev_flux - flux_0);
}

template <typename T>
__global__ void tpcore_horizontal_cross_poles(
    T* __restrict__ q,
    const T* __restrict__ qqu,
    const T* __restrict__ va,
    int tracer_count,
    int nlev,
    int nlat,
    int nlon,
    int lane_width
) {
    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int lane = work % lane_width;
    const int level = work / lane_width;
    const int active_tracer = block * lane_width + lane;
    if (level >= nlev || active_tracer >= tracer_count) {
        return;
    }
    const int horizontal = nlat * nlon;
    const int level_base = ((block * nlev + level) * horizontal) * lane_width + lane;
    const int row_stride = nlon * lane_width;
    const int scalar_offset = level * horizontal;

    T south = static_cast<T>(0);
    T north = static_cast<T>(0);
    for (int i = 0; i < nlon; ++i) {
        const int col_base = level_base + i * lane_width;

        int j = 1;
        T va_value = va[scalar_offset + j * nlon + i];
        int jv0 = wnint(va_value);
        T rv = static_cast<T>(jv0) - va_value;
        int jv = j - jv0;
        int jm1 = jv - 1;
        int jp1 = jv + 1;
        T q_j = (jv >= 0 && jv < nlat)
            ? qqu[col_base + jv * row_stride] : static_cast<T>(0);
        T q_jp1 = (jp1 >= 0 && jp1 < nlat)
            ? qqu[col_base + jp1 * row_stride] : static_cast<T>(0);
        T q_jm1 = (jm1 >= 0 && jm1 < nlat)
            ? qqu[col_base + jm1 * row_stride] : static_cast<T>(0);
        T a1 = static_cast<T>(0.5) * (q_jp1 + q_jm1) - q_j;
        T b1 = static_cast<T>(0.5) * (q_jp1 - q_jm1);
        south += rv * (a1 * rv + b1) + q_j - qqu[col_base + j * row_stride];

        j = nlat - 2;
        va_value = va[scalar_offset + j * nlon + i];
        jv0 = wnint(va_value);
        rv = static_cast<T>(jv0) - va_value;
        jv = j - jv0;
        jm1 = jv - 1;
        jp1 = jv + 1;
        q_j = (jv >= 0 && jv < nlat)
            ? qqu[col_base + jv * row_stride] : static_cast<T>(0);
        q_jp1 = (jp1 >= 0 && jp1 < nlat)
            ? qqu[col_base + jp1 * row_stride] : static_cast<T>(0);
        q_jm1 = (jm1 >= 0 && jm1 < nlat)
            ? qqu[col_base + jm1 * row_stride] : static_cast<T>(0);
        a1 = static_cast<T>(0.5) * (q_jp1 + q_jm1) - q_j;
        b1 = static_cast<T>(0.5) * (q_jp1 - q_jm1);
        north += rv * (a1 * rv + b1) + q_j - qqu[col_base + j * row_stride];
    }
    south /= static_cast<T>(nlon);
    north /= static_cast<T>(nlon);
    const int row0 = level_base;
    const int row1 = level_base + row_stride;
    const int rown2 = level_base + (nlat - 2) * row_stride;
    const int rown1 = level_base + (nlat - 1) * row_stride;
    for (int i = 0; i < nlon; ++i) {
        const int off = i * lane_width;
        q[row0 + off] += south;
        q[row1 + off] += south;
        q[rown2 + off] += north;
        q[rown1 + off] += north;
    }
}

template <typename T>
__global__ void tpcore_horizontal_meridional_fused(
    T* __restrict__ q,
    T* __restrict__ dq,
    const T* __restrict__ qqu,
    T* __restrict__ q_x,
    const T* __restrict__ ymass,
    const T* __restrict__ cy,
    const T* __restrict__ va,
    const T* __restrict__ geofac,
    int tracer_count,
    int nlev,
    int nlat,
    int nlon,
    int lane_width
) {
    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int lane = work % lane_width;
    const int column = work / lane_width;
    const int active_tracer = block * lane_width + lane;
    if (column >= nlev * nlon || active_tracer >= tracer_count || nlat > WOMBAT_MAX_LAT) {
        return;
    }
    const int i = column % nlon;
    const int level = column / nlon;
    const int horizontal = nlat * nlon;
    const int row_stride = nlon * lane_width;
    const int col_base = (
        ((block * nlev + level) * nlat) * nlon + i
    ) * lane_width + lane;
    const int scalar_offset = level * horizontal + i;

    const int j1p = 2;
    const int j2p = nlat - 3;
    const T r13 = static_cast<T>(1) / static_cast<T>(3);
    const T r23 = static_cast<T>(2) / static_cast<T>(3);
    const T r24 = static_cast<T>(1) / static_cast<T>(24);

    const T q_0 = qqu[col_base];
    T q_jm1 = qqu[col_base + row_stride];
    T q_j = qqu[col_base + 2 * row_stride];
    T q_jp1 = qqu[col_base + 3 * row_stride];
    T q_jp2 = 4 < nlat ? qqu[col_base + 4 * row_stride] : static_cast<T>(0);

    const T w0_0 = static_cast<T>(0);
    T w0_jm1 = ppm_slope(static_cast<T>(0), q_0, q_jm1, q_j, q_jp1, r24);
    T w0_j = 2 < nlat - 1
        ? ppm_slope(q_0, q_jm1, q_j, q_jp1, q_jp2, r24)
        : static_cast<T>(0);

    T prev_w1;
    T prev_w2;
    T prev_a6;
    ppm_cell(
        q_0, q_jm1, q_j, w0_0, w0_jm1, w0_j, r13,
        prev_w1, prev_w2, prev_a6
    );

    T prev_flux = static_cast<T>(0);
    for (int j = j1p; j <= j2p + 1; ++j) {
        const T q_jp3 = j + 3 < nlat
            ? qqu[col_base + (j + 3) * row_stride] : static_cast<T>(0);
        const T w0_jp1 = (j + 1 < nlat - 1)
            ? ppm_slope(q_jm1, q_j, q_jp1, q_jp2, q_jp3, r24)
            : static_cast<T>(0);

        T curr_w1;
        T curr_w2;
        T curr_a6;
        ppm_cell(
            q_jm1, q_j, q_jp1, w0_jm1, w0_j, w0_jp1, r13,
            curr_w1, curr_w2, curr_a6
        );

        const int scalar_idx = scalar_offset + j * nlon;
        if (j <= j2p) {
            const T va_value = va[scalar_idx];
            const int jv0 = wnint(va_value);
            const T rv = static_cast<T>(jv0) - va_value;
            T u_jm1;
            T u_j;
            T u_jp1;
            if (jv0 == 0) {
                u_jm1 = q_jm1;
                u_j = q_j;
                u_jp1 = q_jp1;
            } else {
                const int jv = j - jv0;
                const int jm1 = jv - 1;
                const int jp1 = jv + 1;
                u_j = (jv >= 0 && jv < nlat)
                    ? qqu[col_base + jv * row_stride] : static_cast<T>(0);
                u_jp1 = (jp1 >= 0 && jp1 < nlat)
                    ? qqu[col_base + jp1 * row_stride] : static_cast<T>(0);
                u_jm1 = (jm1 >= 0 && jm1 < nlat)
                    ? qqu[col_base + jm1 * row_stride] : static_cast<T>(0);
            }
            const T a1_y = static_cast<T>(0.5) * (u_jp1 + u_jm1) - u_j;
            const T b1_y = static_cast<T>(0.5) * (u_jp1 - u_jm1);
            const int cell_idx = col_base + j * row_stride;
            q[cell_idx] = q_x[cell_idx] + (rv * (a1_y * rv + b1_y) + u_j - q_j);
        }

        const T c = cy[scalar_idx];
        T flux_j;
        if (c > static_cast<T>(0)) {
            flux_j = prev_w2 + static_cast<T>(0.5) * c * (
                prev_w1 - prev_w2 +
                prev_a6 * (static_cast<T>(1) - r23 * c)
            );
        } else {
            flux_j = curr_w1 - static_cast<T>(0.5) * c * (
                curr_w2 - curr_w1 +
                curr_a6 * (static_cast<T>(1) + r23 * c)
            );
        }
        flux_j *= ymass[scalar_idx];

        if (j == j1p) {
            q_x[col_base] = flux_j;
        } else if (j == j2p + 1) {
            q_x[col_base + (nlat - 1) * row_stride] = flux_j;
        }
        if (j > j1p) {
            dq[col_base + (j - 1) * row_stride] +=
                (prev_flux - flux_j) * geofac[j - 1];
        }
        prev_flux = flux_j;

        prev_w1 = curr_w1;
        prev_w2 = curr_w2;
        prev_a6 = curr_a6;
        w0_jm1 = w0_j;
        w0_j = w0_jp1;
        q_jm1 = q_j;
        q_j = q_jp1;
        q_jp1 = q_jp2;
        q_jp2 = q_jp3;
    }
}

template <typename T>
__global__ void tpcore_horizontal_finalize_poles(
    T* __restrict__ dq,
    const T* __restrict__ q_x,
    T geofac_pc,
    int tracer_count,
    int nlev,
    int nlat,
    int nlon,
    int lane_width
) {
    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int lane = work % lane_width;
    const int level = work / lane_width;
    const int active_tracer = block * lane_width + lane;
    if (level >= nlev || active_tracer >= tracer_count) {
        return;
    }
    const int level_base = ((block * nlev + level) * nlat * nlon) * lane_width + lane;
    const int row_stride = nlon * lane_width;
    const int south_flux_row = level_base;
    const int north_flux_row = level_base + (nlat - 1) * row_stride;
    T sumsp = static_cast<T>(0);
    T sumnp = static_cast<T>(0);
    for (int i = 0; i < nlon; ++i) {
        const int off = i * lane_width;
        sumsp += q_x[south_flux_row + off];
        sumnp += q_x[north_flux_row + off];
    }
    const int row0 = level_base;
    const int row1 = level_base + row_stride;
    const int rown2 = level_base + (nlat - 2) * row_stride;
    const int rown1 = level_base + (nlat - 1) * row_stride;
    const T dq_sp = dq[row0] - sumsp / static_cast<T>(nlon) * geofac_pc;
    const T dq_np = dq[rown1] + sumnp / static_cast<T>(nlon) * geofac_pc;
    for (int i = 0; i < nlon; ++i) {
        const int off = i * lane_width;
        dq[row0 + off] = dq_sp;
        dq[row1 + off] = dq_sp;
        dq[rown2 + off] = dq_np;
        dq[rown1 + off] = dq_np;
    }
}

template <typename T>
__global__ void tpcore_prepare_vertical_coefficients(
    const T* __restrict__ delp1,
    const T* __restrict__ delp2,
    T* __restrict__ slope_s1,
    T* __restrict__ slope_s2,
    T* __restrict__ al_w_dpi,
    T* __restrict__ al_w_dcm1,
    T* __restrict__ al_w_dck,
    T* __restrict__ inv_delp2,
    T* __restrict__ top_inv_fac2,
    T* __restrict__ top_ratio,
    T* __restrict__ top_inv_dlp01,
    T* __restrict__ bottom_ratio,
    int nlev,
    int nlat,
    int nlon
) {
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int ncol = nlat * nlon;
    const int work_size = nlev * ncol;
    if (work >= work_size) {
        return;
    }
    const int k = work / ncol;
    const int col = work % ncol;

    inv_delp2[work] = static_cast<T>(1) / delp2[work];

    if (k >= 1 && k < nlev - 1) {
        const T dlp_km1 = delp1[(k - 1) * ncol + col];
        const T dlp_k = delp1[k * ncol + col];
        const T dlp_kp1 = delp1[(k + 1) * ncol + col];
        const T c0 = dlp_k / (dlp_km1 + dlp_k + dlp_kp1);
        const T c1 = (dlp_km1 + static_cast<T>(0.5) * dlp_k) / (dlp_kp1 + dlp_k);
        const T c2 = (dlp_kp1 + static_cast<T>(0.5) * dlp_k) / (dlp_km1 + dlp_k);
        slope_s1[work] = c0 * c1;
        slope_s2[work] = c0 * c2;
    }

    if (k >= 2 && k < nlev - 1) {
        const T dlp_km2 = delp1[(k - 2) * ncol + col];
        const T dlp_km1 = delp1[(k - 1) * ncol + col];
        const T dlp_k = delp1[k * ncol + col];
        const T dlp_kp1 = delp1[(k + 1) * ncol + col];
        const T c2 = static_cast<T>(2) /
            (dlp_km2 + dlp_km1 + dlp_k + dlp_kp1);
        const T a1 = (dlp_km2 + dlp_km1) /
            (static_cast<T>(2) * dlp_km1 + dlp_k);
        const T a2 = (dlp_k + dlp_kp1) /
            (static_cast<T>(2) * dlp_k + dlp_km1);
        const T frac = dlp_km1 / (dlp_km1 + dlp_k);
        al_w_dpi[work] = frac + c2 * dlp_k * frac * (a1 - a2);
        al_w_dcm1[work] = c2 * dlp_k * a2;
        al_w_dck[work] = c2 * dlp_km1 * a1;
    }

    if (k == 0) {
        const T dlp0 = delp1[col];
        const T dlp1_value = delp1[ncol + col];
        const T dlp2_value = delp1[2 * ncol + col];
        const T fac2 = (dlp1_value + dlp2_value) *
            (dlp0 + dlp1_value + dlp2_value);
        top_inv_fac2[col] = static_cast<T>(3) / fac2;
        top_ratio[col] = (dlp1_value + dlp2_value) /
            (dlp0 + dlp1_value);
        top_inv_dlp01[col] = static_cast<T>(2) / (dlp0 + dlp1_value);

        const T dlp_last = delp1[(nlev - 1) * ncol + col];
        const T dlp_prev = delp1[(nlev - 2) * ncol + col];
        bottom_ratio[col] = (dlp_last * dlp_last) /
            ((dlp_last + dlp_prev) * (
                static_cast<T>(2) * dlp_last + dlp_prev
            ));
    }
}

template <typename T, bool UsePreparedCoefficients>
__device__ __forceinline__ T vertical_slope_at(
    int k,
    int col,
    int ncol,
    T q_prev,
    T q_center,
    T q_next,
    const T* __restrict__ delp1,
    const T* __restrict__ slope_s1,
    const T* __restrict__ slope_s2
) {
    const T dpi_km1 = q_center - q_prev;
    const T dpi_k = q_next - q_center;
    T tmp;
    if (UsePreparedCoefficients) {
        const int p_idx = k * ncol + col;
        tmp = slope_s1[p_idx] * dpi_k + slope_s2[p_idx] * dpi_km1;
    } else {
        const T dlp_km1 = delp1[(k - 1) * ncol + col];
        const T dlp_k = delp1[k * ncol + col];
        const T dlp_kp1 = delp1[(k + 1) * ncol + col];
        const T c0 = dlp_k / (dlp_km1 + dlp_k + dlp_kp1);
        const T c1 = (dlp_km1 + static_cast<T>(0.5) * dlp_k) / (dlp_kp1 + dlp_k);
        const T c2 = (dlp_kp1 + static_cast<T>(0.5) * dlp_k) / (dlp_km1 + dlp_k);
        tmp = c0 * (c1 * dpi_k + c2 * dpi_km1);
    }
    const T qmax = wmax3(q_prev, q_center, q_next) - q_center;
    const T qmin = q_center - wmin3(q_prev, q_center, q_next);
    const T bounded = wmin(wabs(tmp), wmin(qmax, qmin));
    return tmp >= static_cast<T>(0) ? bounded : -bounded;
}

template <typename T, bool UsePreparedCoefficients>
__device__ __forceinline__ T vertical_al_at(
    int k,
    int col,
    int ncol,
    T q_km1,
    T q_k,
    T dc_km1,
    T dc_k,
    const T* __restrict__ delp1,
    const T* __restrict__ al_w_dpi,
    const T* __restrict__ al_w_dcm1,
    const T* __restrict__ al_w_dck
) {
    const T dpi_km1 = q_k - q_km1;
    if (UsePreparedCoefficients) {
        const int p_idx = k * ncol + col;
        return q_km1 + al_w_dpi[p_idx] * dpi_km1
            + al_w_dcm1[p_idx] * dc_km1
            - al_w_dck[p_idx] * dc_k;
    }
    const T dlp_km2 = delp1[(k - 2) * ncol + col];
    const T dlp_km1 = delp1[(k - 1) * ncol + col];
    const T dlp_k = delp1[k * ncol + col];
    const T dlp_kp1 = delp1[(k + 1) * ncol + col];
    const T c2 = static_cast<T>(2) / (dlp_km2 + dlp_km1 + dlp_k + dlp_kp1);
    const T a1_value = (dlp_km2 + dlp_km1) / (static_cast<T>(2) * dlp_km1 + dlp_k);
    const T a2_value = (dlp_k + dlp_kp1) / (static_cast<T>(2) * dlp_k + dlp_km1);
    const T c1_value = dpi_km1 * dlp_km1 / (dlp_km1 + dlp_k);
    return q_km1 + c1_value + c2 * (
        dlp_k * (
            c1_value * (a1_value - a2_value) + a2_value * dc_km1
        ) - dlp_km1 * a1_value * dc_k
    );
}

template <typename T>
__device__ __forceinline__ void vertical_limit_endpoint(
    T qa,
    T dca,
    T& al_k,
    T& ar_k,
    T& a6_out
) {
    T a6_value = static_cast<T>(3) * (qa + qa - (al_k + ar_k));
    if (dca == static_cast<T>(0)) {
        a6_value = static_cast<T>(0);
        al_k = qa;
        ar_k = qa;
    } else {
        const T da1 = ar_k - al_k;
        const T da2 = da1 * da1;
        const T a6da = a6_value * da1;
        if (a6da < -da2) {
            a6_value = static_cast<T>(3) * (al_k - qa);
            ar_k = al_k - a6_value;
        } else if (a6da > da2) {
            a6_value = static_cast<T>(3) * (ar_k - qa);
            al_k = ar_k - a6_value;
        }
    }
    a6_out = a6_value;
}

template <typename T>
__device__ __forceinline__ void vertical_limit_interior(
    T q_km2,
    T q_km1,
    T q_k,
    T q_kp1,
    T q_kp2,
    T& al_k,
    T& ar_k,
    T& a6_out
) {
    const T dpi_km2 = q_km1 - q_km2;
    const T dpi_km1 = q_k - q_km1;
    const T dpi_k = q_kp1 - q_k;
    const T dpi_kp1 = q_kp2 - q_kp1;
    const T dc2_km1 = dpi_km1 - dpi_km2;
    const T dc2_kp1 = dpi_kp1 - dpi_k;

    T qmp = q_k + static_cast<T>(2) * dpi_km1;
    T lac = q_k + static_cast<T>(1.5) * dc2_km1 + static_cast<T>(0.5) * dpi_km1;
    T qmin = wmin3(q_k, qmp, lac);
    T qmax = wmax3(q_k, qmp, lac);
    ar_k = wmax(qmin, wmin(qmax, ar_k));

    qmp = q_k - static_cast<T>(2) * dpi_k;
    lac = q_k + static_cast<T>(1.5) * dc2_kp1 - static_cast<T>(0.5) * dpi_k;
    qmin = wmin3(q_k, qmp, lac);
    qmax = wmax3(q_k, qmp, lac);
    al_k = wmax(qmin, wmin(qmax, al_k));

    a6_out = static_cast<T>(3) * (q_k + q_k - (ar_k + al_k));
}

template <typename T, bool UsePreparedCoefficients>
__device__ __forceinline__ void vertical_write_level(
    T* __restrict__ dq,
    const T* __restrict__ delp2,
    const T* __restrict__ inv_delp2,
    int level,
    int lat,
    int nlat,
    int col,
    int ncol,
    int tracer_base,
    int tracer_level_stride,
    int tracer_row_stride,
    int finalize_output,
    T value
) {
    const int idx = tracer_base + level * tracer_level_stride;
    if (finalize_output) {
        if (UsePreparedCoefficients) {
            value *= inv_delp2[level * ncol + col];
        } else {
            value /= delp2[level * ncol + col];
        }
        if (value < static_cast<T>(0)) {
            value = static_cast<T>(1.0e-26);
        }
        dq[idx] = value;
        if (lat == 0) {
            dq[idx + tracer_row_stride] = value;
        } else if (lat == nlat - 1) {
            dq[idx - tracer_row_stride] = value;
        }
    } else {
        dq[idx] = value;
    }
}

template <typename T, bool UsePreparedCoefficients>
__global__ void tpcore_vertical(
    const T* __restrict__ q,
    T* __restrict__ dq,
    const T* __restrict__ delp1,
    const T* __restrict__ delp2,
    const T* __restrict__ wz,
    const T* __restrict__ normalized_vertical_courant,
    const T* __restrict__ slope_s1,
    const T* __restrict__ slope_s2,
    const T* __restrict__ al_w_dpi,
    const T* __restrict__ al_w_dcm1,
    const T* __restrict__ al_w_dck,
    const T* __restrict__ inv_delp2,
    const T* __restrict__ top_inv_fac2,
    const T* __restrict__ top_ratio,
    const T* __restrict__ top_inv_dlp01,
    const T* __restrict__ bottom_ratio,
    int fill,
    int finalize_output,
    int tracer_count,
    int nlev,
    int nlat,
    int nlon,
    int lane_width
) {
    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int ncol = nlat * nlon;
    const int lane = work % lane_width;
    const int col = work / lane_width;
    const int active_tracer = block * lane_width + lane;
    if (col >= ncol || active_tracer >= tracer_count || nlev > WOMBAT_MAX_LEV || nlev < 5) {
        return;
    }
    const int lat = col / nlon;
    if (lat == 1 || lat == nlat - 2) {
        return;
    }

    const int tracer_level_stride = ncol * lane_width;
    const int tracer_row_stride = nlon * lane_width;
    const int tracer_base = (
        block * nlev * ncol + col
    ) * lane_width + lane;

    const T r13 = static_cast<T>(1) / static_cast<T>(3);
    const T r23 = static_cast<T>(2) / static_cast<T>(3);
    const bool do_fill = fill != 0 && lat >= 2 && lat <= nlat - 3;

    const T q0 = q[tracer_base];
    const T q1 = q[tracer_base + tracer_level_stride];
    const T q2 = q[tracer_base + 2 * tracer_level_stride];
    const T q3 = q[tracer_base + 3 * tracer_level_stride];
    const T q4 = q[tracer_base + 4 * tracer_level_stride];

    const T dc1 = vertical_slope_at<T, UsePreparedCoefficients>(
        1, col, ncol, q0, q1, q2, delp1, slope_s1, slope_s2
    );
    T dc_m = vertical_slope_at<T, UsePreparedCoefficients>(
        2, col, ncol, q1, q2, q3, delp1, slope_s1, slope_s2
    );
    T dc_mp1 = vertical_slope_at<T, UsePreparedCoefficients>(
        3, col, ncol, q2, q3, q4, delp1, slope_s1, slope_s2
    );

    const T dlp0 = delp1[col];
    const T dlp1_value = delp1[ncol + col];
    const T dpi0 = q1 - q0;
    const T dpi1 = q2 - q1;
    T aa;
    T bb;
    if (UsePreparedCoefficients) {
        const T fac1 = dpi1 - dpi0 * top_ratio[col];
        aa = fac1 * top_inv_fac2[col];
        bb = dpi0 * top_inv_dlp01[col];
    } else {
        const T dlp2_value = delp1[2 * ncol + col];
        const T fac2 = (dlp1_value + dlp2_value) * (dlp0 + dlp1_value + dlp2_value);
        const T top_ratio_value = (dlp1_value + dlp2_value) / (dlp0 + dlp1_value);
        const T fac1 = dpi1 - dpi0 * top_ratio_value;
        aa = static_cast<T>(3) * fac1 / fac2;
        bb = static_cast<T>(2) * dpi0 / (dlp0 + dlp1_value);
    }
    bb -= r23 * aa * (static_cast<T>(2) * dlp0 + dlp1_value);
    T al_0 = q0 - dlp0 * (r13 * aa * dlp0 + static_cast<T>(0.5) * bb);
    const T al_1 = dlp0 * (aa * dlp0 + bb) + al_0;
    T dca_top;
    if (q0 * al_0 <= static_cast<T>(0)) {
        al_0 = static_cast<T>(0);
        dca_top = static_cast<T>(0);
    } else {
        dca_top = q0 - al_0;
    }

    T bottom_ratio_value;
    if (UsePreparedCoefficients) {
        bottom_ratio_value = bottom_ratio[col];
    } else {
        const T dlp_last = delp1[(nlev - 1) * ncol + col];
        const T dlp_prev = delp1[(nlev - 2) * ncol + col];
        bottom_ratio_value = (dlp_last * dlp_last) /
            ((dlp_last + dlp_prev) * (static_cast<T>(2) * dlp_last + dlp_prev));
    }

    T raw_al_m = vertical_al_at<T, UsePreparedCoefficients>(
        2, col, ncol, q1, q2, dc1, dc_m,
        delp1, al_w_dpi, al_w_dcm1, al_w_dck
    );
    T raw_al_mp1 = vertical_al_at<T, UsePreparedCoefficients>(
        3, col, ncol, q2, q3, dc_m, dc_mp1,
        delp1, al_w_dpi, al_w_dcm1, al_w_dck
    );

    T al_prev = al_0;
    T ar_prev = al_1;
    T a6_prev;
    vertical_limit_endpoint(q0, dca_top, al_prev, ar_prev, a6_prev);

    T al_curr = al_1;
    T ar_curr = raw_al_m;
    T a6_curr;
    vertical_limit_endpoint(q1, dc1, al_curr, ar_curr, a6_curr);

    T courant = normalized_vertical_courant[col];
    T prev_flux;
    if (courant > static_cast<T>(0)) {
        const T value = ar_prev + static_cast<T>(0.5) * courant * (
            al_prev - ar_prev + a6_prev * (static_cast<T>(1) - r23 * courant)
        );
        prev_flux = wz[col] * value;
    } else {
        const T value = al_curr + static_cast<T>(0.5) * courant * (
            al_curr - ar_curr - a6_curr * (static_cast<T>(1) + r23 * courant)
        );
        prev_flux = wz[col] * value;
    }

    T dq_prev = dq[tracer_base] - prev_flux;
    T carry = static_cast<T>(0);
    if (do_fill && dq_prev < static_cast<T>(0)) {
        carry = dq_prev;
        dq_prev = static_cast<T>(0);
    }

    al_prev = al_curr;
    ar_prev = ar_curr;
    a6_prev = a6_curr;

    T q_mm2 = q0;
    T q_mm1 = q1;
    T q_m = q2;
    T q_mp1 = q3;
    T q_mp2 = q4;

    for (int k = 1; k < nlev - 1; ++k) {
        const int m = k + 1;
        if (m <= nlev - 3) {
            al_curr = raw_al_m;
            ar_curr = raw_al_mp1;
            vertical_limit_interior(
                q_mm2, q_mm1, q_m, q_mp1, q_mp2,
                al_curr, ar_curr, a6_curr
            );
        } else if (m == nlev - 2) {
            const T fac1b = (q_mp1 - q_m) * bottom_ratio_value;
            al_curr = raw_al_m;
            ar_curr = q_mp1 - (fac1b + fac1b);
            vertical_limit_endpoint(q_m, dc_m, al_curr, ar_curr, a6_curr);
        } else {
            const T fac1b = (q_m - q_mm1) * bottom_ratio_value;
            ar_curr = q_m + fac1b;
            al_curr = q_m - (fac1b + fac1b);
            if (q_m * ar_curr <= static_cast<T>(0)) {
                ar_curr = static_cast<T>(0);
            }
            const T dca_bottom = ar_curr - q_m;
            vertical_limit_endpoint(q_m, dca_bottom, al_curr, ar_curr, a6_curr);
        }

        courant = normalized_vertical_courant[k * ncol + col];
        T value;
        if (courant > static_cast<T>(0)) {
            value = ar_prev + static_cast<T>(0.5) * courant * (
                al_prev - ar_prev + a6_prev * (static_cast<T>(1) - r23 * courant)
            );
        } else {
            value = al_curr + static_cast<T>(0.5) * courant * (
                al_curr - ar_curr - a6_curr * (static_cast<T>(1) + r23 * courant)
            );
        }
        const T flux = wz[k * ncol + col] * value;

        T dq_curr = dq[tracer_base + k * tracer_level_stride] +
            (prev_flux - flux);
        dq_curr += carry;
        carry = static_cast<T>(0);
        if (do_fill && dq_curr < static_cast<T>(0)) {
            const T qly = -dq_curr;
            const T dup = wmin(qly, dq_prev);
            dq_prev -= dup;
            carry = dup - qly;
            dq_curr = static_cast<T>(0);
        }
        vertical_write_level<T, UsePreparedCoefficients>(
            dq, delp2, inv_delp2, k - 1, lat, nlat, col, ncol,
            tracer_base, tracer_level_stride, tracer_row_stride,
            finalize_output, dq_prev
        );
        dq_prev = dq_curr;
        prev_flux = flux;

        al_prev = al_curr;
        ar_prev = ar_curr;
        a6_prev = a6_curr;

        const T q_next = m + 3 < nlev
            ? q[tracer_base + (m + 3) * tracer_level_stride]
            : static_cast<T>(0);
        q_mm2 = q_mm1;
        q_mm1 = q_m;
        q_m = q_mp1;
        q_mp1 = q_mp2;
        q_mp2 = q_next;

        dc_m = dc_mp1;
        raw_al_m = raw_al_mp1;
        if (m + 2 <= nlev - 2) {
            dc_mp1 = vertical_slope_at<T, UsePreparedCoefficients>(
                m + 2, col, ncol, q_m, q_mp1, q_mp2,
                delp1, slope_s1, slope_s2
            );
            raw_al_mp1 = vertical_al_at<T, UsePreparedCoefficients>(
                m + 2, col, ncol, q_m, q_mp1, dc_m, dc_mp1,
                delp1, al_w_dpi, al_w_dcm1, al_w_dck
            );
        }
    }

    T dq_last = dq[tracer_base + (nlev - 1) * tracer_level_stride] + prev_flux;
    dq_last += carry;
    if (do_fill && dq_last < static_cast<T>(0)) {
        const T qly = -dq_last;
        const T dup = wmin(qly, dq_prev);
        dq_prev -= dup;
        dq_last = static_cast<T>(0);
    }
    vertical_write_level<T, UsePreparedCoefficients>(
        dq, delp2, inv_delp2, nlev - 2, lat, nlat, col, ncol,
        tracer_base, tracer_level_stride, tracer_row_stride,
        finalize_output, dq_prev
    );
    vertical_write_level<T, UsePreparedCoefficients>(
        dq, delp2, inv_delp2, nlev - 1, lat, nlat, col, ncol,
        tracer_base, tracer_level_stride, tracer_row_stride,
        finalize_output, dq_last
    );
}
