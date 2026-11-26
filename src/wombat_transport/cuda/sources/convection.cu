template <typename T>
__global__ void prepare_convection_columns(
    const T* __restrict__ cmfmc,
    const T* __restrict__ delp_hpa,
    const T* __restrict__ delp_dry,
    const T* __restrict__ bmass,
    const T* __restrict__ dqrcu,
    const T* __restrict__ reevapcn,
    int reconstruct_conv_precip_flux,
    T internal_dt_s,
    int* __restrict__ col_cloud_base,
    int* __restrict__ col_min_active,
    int* __restrict__ col_mixes_below,
    int* __restrict__ col_has_convection,
    T* __restrict__ col_mass_below,
    T* __restrict__ col_cmfmc_base,
    T* __restrict__ col_inv_denom,
    T* __restrict__ col_inv_denom_qc,
    T* __restrict__ dt_over_bmass,
    int nlev,
    int nlat,
    int nlon
) {
    const int col = blockDim.x * blockIdx.x + threadIdx.x;
    const int ncol = nlat * nlon;
    if (col >= ncol) {
        return;
    }

    const int bottom = nlev - 1;
    const T tiny = static_cast<T>(1.0e-14);

    int cloud_base = bottom;
    for (int level = bottom; level >= 0; --level) {
        const int center = level * ncol + col;
        T dqrcu_value = static_cast<T>(0);
        if (reconstruct_conv_precip_flux) {
            if (level == 0) {
                dqrcu_value = dqrcu[center] + reevapcn[center];
            } else if (level < bottom) {
                const int previous = (level - 1) * ncol + col;
                dqrcu_value = dqrcu[center] +
                    (reevapcn[center] * delp_hpa[center] -
                     reevapcn[previous] * delp_hpa[previous]) /
                    delp_hpa[center];
            }
        } else {
            dqrcu_value = dqrcu[center];
        }
        if (dqrcu_value > static_cast<T>(0)) {
            cloud_base = level;
            break;
        }
    }

    const bool mixes_below =
        cloud_base < bottom &&
        cmfmc[(cloud_base + 1) * ncol + col] > tiny;
    T mass_below = static_cast<T>(0);
    T cmfmc_base = static_cast<T>(0);
    T inv_denominator = static_cast<T>(1);
    T inv_denom_qc = static_cast<T>(1);
    if (mixes_below) {
        T denominator = static_cast<T>(0);
        for (int level = cloud_base + 1; level < nlev; ++level) {
            const int center = level * ncol + col;
            denominator += delp_dry[center];
            mass_below += bmass[center];
        }
        if (denominator <= static_cast<T>(0)) {
            denominator = static_cast<T>(1);
        }
        cmfmc_base = cmfmc[(cloud_base + 1) * ncol + col];
        const T denom_qc = mass_below + cmfmc_base * internal_dt_s;
        inv_denominator = static_cast<T>(1) / denominator;
        inv_denom_qc = static_cast<T>(1) / denom_qc;
    }

    int min_active = cloud_base + 1;
    for (int level = 1; level <= cloud_base; ++level) {
        const int center = level * ncol + col;
        const T cmfmc_below = level == bottom
            ? static_cast<T>(0)
            : cmfmc[(level + 1) * ncol + col];
        if (cmfmc_below > tiny || cmfmc[center] > tiny) {
            min_active = level;
            break;
        }
    }

    const int has_conv = (mixes_below || (min_active <= cloud_base)) ? 1 : 0;
    col_cloud_base[col] = cloud_base;
    col_min_active[col] = min_active;
    col_mixes_below[col] = mixes_below ? 1 : 0;
    col_has_convection[col] = has_conv;
    col_mass_below[col] = mass_below;
    col_cmfmc_base[col] = cmfmc_base;
    col_inv_denom[col] = inv_denominator;
    col_inv_denom_qc[col] = inv_denom_qc;

    if (has_conv) {
        for (int level = min_active; level <= cloud_base; ++level) {
            const int center = level * ncol + col;
            dt_over_bmass[center] = internal_dt_s / bmass[center];
        }
    }
}

template <typename T, bool UseSmem>
__global__ void apply_convection(
    T* __restrict__ tracer,
    T* __restrict__ diag,
    const T* __restrict__ cmfmc,
    const T* __restrict__ dtrain,
    const T* __restrict__ delp_dry,
    const T* __restrict__ dt_over_bmass,
    const T* __restrict__ area,
    const int* __restrict__ col_cloud_base,
    const int* __restrict__ col_min_active,
    const int* __restrict__ col_mixes_below,
    const int* __restrict__ col_has_convection,
    const T* __restrict__ col_mass_below,
    const T* __restrict__ col_cmfmc_base,
    const T* __restrict__ col_inv_denom,
    const T* __restrict__ col_inv_denom_qc,
    int diagnostics,
    int internal_steps,
    T internal_dt_s,
    int tracer_count,
    int nlev,
    int nlat,
    int nlon,
    int lane_width
) {
    extern __shared__ unsigned char smem_raw[];
    T* const s_col = reinterpret_cast<T*>(smem_raw);

    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int ncol = nlat * nlon;
    const int lane = work % lane_width;
    const int col = work / lane_width;
    const int active_tracer = block * lane_width + lane;
    if (col >= ncol || active_tracer >= tracer_count) {
        return;
    }
    if (!col_has_convection[col]) {
        return;
    }

    const int tid = threadIdx.x;
    const int smem_stride = blockDim.x;
    const int level_stride = ncol * lane_width;
    const int col_tracer_base =
        (block * nlev * ncol + col) * lane_width + lane;
    const int bottom = nlev - 1;
    const T tiny = static_cast<T>(1.0e-14);
    const T dns = static_cast<T>(internal_steps);

    const int cloud_base = col_cloud_base[col];
    const int min_active = col_min_active[col];
    const bool mixes_below = col_mixes_below[col] != 0;
    const T mass_below_base = col_mass_below[col];
    const T cmfmc_base = col_cmfmc_base[col];
    const T inv_denominator = col_inv_denom[col];
    const T inv_denom_qc = col_inv_denom_qc[col];

    const int top_read = min_active <= cloud_base ? (min_active - 1) : cloud_base;
    const int top_write = min_active <= cloud_base ? min_active : (cloud_base + 1);
    const int bot_rw = mixes_below ? bottom : cloud_base;

    if (UseSmem) {
        for (int level = top_read; level <= bot_rw; ++level) {
            s_col[level * smem_stride + tid] =
                tracer[col_tracer_base + level * level_stride];
        }
    }

    for (int step = 0; step < internal_steps; ++step) {
        T qc = UseSmem
            ? s_col[cloud_base * smem_stride + tid]
            : tracer[col_tracer_base + cloud_base * level_stride];

        if (mixes_below) {
            T qb_num = static_cast<T>(0);
            for (int level = cloud_base + 1; level < nlev; ++level) {
                const int center = level * ncol + col;
                const T q_lev = UseSmem
                    ? s_col[level * smem_stride + tid]
                    : tracer[col_tracer_base + level * level_stride];
                qb_num += q_lev * delp_dry[center];
            }
            const T qb = qb_num * inv_denominator;
            const T q_base = UseSmem
                ? s_col[cloud_base * smem_stride + tid]
                : tracer[col_tracer_base + cloud_base * level_stride];
            qc = (
                mass_below_base * qb +
                cmfmc_base * q_base * internal_dt_s
            ) * inv_denom_qc;
            for (int level = cloud_base + 1; level < nlev; ++level) {
                if (UseSmem) {
                    s_col[level * smem_stride + tid] = qc;
                } else {
                    tracer[col_tracer_base + level * level_stride] = qc;
                }
            }
        }

        T current = (min_active <= cloud_base)
            ? (UseSmem
                ? s_col[cloud_base * smem_stride + tid]
                : tracer[col_tracer_base + cloud_base * level_stride])
            : static_cast<T>(0);

        for (int level = cloud_base; level >= min_active; --level) {
            const int center = level * ncol + col;
            const T cmfmc_below = level == bottom
                ? static_cast<T>(0)
                : cmfmc[(level + 1) * ncol + col];
            const T q_above = UseSmem
                ? s_col[(level - 1) * smem_stride + tid]
                : tracer[col_tracer_base + (level - 1) * level_stride];

            if (cmfmc_below > tiny) {
                const T cmfmc_current = cmfmc[center];
                const T cmout = cmfmc_current + dtrain[center];
                const T entrn = cmout - cmfmc_below;
                const bool entrains =
                    entrn >= static_cast<T>(0) &&
                    cmout > static_cast<T>(0);
                const T qc_pres = qc;
                T qc_next = qc_pres;
                if (entrains) {
                    qc_next = (
                        cmfmc_below * qc_pres + entrn * current
                    ) / cmout;
                }

                T delq = cmfmc_below * qc_pres;
                const T temp = -(cmfmc_current * qc_next);
                delq += temp;
                qc = qc_next;
                const T upward = cmfmc_current * q_above;
                delq += upward;
                if (diagnostics) {
                    diag[col_tracer_base + level * level_stride] +=
                        (-temp - upward) * area[col] / dns;
                }
                delq -= cmfmc_below * current;
                delq *= dt_over_bmass[center];
                if (current + delq < static_cast<T>(0)) {
                    delq = -current;
                }
                if (UseSmem) {
                    s_col[level * smem_stride + tid] = current + delq;
                } else {
                    tracer[col_tracer_base + level * level_stride] = current + delq;
                }
            } else {
                qc = current;
                const T cmfmc_current = cmfmc[center];
                if (cmfmc_current > tiny) {
                    T delq = -cmfmc_current * qc;
                    delq += cmfmc_current * q_above;
                    delq *= dt_over_bmass[center];
                    if (current + delq < static_cast<T>(0)) {
                        delq = -current;
                    }
                    if (UseSmem) {
                        s_col[level * smem_stride + tid] = current + delq;
                    } else {
                        tracer[col_tracer_base + level * level_stride] = current + delq;
                    }
                }
            }
            current = q_above;
        }
    }

    if (UseSmem) {
        for (int level = top_write; level <= bot_rw; ++level) {
            tracer[col_tracer_base + level * level_stride] =
                s_col[level * smem_stride + tid];
        }
    }
}
