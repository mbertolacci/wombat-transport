template <typename T, bool UseSmem, bool HasFlux>
__global__ void apply_vdiff(
    const T* __restrict__ tracer_in,
    T* __restrict__ tracer_out,
    const T* __restrict__ cch,
    const T* __restrict__ zeh,
    const T* __restrict__ termh,
    const T* __restrict__ dry_mass,
    const T* __restrict__ area_m2,
    const T* __restrict__ cgs,
    const T* __restrict__ kvh,
    const T* __restrict__ potbar,
    const T* __restrict__ rpdel,
    const T* __restrict__ rrho,
    const T* __restrict__ tmp1,
    T dt_s,
    const int* __restrict__ start_level_value,
    const T* __restrict__ surface_flux,
    int* __restrict__ negative_count,
    int ntracer,
    int nlev,
    int nlat,
    int nlon,
    int nlane
) {
    extern __shared__ unsigned char smem_raw[];
    T* const s_col = reinterpret_cast<T*>(smem_raw);

    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int horizontal_size = nlat * nlon;
    const int lane = work % nlane;
    const int horizontal = work / nlane;
    const int active_tracer = block * nlane + lane;
    if (horizontal >= horizontal_size || active_tracer >= ntracer) {
        return;
    }

    const int tid = threadIdx.x;
    const int smem_stride = blockDim.x;
    const int level_stride = horizontal_size * nlane;
    const int tracer_base =
        (block * nlev * horizontal_size + horizontal) * nlane + lane;
    const int last_lev = nlev - 1;
    const int last_idx = tracer_base + last_lev * level_stride;
    const int last_center = last_lev * horizontal_size + horizontal;
    const int penultimate_center = (last_lev - 1) * horizontal_size + horizontal;
    const T tmp1d = static_cast<T>(1) /
        (static_cast<T>(1) + cch[last_center] *
            (static_cast<T>(1) - zeh[penultimate_center]));

    T before_mass = static_cast<T>(0);
    T next_out = static_cast<T>(0);

    if (!HasFlux) {
        const T q0 = tracer_in[tracer_base];
        before_mass = q0 * dry_mass[horizontal];
        T prev_out = q0 * termh[horizontal];
        if (UseSmem) {
            s_col[tid] = prev_out;
        } else {
            tracer_out[tracer_base] = prev_out;
        }
        for (int lev = 1; lev < last_lev; ++lev) {
            const int idx = tracer_base + lev * level_stride;
            const int center = lev * horizontal_size + horizontal;
            const T q_lev = tracer_in[idx];
            before_mass += q_lev * dry_mass[center];
            prev_out = (q_lev + cch[center] * prev_out) * termh[center];
            if (UseSmem) {
                s_col[lev * smem_stride + tid] = prev_out;
            } else {
                tracer_out[idx] = prev_out;
            }
        }
        const T q_last = tracer_in[last_idx];
        before_mass += q_last * dry_mass[last_center];
        next_out = (q_last + cch[last_center] * prev_out) * tmp1d;
    } else {
        const int flux_index =
            (block * horizontal_size + horizontal) * nlane + lane;
        const T surface_flux_value = surface_flux[flux_index];
        const bool column_has_flux =
            surface_flux_value > static_cast<T>(0)
            || surface_flux_value < static_cast<T>(0);
        const int start_level = start_level_value[0];
        const T ztodtgor = dt_s * static_cast<T>(9.80665) /
            static_cast<T>(287.0);
        const T surface_term = column_has_flux
            ? surface_flux_value * tmp1[horizontal]
            : static_cast<T>(0);
        const T flux_rrho = column_has_flux
            ? surface_flux_value * rrho[horizontal]
            : static_cast<T>(0);

        bool adjust = false;
        T prev_out = static_cast<T>(0);
        T prev_before_pbl = static_cast<T>(0);

        if (!column_has_flux) {
            const T q0 = tracer_in[tracer_base];
            before_mass = q0 * dry_mass[horizontal];
            prev_out = q0 * termh[horizontal];
            if (UseSmem) {
                s_col[tid] = prev_out;
            } else {
                tracer_out[tracer_base] = prev_out;
            }
            for (int lev = 1; lev < last_lev; ++lev) {
                const int idx = tracer_base + lev * level_stride;
                const int center = lev * horizontal_size + horizontal;
                const T q_lev = tracer_in[idx];
                before_mass += q_lev * dry_mass[center];
                prev_out = (q_lev + cch[center] * prev_out) * termh[center];
                if (UseSmem) {
                    s_col[lev * smem_stride + tid] = prev_out;
                } else {
                    tracer_out[idx] = prev_out;
                }
            }
        } else {
            const T q0 = tracer_in[tracer_base];
            before_mass = q0 * dry_mass[horizontal];
            T src0 = q0;
            if (0 >= start_level) {
                const int edge_next = horizontal_size + horizontal;
                const T scale = ztodtgor * rpdel[horizontal];
                const T term_next = potbar[edge_next] * kvh[edge_next];
                const T term_now = potbar[horizontal] * kvh[horizontal];
                const T cgq_next = flux_rrho * cgs[edge_next];
                const T cgq_now = flux_rrho * cgs[horizontal];
                src0 = q0 + scale * (term_next * cgq_next - term_now * cgq_now);
                if (src0 < static_cast<T>(0)) {
                    adjust = true;
                }
            }
            prev_out = src0 * termh[horizontal];
            if (UseSmem) {
                s_col[tid] = prev_out;
            } else {
                tracer_out[tracer_base] = prev_out;
            }

            const int split_end = start_level < last_lev ? start_level : last_lev;
            for (int lev = 1; lev < split_end; ++lev) {
                const int idx = tracer_base + lev * level_stride;
                const int center = lev * horizontal_size + horizontal;
                const T q_lev = tracer_in[idx];
                before_mass += q_lev * dry_mass[center];
                prev_out = (q_lev + cch[center] * prev_out) * termh[center];
                if (UseSmem) {
                    s_col[lev * smem_stride + tid] = prev_out;
                } else {
                    tracer_out[idx] = prev_out;
                }
            }
            prev_before_pbl = prev_out;
            const int pbl_begin = start_level > 1 ? start_level : 1;
            for (int lev = pbl_begin; lev < last_lev; ++lev) {
                const int idx = tracer_base + lev * level_stride;
                const int center = lev * horizontal_size + horizontal;
                const int edge_next = (lev + 1) * horizontal_size + horizontal;
                const T q_lev = tracer_in[idx];
                before_mass += q_lev * dry_mass[center];
                const T scale = ztodtgor * rpdel[center];
                const T term_next = potbar[edge_next] * kvh[edge_next];
                const T term_now = potbar[center] * kvh[center];
                const T cgq_next = flux_rrho * cgs[edge_next];
                const T cgq_now = flux_rrho * cgs[center];
                const T src = q_lev +
                    scale * (term_next * cgq_next - term_now * cgq_now);
                if (src < static_cast<T>(0)) {
                    adjust = true;
                }
                prev_out = (src + cch[center] * prev_out) * termh[center];
                if (UseSmem) {
                    s_col[lev * smem_stride + tid] = prev_out;
                } else {
                    tracer_out[idx] = prev_out;
                }
            }
        }

        const T q_last = tracer_in[last_idx];
        before_mass += q_last * dry_mass[last_center];
        T src_last = q_last;
        if (column_has_flux && last_lev >= start_level) {
            const int edge_next = nlev * horizontal_size + horizontal;
            const T scale = ztodtgor * rpdel[last_center];
            const T term_next = potbar[edge_next] * kvh[edge_next];
            const T term_now = potbar[last_center] * kvh[last_center];
            const T cgq_next = flux_rrho * cgs[edge_next];
            const T cgq_now = flux_rrho * cgs[last_center];
            src_last = q_last +
                scale * (term_next * cgq_next - term_now * cgq_now);
            if (src_last < static_cast<T>(0)) {
                adjust = true;
            }
        }
        next_out = (src_last + surface_term + cch[last_center] * prev_out) * tmp1d;

        if (adjust) {
            T p = prev_before_pbl;
            int lev0 = start_level;
            if (lev0 <= 0) {
                p = tracer_in[tracer_base] * termh[horizontal];
                if (UseSmem) {
                    s_col[tid] = p;
                } else {
                    tracer_out[tracer_base] = p;
                }
                lev0 = 1;
            }
            for (int lev = lev0; lev < last_lev; ++lev) {
                const int idx = tracer_base + lev * level_stride;
                const int center = lev * horizontal_size + horizontal;
                p = (tracer_in[idx] + cch[center] * p) * termh[center];
                if (UseSmem) {
                    s_col[lev * smem_stride + tid] = p;
                } else {
                    tracer_out[idx] = p;
                }
            }
            next_out = (q_last + surface_term + cch[last_center] * p) * tmp1d;
        }

        if (column_has_flux) {
            before_mass += surface_flux_value * area_m2[horizontal] * dt_s;
        }
    }

    int local_negative_count = 0;
    T clipped = next_out;
    if (clipped < static_cast<T>(0)) {
        ++local_negative_count;
        clipped = static_cast<T>(0);
    }
    if (UseSmem) {
        s_col[last_lev * smem_stride + tid] = clipped;
    } else {
        tracer_out[last_idx] = clipped;
    }

    for (int lev = nlev - 2; lev >= 0; --lev) {
        const int center = lev * horizontal_size + horizontal;
        const T forward_val = UseSmem
            ? s_col[lev * smem_stride + tid]
            : tracer_out[tracer_base + lev * level_stride];
        next_out = forward_val + zeh[center] * next_out;
        clipped = next_out;
        if (clipped < static_cast<T>(0)) {
            ++local_negative_count;
            clipped = static_cast<T>(0);
        }
        if (UseSmem) {
            s_col[lev * smem_stride + tid] = clipped;
        } else {
            tracer_out[tracer_base + lev * level_stride] = clipped;
        }
    }

    if (local_negative_count) {
        atomicAdd(negative_count, local_negative_count);
    }

    T after_mass = static_cast<T>(0);
    for (int lev = 0; lev < nlev; ++lev) {
        const int center = lev * horizontal_size + horizontal;
        const T val = UseSmem
            ? s_col[lev * smem_stride + tid]
            : tracer_out[tracer_base + lev * level_stride];
        after_mass += val * dry_mass[center];
    }

    T ratio = static_cast<T>(1);
    const bool before_nonzero =
        before_mass > static_cast<T>(0) || before_mass < static_cast<T>(0);
    const bool after_nonzero =
        after_mass > static_cast<T>(0) || after_mass < static_cast<T>(0);
    if (before_nonzero && after_nonzero) {
        ratio = before_mass / after_mass;
    }
    for (int lev = 0; lev < nlev; ++lev) {
        const int idx = tracer_base + lev * level_stride;
        if (UseSmem) {
            tracer_out[idx] = s_col[lev * smem_stride + tid] * ratio;
        } else {
            tracer_out[idx] *= ratio;
        }
    }
}

template <typename T, int RegLevs, int SmemLevs, bool SkipIfFlux>
#ifdef __HIP_PLATFORM_AMD__
__launch_bounds__(256, 2)
#endif
__global__ void apply_vdiff_fixed_noflux(
    const T* __restrict__ tracer_in,
    T* __restrict__ tracer_out,
    const T* __restrict__ cch,
    const T* __restrict__ zeh,
    const T* __restrict__ termh,
    const T* __restrict__ dry_mass,
    const T* __restrict__ dry_mass_after,
    const T* __restrict__ surface_flux,
    int* __restrict__ negative_count,
    int ntracer,
    int nlat,
    int nlon,
    int nlane
) {
    constexpr int NLev = RegLevs + SmemLevs;
    constexpr int LastLev = NLev - 1;
    extern __shared__ unsigned char smem_raw[];
    T* const s_col = reinterpret_cast<T*>(smem_raw);

    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int horizontal_size = nlat * nlon;
    const int lane = work % nlane;
    const int horizontal = work / nlane;
    const int active_tracer = block * nlane + lane;
    if (horizontal >= horizontal_size || active_tracer >= ntracer) {
        return;
    }

    if (SkipIfFlux) {
        const T sf = surface_flux[
            (block * horizontal_size + horizontal) * nlane + lane
        ];
        if (sf > static_cast<T>(0) || sf < static_cast<T>(0)) {
            return;
        }
    }

    const int tid = threadIdx.x;
    const int smem_stride = blockDim.x;
    const int level_stride = horizontal_size * nlane;
    const int tracer_base =
        (block * NLev * horizontal_size + horizontal) * nlane + lane;
    const int last_idx = tracer_base + LastLev * level_stride;
    const int last_center = LastLev * horizontal_size + horizontal;
    const int penultimate_center = (LastLev - 1) * horizontal_size + horizontal;
    const T tmp1d = static_cast<T>(1) /
        (static_cast<T>(1) + cch[last_center] *
            (static_cast<T>(1) - zeh[penultimate_center]));

    T r_col[RegLevs > 0 ? RegLevs : 1];

    const T q0 = tracer_in[tracer_base];
    T before_mass = q0 * dry_mass[horizontal];
    T prev_out = q0 * termh[horizontal];
    if (0 < RegLevs) {
        r_col[0] = prev_out;
    } else {
        s_col[tid] = prev_out;
    }
    #pragma unroll
    for (int lev = 1; lev < RegLevs; ++lev) {
        if (lev < LastLev) {
            const int idx = tracer_base + lev * level_stride;
            const int center = lev * horizontal_size + horizontal;
            const T q_lev = tracer_in[idx];
            before_mass += q_lev * dry_mass[center];
            prev_out = (q_lev + cch[center] * prev_out) * termh[center];
            r_col[lev] = prev_out;
        }
    }
    #pragma unroll 1
    for (int lev = (RegLevs > 1 ? RegLevs : 1); lev < LastLev; ++lev) {
        const int idx = tracer_base + lev * level_stride;
        const int center = lev * horizontal_size + horizontal;
        const T q_lev = tracer_in[idx];
        before_mass += q_lev * dry_mass[center];
        prev_out = (q_lev + cch[center] * prev_out) * termh[center];
        s_col[(lev - RegLevs) * smem_stride + tid] = prev_out;
    }
    const T q_last = tracer_in[last_idx];
    before_mass += q_last * dry_mass[last_center];
    T next_out = (q_last + cch[last_center] * prev_out) * tmp1d;

    int local_negative_count = 0;
    T clipped = next_out;
    if (clipped < static_cast<T>(0)) {
        ++local_negative_count;
        clipped = static_cast<T>(0);
    }
    if (LastLev < RegLevs) {
        r_col[LastLev < RegLevs ? LastLev : 0] = clipped;
    } else {
        s_col[(LastLev - RegLevs) * smem_stride + tid] = clipped;
    }

    #pragma unroll 1
    for (int lev = NLev - 2; lev >= RegLevs; --lev) {
        const int center = lev * horizontal_size + horizontal;
        next_out = s_col[(lev - RegLevs) * smem_stride + tid] + zeh[center] * next_out;
        clipped = next_out;
        if (clipped < static_cast<T>(0)) {
            ++local_negative_count;
            clipped = static_cast<T>(0);
        }
        s_col[(lev - RegLevs) * smem_stride + tid] = clipped;
    }
    #pragma unroll
    for (int lev = (RegLevs < NLev - 1 ? RegLevs - 1 : NLev - 2); lev >= 0; --lev) {
        const int center = lev * horizontal_size + horizontal;
        next_out = r_col[lev] + zeh[center] * next_out;
        clipped = next_out;
        if (clipped < static_cast<T>(0)) {
            ++local_negative_count;
            clipped = static_cast<T>(0);
        }
        r_col[lev] = clipped;
    }

    if (local_negative_count) {
        atomicAdd(negative_count, local_negative_count);
    }

    T after_mass = static_cast<T>(0);
    #pragma unroll
    for (int lev = 0; lev < RegLevs; ++lev) {
        const int center = lev * horizontal_size + horizontal;
        after_mass += r_col[lev] * dry_mass_after[center];
    }
    #pragma unroll 1
    for (int lev = RegLevs; lev < NLev; ++lev) {
        const int center = lev * horizontal_size + horizontal;
        after_mass += s_col[(lev - RegLevs) * smem_stride + tid] * dry_mass_after[center];
    }

    T ratio = static_cast<T>(1);
    const bool before_nonzero =
        before_mass > static_cast<T>(0) || before_mass < static_cast<T>(0);
    const bool after_nonzero =
        after_mass > static_cast<T>(0) || after_mass < static_cast<T>(0);
    if (before_nonzero && after_nonzero) {
        ratio = before_mass / after_mass;
    }

    #pragma unroll
    for (int lev = 0; lev < RegLevs; ++lev) {
        const int idx = tracer_base + lev * level_stride;
        tracer_out[idx] = r_col[lev] * ratio;
    }
    #pragma unroll 1
    for (int lev = RegLevs; lev < NLev; ++lev) {
        const int idx = tracer_base + lev * level_stride;
        tracer_out[idx] = s_col[(lev - RegLevs) * smem_stride + tid] * ratio;
    }
}

template <typename T, int RegLevs, int SmemLevs>
#ifdef __HIP_PLATFORM_AMD__
__launch_bounds__(256, 2)
#endif
__global__ void apply_vdiff_fixed_flux_only(
    const T* __restrict__ tracer_in,
    T* __restrict__ tracer_out,
    const T* __restrict__ cch,
    const T* __restrict__ zeh,
    const T* __restrict__ termh,
    const T* __restrict__ dry_mass,
    const T* __restrict__ dry_mass_after,
    const T* __restrict__ area_m2,
    const T* __restrict__ cgs,
    const T* __restrict__ kvh,
    const T* __restrict__ potbar,
    const T* __restrict__ rpdel,
    const T* __restrict__ rrho,
    const T* __restrict__ tmp1,
    T dt_s,
    const int* __restrict__ start_level_value,
    const T* __restrict__ surface_flux,
    int* __restrict__ negative_count,
    int ntracer,
    int nlat,
    int nlon,
    int nlane
) {
    const int start_level = start_level_value[0];
    if (start_level < RegLevs) {
        return;
    }

    constexpr int NLev = RegLevs + SmemLevs;
    constexpr int LastLev = NLev - 1;
    extern __shared__ unsigned char smem_raw[];
    T* const s_col = reinterpret_cast<T*>(smem_raw);

    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int horizontal_size = nlat * nlon;
    const int lane = work % nlane;
    const int horizontal = work / nlane;
    const int active_tracer = block * nlane + lane;
    if (horizontal >= horizontal_size || active_tracer >= ntracer) {
        return;
    }

    const T surface_flux_value = surface_flux[
        (block * horizontal_size + horizontal) * nlane + lane
    ];
    if (!(surface_flux_value > static_cast<T>(0) ||
          surface_flux_value < static_cast<T>(0))) {
        return;
    }

    const int tid = threadIdx.x;
    const int smem_stride = blockDim.x;
    const int level_stride = horizontal_size * nlane;
    const int tracer_base =
        (block * NLev * horizontal_size + horizontal) * nlane + lane;
    const int last_idx = tracer_base + LastLev * level_stride;
    const int last_center = LastLev * horizontal_size + horizontal;
    const int penultimate_center = (LastLev - 1) * horizontal_size + horizontal;
    const T tmp1d = static_cast<T>(1) /
        (static_cast<T>(1) + cch[last_center] *
            (static_cast<T>(1) - zeh[penultimate_center]));

    T r_col[RegLevs > 0 ? RegLevs : 1];

    // Forward sweep levels 0 .. RegLevs - 1 (guaranteed < start_level).
    const T q0 = tracer_in[tracer_base];
    T before_mass = q0 * dry_mass[horizontal];
    T prev_out = q0 * termh[horizontal];
    if (0 < RegLevs) {
        r_col[0] = prev_out;
    } else {
        s_col[tid] = prev_out;
    }
    #pragma unroll
    for (int lev = 1; lev < RegLevs; ++lev) {
        const int idx = tracer_base + lev * level_stride;
        const int center = lev * horizontal_size + horizontal;
        const T q_lev = tracer_in[idx];
        before_mass += q_lev * dry_mass[center];
        prev_out = (q_lev + cch[center] * prev_out) * termh[center];
        r_col[lev] = prev_out;
    }

    const T ztodtgor = dt_s * static_cast<T>(9.80665) /
        static_cast<T>(287.0);
    const T surface_term = surface_flux_value * tmp1[horizontal];
    const T flux_rrho = surface_flux_value * rrho[horizontal];

    bool adjust = false;
    T prev_before_pbl = prev_out;
    #pragma unroll 1
    for (int lev = (RegLevs > 1 ? RegLevs : 1); lev < LastLev; ++lev) {
        if (lev == start_level) {
            prev_before_pbl = prev_out;
        }
        const int idx = tracer_base + lev * level_stride;
        const int center = lev * horizontal_size + horizontal;
        const T q_lev = tracer_in[idx];
        before_mass += q_lev * dry_mass[center];
        T src = q_lev;
        if (lev >= start_level) {
            const int edge_next = (lev + 1) * horizontal_size + horizontal;
            const T scale = ztodtgor * rpdel[center];
            const T term_next = potbar[edge_next] * kvh[edge_next];
            const T term_now = potbar[center] * kvh[center];
            const T cgq_next = flux_rrho * cgs[edge_next];
            const T cgq_now = flux_rrho * cgs[center];
            src = q_lev +
                scale * (term_next * cgq_next - term_now * cgq_now);
            if (src < static_cast<T>(0)) {
                adjust = true;
            }
        }
        prev_out = (src + cch[center] * prev_out) * termh[center];
        s_col[(lev - RegLevs) * smem_stride + tid] = prev_out;
    }
    if (LastLev == start_level) {
        prev_before_pbl = prev_out;
    }
    const T q_last = tracer_in[last_idx];
    before_mass += q_last * dry_mass[last_center];
    T src_last = q_last;
    if (LastLev >= start_level) {
        const int edge_next = NLev * horizontal_size + horizontal;
        const T scale = ztodtgor * rpdel[last_center];
        const T term_next = potbar[edge_next] * kvh[edge_next];
        const T term_now = potbar[last_center] * kvh[last_center];
        const T cgq_next = flux_rrho * cgs[edge_next];
        const T cgq_now = flux_rrho * cgs[last_center];
        src_last = q_last +
            scale * (term_next * cgq_next - term_now * cgq_now);
        if (src_last < static_cast<T>(0)) {
            adjust = true;
        }
    }
    T next_out = (src_last + surface_term + cch[last_center] * prev_out) * tmp1d;

    if (adjust) {
        T p = prev_before_pbl;
        #pragma unroll 1
        for (int lev = start_level; lev < LastLev; ++lev) {
            const int idx = tracer_base + lev * level_stride;
            const int center = lev * horizontal_size + horizontal;
            p = (tracer_in[idx] + cch[center] * p) * termh[center];
            s_col[(lev - RegLevs) * smem_stride + tid] = p;
        }
        next_out = (q_last + surface_term + cch[last_center] * p) * tmp1d;
    }

    before_mass += surface_flux_value * area_m2[horizontal] * dt_s;

    int local_negative_count = 0;
    T clipped = next_out;
    if (clipped < static_cast<T>(0)) {
        ++local_negative_count;
        clipped = static_cast<T>(0);
    }
    s_col[(LastLev - RegLevs) * smem_stride + tid] = clipped;

    #pragma unroll 1
    for (int lev = NLev - 2; lev >= RegLevs; --lev) {
        const int center = lev * horizontal_size + horizontal;
        next_out = s_col[(lev - RegLevs) * smem_stride + tid] + zeh[center] * next_out;
        clipped = next_out;
        if (clipped < static_cast<T>(0)) {
            ++local_negative_count;
            clipped = static_cast<T>(0);
        }
        s_col[(lev - RegLevs) * smem_stride + tid] = clipped;
    }
    #pragma unroll
    for (int lev = RegLevs - 1; lev >= 0; --lev) {
        const int center = lev * horizontal_size + horizontal;
        next_out = r_col[lev] + zeh[center] * next_out;
        clipped = next_out;
        if (clipped < static_cast<T>(0)) {
            ++local_negative_count;
            clipped = static_cast<T>(0);
        }
        r_col[lev] = clipped;
    }

    if (local_negative_count) {
        atomicAdd(negative_count, local_negative_count);
    }

    T after_mass = static_cast<T>(0);
    #pragma unroll
    for (int lev = 0; lev < RegLevs; ++lev) {
        const int center = lev * horizontal_size + horizontal;
        after_mass += r_col[lev] * dry_mass_after[center];
    }
    #pragma unroll 1
    for (int lev = RegLevs; lev < NLev; ++lev) {
        const int center = lev * horizontal_size + horizontal;
        after_mass += s_col[(lev - RegLevs) * smem_stride + tid] * dry_mass_after[center];
    }

    T ratio = static_cast<T>(1);
    const bool before_nonzero =
        before_mass > static_cast<T>(0) || before_mass < static_cast<T>(0);
    const bool after_nonzero =
        after_mass > static_cast<T>(0) || after_mass < static_cast<T>(0);
    if (before_nonzero && after_nonzero) {
        ratio = before_mass / after_mass;
    }

    #pragma unroll
    for (int lev = 0; lev < RegLevs; ++lev) {
        const int idx = tracer_base + lev * level_stride;
        tracer_out[idx] = r_col[lev] * ratio;
    }
    #pragma unroll 1
    for (int lev = RegLevs; lev < NLev; ++lev) {
        const int idx = tracer_base + lev * level_stride;
        tracer_out[idx] = s_col[(lev - RegLevs) * smem_stride + tid] * ratio;
    }
}

template <typename T, int MinStartLev>
__global__ void apply_vdiff_global_flux_fallback(
    const T* __restrict__ tracer_in,
    T* __restrict__ tracer_out,
    const T* __restrict__ cch,
    const T* __restrict__ zeh,
    const T* __restrict__ termh,
    const T* __restrict__ dry_mass,
    const T* __restrict__ area_m2,
    const T* __restrict__ cgs,
    const T* __restrict__ kvh,
    const T* __restrict__ potbar,
    const T* __restrict__ rpdel,
    const T* __restrict__ rrho,
    const T* __restrict__ tmp1,
    T dt_s,
    const int* __restrict__ start_level_value,
    const T* __restrict__ surface_flux,
    int* __restrict__ negative_count,
    int ntracer,
    int nlev,
    int nlat,
    int nlon,
    int nlane
) {
    const int start_level = start_level_value[0];
    if (start_level >= MinStartLev) {
        return;
    }

    const int block = blockIdx.y;
    const int work = blockDim.x * blockIdx.x + threadIdx.x;
    const int horizontal_size = nlat * nlon;
    const int lane = work % nlane;
    const int horizontal = work / nlane;
    const int active_tracer = block * nlane + lane;
    if (horizontal >= horizontal_size || active_tracer >= ntracer) {
        return;
    }

    const T surface_flux_value = surface_flux[
        (block * horizontal_size + horizontal) * nlane + lane
    ];
    if (!(surface_flux_value > static_cast<T>(0) ||
          surface_flux_value < static_cast<T>(0))) {
        return;
    }

    const int level_stride = horizontal_size * nlane;
    const int tracer_base =
        (block * nlev * horizontal_size + horizontal) * nlane + lane;
    const int last_lev = nlev - 1;
    const int last_idx = tracer_base + last_lev * level_stride;
    const int last_center = last_lev * horizontal_size + horizontal;
    const int penultimate_center = (last_lev - 1) * horizontal_size + horizontal;
    const T tmp1d = static_cast<T>(1) /
        (static_cast<T>(1) + cch[last_center] *
            (static_cast<T>(1) - zeh[penultimate_center]));

    const T ztodtgor = dt_s * static_cast<T>(9.80665) /
        static_cast<T>(287.0);
    const T surface_term = surface_flux_value * tmp1[horizontal];
    const T flux_rrho = surface_flux_value * rrho[horizontal];

    bool adjust = false;
    T before_mass = static_cast<T>(0);
    T prev_out = static_cast<T>(0);
    T prev_before_pbl = static_cast<T>(0);
    for (int lev = 0; lev < last_lev; ++lev) {
        if (lev == start_level) {
            prev_before_pbl = prev_out;
        }
        const int idx = tracer_base + lev * level_stride;
        const int center = lev * horizontal_size + horizontal;
        const T q_lev = tracer_in[idx];
        before_mass += q_lev * dry_mass[center];
        T src = q_lev;
        if (lev >= start_level) {
            const int edge_next = (lev + 1) * horizontal_size + horizontal;
            const T scale = ztodtgor * rpdel[center];
            const T term_next = potbar[edge_next] * kvh[edge_next];
            const T term_now = potbar[center] * kvh[center];
            const T cgq_next = flux_rrho * cgs[edge_next];
            const T cgq_now = flux_rrho * cgs[center];
            src = q_lev + scale * (term_next * cgq_next - term_now * cgq_now);
            if (src < static_cast<T>(0)) {
                adjust = true;
            }
        }
        prev_out = (lev == 0)
            ? (src * termh[center])
            : ((src + cch[center] * prev_out) * termh[center]);
        tracer_out[idx] = prev_out;
    }
    if (last_lev == start_level) {
        prev_before_pbl = prev_out;
    }
    const T q_last = tracer_in[last_idx];
    before_mass += q_last * dry_mass[last_center];
    const int edge_next = nlev * horizontal_size + horizontal;
    const T scale = ztodtgor * rpdel[last_center];
    const T term_next = potbar[edge_next] * kvh[edge_next];
    const T term_now = potbar[last_center] * kvh[last_center];
    const T cgq_next = flux_rrho * cgs[edge_next];
    const T cgq_now = flux_rrho * cgs[last_center];
    T src_last = q_last + scale * (term_next * cgq_next - term_now * cgq_now);
    if (src_last < static_cast<T>(0)) {
        adjust = true;
    }
    T next_out = (src_last + surface_term + cch[last_center] * prev_out) * tmp1d;
    if (adjust) {
        T p = prev_before_pbl;
        int lev0 = start_level;
        if (lev0 <= 0) {
            p = tracer_in[tracer_base] * termh[horizontal];
            tracer_out[tracer_base] = p;
            lev0 = 1;
        }
        for (int lev = lev0; lev < last_lev; ++lev) {
            const int idx = tracer_base + lev * level_stride;
            const int center = lev * horizontal_size + horizontal;
            p = (tracer_in[idx] + cch[center] * p) * termh[center];
            tracer_out[idx] = p;
        }
        next_out = (q_last + surface_term + cch[last_center] * p) * tmp1d;
    }
    before_mass += surface_flux_value * area_m2[horizontal] * dt_s;

    int local_neg = 0;
    T clipped = next_out;
    if (clipped < static_cast<T>(0)) {
        ++local_neg;
        clipped = static_cast<T>(0);
    }
    tracer_out[last_idx] = clipped;
    for (int lev = nlev - 2; lev >= 0; --lev) {
        const int idx = tracer_base + lev * level_stride;
        const int center = lev * horizontal_size + horizontal;
        next_out = tracer_out[idx] + zeh[center] * next_out;
        clipped = next_out;
        if (clipped < static_cast<T>(0)) {
            ++local_neg;
            clipped = static_cast<T>(0);
        }
        tracer_out[idx] = clipped;
    }
    if (local_neg) {
        atomicAdd(negative_count, local_neg);
    }

    T after_mass = static_cast<T>(0);
    for (int lev = 0; lev < nlev; ++lev) {
        const int idx = tracer_base + lev * level_stride;
        const int center = lev * horizontal_size + horizontal;
        after_mass += tracer_out[idx] * dry_mass[center];
    }
    T ratio = static_cast<T>(1);
    const bool before_nz =
        before_mass > static_cast<T>(0) || before_mass < static_cast<T>(0);
    const bool after_nz =
        after_mass > static_cast<T>(0) || after_mass < static_cast<T>(0);
    if (before_nz && after_nz) {
        ratio = before_mass / after_mass;
    }
    for (int lev = 0; lev < nlev; ++lev) {
        tracer_out[tracer_base + lev * level_stride] *= ratio;
    }
}
