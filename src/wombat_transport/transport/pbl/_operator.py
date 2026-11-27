"""Runtime VDIFF operator, workspaces, and plan application."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import wraps

import numpy as np

from wombat_transport.transport.convection._operator import _convect_tile_in_place
from wombat_transport.transport.numba_control import NoAliasCompiler
from wombat_transport.transport.numba_control import synchronized_transport_numba
from wombat_transport.transport.pbl import _kernels as nb
from wombat_transport.transport.pbl import _reference
from wombat_transport.transport.pbl._reference import VdiffDrResult
from wombat_transport.transport.pbl._plan import VdiffPlanWorkspace
from wombat_transport.transport.pbl._plan import make_vdiff_plan_workspace
from wombat_transport.transport.pbl._plan import prepare_vdiff_met_plan
from wombat_transport.transport.tpcore._kernels import _fzppm_tile_to_vmr_qt

if nb._NUMBA_AVAILABLE:
    from numba import get_thread_id, njit, prange
else:  # pragma: no cover - exercised in environments without numba.
    get_thread_id = None
    njit = None
    prange = range

_G0_M_PER_S2 = nb.G0_M_PER_S2
_RD_J_PER_KG_K = nb.RD_J_PER_KG_K
_VDIFF_LON_TILE = 36
_numba_vdiff_mode = nb._numba_vdiff_mode
_numba_vdiff_enabled = nb._numba_vdiff_enabled
_numba_vdiff_thread_count = nb._numba_vdiff_thread_count

if njit is not None:
    @njit(inline="always", nogil=True)
    def _vdiff_tile_to_workspace(
        tracer_in: np.ndarray,
        lat: int,
        lon0: int,
        tlen: int,
        cch: np.ndarray,
        zeh: np.ndarray,
        termh: np.ndarray,
        dry_mass: np.ndarray,
        area_m2: np.ndarray,
        cgs: np.ndarray,
        kvh: np.ndarray,
        potbar: np.ndarray,
        rpdel: np.ndarray,
        rrho: np.ndarray,
        tmp1: np.ndarray,
        dt_s: float,
        ztodtgor: float,
        start_level: int,
        surface_flux: np.ndarray,
        has_flux: bool,
        input_mass_pressure_hpa: np.ndarray,
        input_needs_conversion: bool,
        td: np.ndarray,
        bm: np.ndarray,
        am: np.ndarray,
        fr: np.ndarray,
        adj: np.ndarray,
    ) -> int:
        nlev = tracer_in.shape[0]
        nlane = tracer_in.shape[3]
        negative_count = 0
        tile_has_flux = False
        if has_flux:
            for t in range(tlen):
                lon = lon0 + t
                for lane in range(nlane):
                    if surface_flux[lat, lon, lane] != 0.0:
                        tile_has_flux = True
                        break
                if tile_has_flux:
                    break

        if not tile_has_flux:
            for t in range(tlen):
                lon = lon0 + t
                inv_input_mass = 1.0
                if input_needs_conversion:
                    inv_input_mass = 1.0 / input_mass_pressure_hpa[0, lat, lon]
                mass0 = dry_mass[0, lat, lon]
                termh0 = termh[0, lat, lon]
                for lane in range(nlane):
                    value = tracer_in[0, lat, lon, lane] * inv_input_mass
                    if input_needs_conversion and value < 0.0:
                        value = 1.0e-26
                    bm[t, lane] = value * mass0
                    td[0, t, lane] = value * termh0

            for lev in range(1, nlev - 1):
                for t in range(tlen):
                    lon = lon0 + t
                    cch_value = cch[lev, lat, lon]
                    termh_value = termh[lev, lat, lon]
                    mass = dry_mass[lev, lat, lon]
                    inv_input_mass = 1.0
                    if input_needs_conversion:
                        inv_input_mass = (
                            1.0 / input_mass_pressure_hpa[lev, lat, lon]
                        )
                    for lane in range(nlane):
                        value = tracer_in[lev, lat, lon, lane] * inv_input_mass
                        if input_needs_conversion and value < 0.0:
                            value = 1.0e-26
                        bm[t, lane] += value * mass
                        td[lev, t, lane] = (
                            value + cch_value * td[lev - 1, t, lane]
                        ) * termh_value

            for t in range(tlen):
                lon = lon0 + t
                cch_bot = cch[nlev - 1, lat, lon]
                tmp1d = 1.0 / (
                    1.0 + cch_bot * (1.0 - zeh[nlev - 2, lat, lon])
                )
                mass_bot = dry_mass[nlev - 1, lat, lon]
                inv_input_mass = 1.0
                if input_needs_conversion:
                    inv_input_mass = (
                        1.0 / input_mass_pressure_hpa[nlev - 1, lat, lon]
                    )
                for lane in range(nlane):
                    value = (
                        tracer_in[nlev - 1, lat, lon, lane] * inv_input_mass
                    )
                    if input_needs_conversion and value < 0.0:
                        value = 1.0e-26
                    bm[t, lane] += value * mass_bot
                    td[nlev - 1, t, lane] = (
                        value + cch_bot * td[nlev - 2, t, lane]
                    ) * tmp1d
        else:
            tile_had_cgs = False
            for t in range(tlen):
                lon = lon0 + t
                rrho_val = rrho[lat, lon]
                for lane in range(nlane):
                    fr[t, lane] = surface_flux[lat, lon, lane] * rrho_val
                    adj[t, lane] = False

            if start_level == 0:
                for t in range(tlen):
                    lon = lon0 + t
                    inv_input_mass = 1.0
                    if input_needs_conversion:
                        inv_input_mass = (
                            1.0 / input_mass_pressure_hpa[0, lat, lon]
                        )
                    mass0 = dry_mass[0, lat, lon]
                    termh0 = termh[0, lat, lon]
                    cgs_next = cgs[1, lat, lon]
                    cgs_now = cgs[0, lat, lon]
                    if input_needs_conversion and cgs_next == 0.0 and cgs_now == 0.0:
                        for lane in range(nlane):
                            value = tracer_in[0, lat, lon, lane] * inv_input_mass
                            if value < 0.0:
                                value = 1.0e-26
                            bm[t, lane] = value * mass0
                            td[0, t, lane] = value * termh0
                    else:
                        tile_had_cgs = True
                        scale = ztodtgor * rpdel[0, lat, lon]
                        term_next = potbar[1, lat, lon] * kvh[1, lat, lon]
                        term_now = potbar[0, lat, lon] * kvh[0, lat, lon]
                        for lane in range(nlane):
                            value = tracer_in[0, lat, lon, lane] * inv_input_mass
                            if input_needs_conversion and value < 0.0:
                                value = 1.0e-26
                            bm[t, lane] = value * mass0
                            flux_rrho = fr[t, lane]
                            source = value + scale * (
                                term_next * (flux_rrho * cgs_next)
                                - term_now * (flux_rrho * cgs_now)
                            )
                            if source < 0.0:
                                adj[t, lane] = True
                            td[0, t, lane] = source * termh0
            else:
                for t in range(tlen):
                    lon = lon0 + t
                    inv_input_mass = 1.0
                    if input_needs_conversion:
                        inv_input_mass = (
                            1.0 / input_mass_pressure_hpa[0, lat, lon]
                        )
                    mass0 = dry_mass[0, lat, lon]
                    termh0 = termh[0, lat, lon]
                    for lane in range(nlane):
                        value = tracer_in[0, lat, lon, lane] * inv_input_mass
                        if input_needs_conversion and value < 0.0:
                            value = 1.0e-26
                        bm[t, lane] = value * mass0
                        td[0, t, lane] = value * termh0

            upper_stop = start_level if start_level < nlev - 1 else nlev - 1
            for lev in range(1, upper_stop):
                for t in range(tlen):
                    lon = lon0 + t
                    cch_value = cch[lev, lat, lon]
                    termh_value = termh[lev, lat, lon]
                    mass = dry_mass[lev, lat, lon]
                    inv_input_mass = 1.0
                    if input_needs_conversion:
                        inv_input_mass = (
                            1.0 / input_mass_pressure_hpa[lev, lat, lon]
                        )
                    for lane in range(nlane):
                        value = tracer_in[lev, lat, lon, lane] * inv_input_mass
                        if input_needs_conversion and value < 0.0:
                            value = 1.0e-26
                        bm[t, lane] += value * mass
                        td[lev, t, lane] = (
                            value + cch_value * td[lev - 1, t, lane]
                        ) * termh_value

            lower_start = start_level if start_level > 1 else 1
            for lev in range(lower_start, nlev - 1):
                for t in range(tlen):
                    lon = lon0 + t
                    cch_value = cch[lev, lat, lon]
                    termh_value = termh[lev, lat, lon]
                    mass = dry_mass[lev, lat, lon]
                    inv_input_mass = 1.0
                    if input_needs_conversion:
                        inv_input_mass = (
                            1.0 / input_mass_pressure_hpa[lev, lat, lon]
                        )
                    cgs_next = cgs[lev + 1, lat, lon]
                    cgs_now = cgs[lev, lat, lon]
                    if input_needs_conversion and cgs_next == 0.0 and cgs_now == 0.0:
                        for lane in range(nlane):
                            value = tracer_in[lev, lat, lon, lane] * inv_input_mass
                            if value < 0.0:
                                value = 1.0e-26
                            bm[t, lane] += value * mass
                            td[lev, t, lane] = (
                                value + cch_value * td[lev - 1, t, lane]
                            ) * termh_value
                    else:
                        tile_had_cgs = True
                        scale = ztodtgor * rpdel[lev, lat, lon]
                        term_next = (
                            potbar[lev + 1, lat, lon] * kvh[lev + 1, lat, lon]
                        )
                        term_now = potbar[lev, lat, lon] * kvh[lev, lat, lon]
                        for lane in range(nlane):
                            value = tracer_in[lev, lat, lon, lane] * inv_input_mass
                            if input_needs_conversion and value < 0.0:
                                value = 1.0e-26
                            bm[t, lane] += value * mass
                            flux_rrho = fr[t, lane]
                            source = value + scale * (
                                term_next * (flux_rrho * cgs_next)
                                - term_now * (flux_rrho * cgs_now)
                            )
                            if source < 0.0:
                                adj[t, lane] = True
                            td[lev, t, lane] = (
                                source + cch_value * td[lev - 1, t, lane]
                            ) * termh_value

            for t in range(tlen):
                lon = lon0 + t
                cch_bot = cch[nlev - 1, lat, lon]
                tmp1d = 1.0 / (
                    1.0 + cch_bot * (1.0 - zeh[nlev - 2, lat, lon])
                )
                mass_bot = dry_mass[nlev - 1, lat, lon]
                tmp1_val = tmp1[lat, lon]
                inv_input_mass = 1.0
                if input_needs_conversion:
                    inv_input_mass = (
                        1.0 / input_mass_pressure_hpa[nlev - 1, lat, lon]
                    )
                if nlev - 1 >= start_level:
                    cgs_next = cgs[nlev, lat, lon]
                    cgs_now = cgs[nlev - 1, lat, lon]
                    if input_needs_conversion and cgs_next == 0.0 and cgs_now == 0.0:
                        for lane in range(nlane):
                            value = (
                                tracer_in[nlev - 1, lat, lon, lane]
                                * inv_input_mass
                            )
                            if value < 0.0:
                                value = 1.0e-26
                            bm[t, lane] += value * mass_bot
                            td[nlev - 1, t, lane] = (
                                value
                                + surface_flux[lat, lon, lane] * tmp1_val
                                + cch_bot * td[nlev - 2, t, lane]
                            ) * tmp1d
                    else:
                        tile_had_cgs = True
                        scale = ztodtgor * rpdel[nlev - 1, lat, lon]
                        term_next = potbar[nlev, lat, lon] * kvh[nlev, lat, lon]
                        term_now = (
                            potbar[nlev - 1, lat, lon] * kvh[nlev - 1, lat, lon]
                        )
                        for lane in range(nlane):
                            value = (
                                tracer_in[nlev - 1, lat, lon, lane]
                                * inv_input_mass
                            )
                            if input_needs_conversion and value < 0.0:
                                value = 1.0e-26
                            bm[t, lane] += value * mass_bot
                            flux_rrho = fr[t, lane]
                            source = value + scale * (
                                term_next * (flux_rrho * cgs_next)
                                - term_now * (flux_rrho * cgs_now)
                            )
                            if source < 0.0:
                                adj[t, lane] = True
                            td[nlev - 1, t, lane] = (
                                source
                                + surface_flux[lat, lon, lane] * tmp1_val
                                + cch_bot * td[nlev - 2, t, lane]
                            ) * tmp1d
                else:
                    for lane in range(nlane):
                        value = (
                            tracer_in[nlev - 1, lat, lon, lane]
                            * inv_input_mass
                        )
                        if input_needs_conversion and value < 0.0:
                            value = 1.0e-26
                        bm[t, lane] += value * mass_bot
                        td[nlev - 1, t, lane] = (
                            value
                            + surface_flux[lat, lon, lane] * tmp1_val
                            + cch_bot * td[nlev - 2, t, lane]
                        ) * tmp1d

            any_adjust = False
            if tile_had_cgs:
                for t in range(tlen):
                    for lane in range(nlane):
                        if adj[t, lane]:
                            any_adjust = True
                            break
                    if any_adjust:
                        break
            if any_adjust:
                for t in range(tlen):
                    lon = lon0 + t
                    cch_bot = cch[nlev - 1, lat, lon]
                    tmp1d = 1.0 / (
                        1.0 + cch_bot * (1.0 - zeh[nlev - 2, lat, lon])
                    )
                    tmp1_val = tmp1[lat, lon]
                    for lane in range(nlane):
                        if not adj[t, lane]:
                            continue
                        s0 = start_level
                        if s0 == 0:
                            value = tracer_in[0, lat, lon, lane]
                            if input_needs_conversion:
                                value *= (
                                    1.0 / input_mass_pressure_hpa[0, lat, lon]
                                )
                                if value < 0.0:
                                    value = 1.0e-26
                            td[0, t, lane] = value * termh[0, lat, lon]
                            s0 = 1
                        for lev in range(s0, nlev - 1):
                            value = tracer_in[lev, lat, lon, lane]
                            if input_needs_conversion:
                                value *= (
                                    1.0
                                    / input_mass_pressure_hpa[lev, lat, lon]
                                )
                                if value < 0.0:
                                    value = 1.0e-26
                            td[lev, t, lane] = (
                                value + cch[lev, lat, lon] * td[lev - 1, t, lane]
                            ) * termh[lev, lat, lon]
                        value = tracer_in[nlev - 1, lat, lon, lane]
                        if input_needs_conversion:
                            value *= (
                                1.0
                                / input_mass_pressure_hpa[nlev - 1, lat, lon]
                            )
                            if value < 0.0:
                                value = 1.0e-26
                        td[nlev - 1, t, lane] = (
                            value
                            + surface_flux[lat, lon, lane] * tmp1_val
                            + cch_bot * td[nlev - 2, t, lane]
                        ) * tmp1d

        for lev in range(nlev - 2, -1, -1):
            for t in range(tlen):
                zeh_value = zeh[lev, lat, lon0 + t]
                for lane in range(nlane):
                    td[lev, t, lane] += zeh_value * td[lev + 1, t, lane]

        for t in range(tlen):
            for lane in range(nlane):
                am[t, lane] = 0.0
        for lev in range(nlev):
            for t in range(tlen):
                mass = dry_mass[lev, lat, lon0 + t]
                for lane in range(nlane):
                    value = td[lev, t, lane]
                    if value < 0.0:
                        negative_count += 1
                        value = 0.0
                        td[lev, t, lane] = 0.0
                    am[t, lane] += value * mass

        for t in range(tlen):
            lon = lon0 + t
            area_val = area_m2[lat, lon]
            for lane in range(nlane):
                ratio = 1.0
                if tile_has_flux:
                    bm[t, lane] += surface_flux[lat, lon, lane] * area_val * dt_s
                if abs(bm[t, lane]) > 0.0 and abs(am[t, lane]) > 0.0:
                    ratio = bm[t, lane] / am[t, lane]
                bm[t, lane] = ratio
        return negative_count

    def _apply_vdiff_block_impl(
        tracer_in: np.ndarray,
        tracer_out: np.ndarray,
        cch: np.ndarray,
        zeh: np.ndarray,
        termh: np.ndarray,
        dry_mass: np.ndarray,
        area_m2: np.ndarray,
        cgs: np.ndarray,
        kvh: np.ndarray,
        potbar: np.ndarray,
        rpdel: np.ndarray,
        rrho: np.ndarray,
        tmp1: np.ndarray,
        dt_s: float,
        start_level: int,
        surface_flux: np.ndarray,
        has_flux: bool,
        input_mass_pressure_hpa: np.ndarray,
        input_is_pressure_mass: bool,
        tracer_diffused_workspace: np.ndarray,
        before_mass_workspace: np.ndarray,
        after_mass_workspace: np.ndarray,
        qmx_workspace: np.ndarray,
        adjust_workspace: np.ndarray,
    ) -> int:
        nlev, nlat, nlon, nlane = tracer_in.shape
        negative_count = 0
        ztodtgor = dt_s * _G0_M_PER_S2 / _RD_J_PER_KG_K
        if input_is_pressure_mass:
            for lev in range(nlev):
                for lon in range(nlon):
                    south_inv = 1.0 / input_mass_pressure_hpa[lev, 0, lon]
                    north_inv = 1.0 / input_mass_pressure_hpa[lev, nlat - 1, lon]
                    for lane in range(nlane):
                        south = tracer_in[lev, 0, lon, lane] * south_inv
                        north = tracer_in[lev, nlat - 1, lon, lane] * north_inv
                        if south < 0.0:
                            south = 1.0e-26
                        if north < 0.0:
                            north = 1.0e-26
                        tracer_in[lev, 1, lon, lane] = south
                        tracer_in[lev, nlat - 2, lon, lane] = north
        tile_lon = tracer_diffused_workspace.shape[2]
        for lat in prange(nlat):
            input_needs_conversion = (
                input_is_pressure_mass and lat != 1 and lat != nlat - 2
            )
            thread = get_thread_id()
            td = tracer_diffused_workspace[thread]
            bm = before_mass_workspace[thread]
            am = after_mass_workspace[thread]
            fr = qmx_workspace[thread, 0]
            adj = adjust_workspace[thread]
            for lon0 in range(0, nlon, tile_lon):
                tlen = nlon - lon0
                if tlen > tile_lon:
                    tlen = tile_lon
                negative_count += _vdiff_tile_to_workspace(
                    tracer_in, lat, lon0, tlen,
                    cch, zeh, termh, dry_mass, area_m2,
                    cgs, kvh, potbar, rpdel, rrho, tmp1,
                    dt_s, ztodtgor, start_level, surface_flux, has_flux,
                    input_mass_pressure_hpa, input_needs_conversion,
                    td, bm, am, fr, adj,
                )
                for lev in range(nlev):
                    for t in range(tlen):
                        lon = lon0 + t
                        for lane in range(nlane):
                            tracer_out[lev, lat, lon, lane] = (
                                td[lev, t, lane] * bm[t, lane]
                            )
        return negative_count

    def _apply_vdiff_convect_block_impl(
        tracer_in: np.ndarray,
        tracer_out: np.ndarray,
        cch: np.ndarray,
        zeh: np.ndarray,
        termh: np.ndarray,
        dry_mass: np.ndarray,
        area_m2: np.ndarray,
        cgs: np.ndarray,
        kvh: np.ndarray,
        potbar: np.ndarray,
        rpdel: np.ndarray,
        rrho: np.ndarray,
        tmp1: np.ndarray,
        dt_s: float,
        start_level: int,
        surface_flux: np.ndarray,
        has_flux: bool,
        input_mass_pressure_hpa: np.ndarray,
        input_is_pressure_mass: bool,
        tracer_diffused_workspace: np.ndarray,
        before_mass_workspace: np.ndarray,
        after_mass_workspace: np.ndarray,
        qmx_workspace: np.ndarray,
        adjust_workspace: np.ndarray,
        cmfmc: np.ndarray,
        dtrain: np.ndarray,
        delp_dry: np.ndarray,
        bmass: np.ndarray,
        conv_cloud_base: np.ndarray,
        conv_top_active: np.ndarray,
        conv_mixes: np.ndarray,
        conv_mass_below: np.ndarray,
        conv_cmfmc_base: np.ndarray,
        conv_inv_denom: np.ndarray,
        conv_inv_denom_qc: np.ndarray,
        conv_internal_steps: int,
        conv_internal_dt_s: float,
        conv_qc_workspace: np.ndarray,
        conv_qb_num_workspace: np.ndarray,
    ) -> int:
        nlev, nlat, nlon, nlane = tracer_in.shape
        negative_count = 0
        ztodtgor = dt_s * _G0_M_PER_S2 / _RD_J_PER_KG_K
        if input_is_pressure_mass:
            for lev in range(nlev):
                for lon in range(nlon):
                    south_inv = 1.0 / input_mass_pressure_hpa[lev, 0, lon]
                    north_inv = 1.0 / input_mass_pressure_hpa[lev, nlat - 1, lon]
                    for lane in range(nlane):
                        south = tracer_in[lev, 0, lon, lane] * south_inv
                        north = tracer_in[lev, nlat - 1, lon, lane] * north_inv
                        if south < 0.0:
                            south = 1.0e-26
                        if north < 0.0:
                            north = 1.0e-26
                        tracer_in[lev, 1, lon, lane] = south
                        tracer_in[lev, nlat - 2, lon, lane] = north
        tile_lon = tracer_diffused_workspace.shape[2]
        for lat in prange(nlat):
            input_needs_conversion = (
                input_is_pressure_mass and lat != 1 and lat != nlat - 2
            )
            thread = get_thread_id()
            td = tracer_diffused_workspace[thread]
            bm = before_mass_workspace[thread]
            am = after_mass_workspace[thread]
            fr = qmx_workspace[thread, 0]
            adj = adjust_workspace[thread]
            qc = conv_qc_workspace[thread]
            qb_num = conv_qb_num_workspace[thread]
            for lon0 in range(0, nlon, tile_lon):
                tlen = nlon - lon0
                if tlen > tile_lon:
                    tlen = tile_lon
                negative_count += _vdiff_tile_to_workspace(
                    tracer_in, lat, lon0, tlen,
                    cch, zeh, termh, dry_mass, area_m2,
                    cgs, kvh, potbar, rpdel, rrho, tmp1,
                    dt_s, ztodtgor, start_level, surface_flux, has_flux,
                    input_mass_pressure_hpa, input_needs_conversion,
                    td, bm, am, fr, adj,
                )
                tile_has_conv = False
                for t in range(tlen):
                    if conv_top_active[lat, lon0 + t] >= 0:
                        tile_has_conv = True
                        break
                if tile_has_conv:
                    for lev in range(nlev):
                        for t in range(tlen):
                            for lane in range(nlane):
                                td[lev, t, lane] *= bm[t, lane]
                    _convect_tile_in_place(
                        td, lat, lon0, tlen,
                        cmfmc, dtrain, delp_dry, bmass,
                        conv_cloud_base, conv_top_active, conv_mixes,
                        conv_mass_below, conv_cmfmc_base,
                        conv_inv_denom, conv_inv_denom_qc,
                        conv_internal_steps, conv_internal_dt_s,
                        qc, qb_num,
                    )
                    for lev in range(nlev):
                        for t in range(tlen):
                            lon = lon0 + t
                            for lane in range(nlane):
                                tracer_out[lev, lat, lon, lane] = td[lev, t, lane]
                else:
                    for lev in range(nlev):
                        for t in range(tlen):
                            lon = lon0 + t
                            for lane in range(nlane):
                                tracer_out[lev, lat, lon, lane] = (
                                    td[lev, t, lane] * bm[t, lane]
                                )
        return negative_count

    @njit(nogil=True, pipeline_class=NoAliasCompiler)
    def _vdiff_convect_from_qt_to_out(
        qt: np.ndarray,
        tracer_out: np.ndarray,
        lat: int,
        lon0: int,
        tlen: int,
        cch: np.ndarray,
        zeh: np.ndarray,
        termh: np.ndarray,
        dry_mass: np.ndarray,
        area_m2: np.ndarray,
        cgs: np.ndarray,
        kvh: np.ndarray,
        potbar: np.ndarray,
        rpdel: np.ndarray,
        rrho: np.ndarray,
        tmp1: np.ndarray,
        dt_s: float,
        ztodtgor: float,
        start_level: int,
        surface_flux: np.ndarray,
        has_flux: bool,
        td: np.ndarray,
        bm: np.ndarray,
        am: np.ndarray,
        fr: np.ndarray,
        adj: np.ndarray,
        cmfmc: np.ndarray,
        dtrain: np.ndarray,
        delp_dry: np.ndarray,
        bmass: np.ndarray,
        conv_cloud_base: np.ndarray,
        conv_top_active: np.ndarray,
        conv_mixes: np.ndarray,
        conv_mass_below: np.ndarray,
        conv_cmfmc_base: np.ndarray,
        conv_inv_denom: np.ndarray,
        conv_inv_denom_qc: np.ndarray,
        conv_internal_steps: int,
        conv_internal_dt_s: float,
        qc: np.ndarray,
        qb_num: np.ndarray,
    ) -> int:
        """Run VDIFF -> Convection from L2-hot pre-converted qt into tracer_out."""
        nlev = qt.shape[0]
        nlane = qt.shape[2]
        negative_count = 0
        tile_has_flux = False
        if has_flux:
            for t in range(tlen):
                lon = lon0 + t
                for lane in range(nlane):
                    if surface_flux[lat, lon, lane] != 0.0:
                        tile_has_flux = True
                        break
                if tile_has_flux:
                    break

        if not tile_has_flux:
            for t in range(tlen):
                lon = lon0 + t
                mass0 = dry_mass[0, lat, lon]
                termh0 = termh[0, lat, lon]
                for lane in range(nlane):
                    value = qt[0, t, lane]
                    bm[t, lane] = value * mass0
                    td[0, t, lane] = value * termh0

            for lev in range(1, nlev - 1):
                for t in range(tlen):
                    lon = lon0 + t
                    cch_value = cch[lev, lat, lon]
                    termh_value = termh[lev, lat, lon]
                    mass = dry_mass[lev, lat, lon]
                    for lane in range(nlane):
                        value = qt[lev, t, lane]
                        bm[t, lane] += value * mass
                        td[lev, t, lane] = (
                            value + cch_value * td[lev - 1, t, lane]
                        ) * termh_value

            for t in range(tlen):
                lon = lon0 + t
                cch_bot = cch[nlev - 1, lat, lon]
                tmp1d = 1.0 / (
                    1.0 + cch_bot * (1.0 - zeh[nlev - 2, lat, lon])
                )
                mass_bot = dry_mass[nlev - 1, lat, lon]
                for lane in range(nlane):
                    value = qt[nlev - 1, t, lane]
                    bm[t, lane] += value * mass_bot
                    td[nlev - 1, t, lane] = (
                        value + cch_bot * td[nlev - 2, t, lane]
                    ) * tmp1d
        else:
            tile_had_cgs = False
            for t in range(tlen):
                lon = lon0 + t
                rrho_val = rrho[lat, lon]
                for lane in range(nlane):
                    fr[t, lane] = surface_flux[lat, lon, lane] * rrho_val
                    adj[t, lane] = False

            if start_level == 0:
                for t in range(tlen):
                    lon = lon0 + t
                    mass0 = dry_mass[0, lat, lon]
                    termh0 = termh[0, lat, lon]
                    cgs_next = cgs[1, lat, lon]
                    cgs_now = cgs[0, lat, lon]
                    if cgs_next == 0.0 and cgs_now == 0.0:
                        for lane in range(nlane):
                            value = qt[0, t, lane]
                            bm[t, lane] = value * mass0
                            td[0, t, lane] = value * termh0
                    else:
                        tile_had_cgs = True
                        scale = ztodtgor * rpdel[0, lat, lon]
                        term_next = potbar[1, lat, lon] * kvh[1, lat, lon]
                        term_now = potbar[0, lat, lon] * kvh[0, lat, lon]
                        for lane in range(nlane):
                            value = qt[0, t, lane]
                            bm[t, lane] = value * mass0
                            flux_rrho = fr[t, lane]
                            source = value + scale * (
                                term_next * (flux_rrho * cgs_next)
                                - term_now * (flux_rrho * cgs_now)
                            )
                            if source < 0.0:
                                adj[t, lane] = True
                            td[0, t, lane] = source * termh0
            else:
                for t in range(tlen):
                    lon = lon0 + t
                    mass0 = dry_mass[0, lat, lon]
                    termh0 = termh[0, lat, lon]
                    for lane in range(nlane):
                        value = qt[0, t, lane]
                        bm[t, lane] = value * mass0
                        td[0, t, lane] = value * termh0

            upper_stop = start_level if start_level < nlev - 1 else nlev - 1
            for lev in range(1, upper_stop):
                for t in range(tlen):
                    lon = lon0 + t
                    cch_value = cch[lev, lat, lon]
                    termh_value = termh[lev, lat, lon]
                    mass = dry_mass[lev, lat, lon]
                    for lane in range(nlane):
                        value = qt[lev, t, lane]
                        bm[t, lane] += value * mass
                        td[lev, t, lane] = (
                            value + cch_value * td[lev - 1, t, lane]
                        ) * termh_value

            lower_start = start_level if start_level > 1 else 1
            for lev in range(lower_start, nlev - 1):
                for t in range(tlen):
                    lon = lon0 + t
                    cch_value = cch[lev, lat, lon]
                    termh_value = termh[lev, lat, lon]
                    mass = dry_mass[lev, lat, lon]
                    cgs_next = cgs[lev + 1, lat, lon]
                    cgs_now = cgs[lev, lat, lon]
                    if cgs_next == 0.0 and cgs_now == 0.0:
                        for lane in range(nlane):
                            value = qt[lev, t, lane]
                            bm[t, lane] += value * mass
                            td[lev, t, lane] = (
                                value + cch_value * td[lev - 1, t, lane]
                            ) * termh_value
                    else:
                        tile_had_cgs = True
                        scale = ztodtgor * rpdel[lev, lat, lon]
                        term_next = (
                            potbar[lev + 1, lat, lon] * kvh[lev + 1, lat, lon]
                        )
                        term_now = potbar[lev, lat, lon] * kvh[lev, lat, lon]
                        for lane in range(nlane):
                            value = qt[lev, t, lane]
                            bm[t, lane] += value * mass
                            flux_rrho = fr[t, lane]
                            source = value + scale * (
                                term_next * (flux_rrho * cgs_next)
                                - term_now * (flux_rrho * cgs_now)
                            )
                            if source < 0.0:
                                adj[t, lane] = True
                            td[lev, t, lane] = (
                                source + cch_value * td[lev - 1, t, lane]
                            ) * termh_value

            for t in range(tlen):
                lon = lon0 + t
                cch_bot = cch[nlev - 1, lat, lon]
                tmp1d = 1.0 / (
                    1.0 + cch_bot * (1.0 - zeh[nlev - 2, lat, lon])
                )
                mass_bot = dry_mass[nlev - 1, lat, lon]
                tmp1_val = tmp1[lat, lon]
                if nlev - 1 >= start_level:
                    cgs_next = cgs[nlev, lat, lon]
                    cgs_now = cgs[nlev - 1, lat, lon]
                    if cgs_next == 0.0 and cgs_now == 0.0:
                        for lane in range(nlane):
                            value = qt[nlev - 1, t, lane]
                            bm[t, lane] += value * mass_bot
                            td[nlev - 1, t, lane] = (
                                value
                                + surface_flux[lat, lon, lane] * tmp1_val
                                + cch_bot * td[nlev - 2, t, lane]
                            ) * tmp1d
                    else:
                        tile_had_cgs = True
                        scale = ztodtgor * rpdel[nlev - 1, lat, lon]
                        term_next = potbar[nlev, lat, lon] * kvh[nlev, lat, lon]
                        term_now = (
                            potbar[nlev - 1, lat, lon] * kvh[nlev - 1, lat, lon]
                        )
                        for lane in range(nlane):
                            value = qt[nlev - 1, t, lane]
                            bm[t, lane] += value * mass_bot
                            flux_rrho = fr[t, lane]
                            source = value + scale * (
                                term_next * (flux_rrho * cgs_next)
                                - term_now * (flux_rrho * cgs_now)
                            )
                            if source < 0.0:
                                adj[t, lane] = True
                            td[nlev - 1, t, lane] = (
                                source
                                + surface_flux[lat, lon, lane] * tmp1_val
                                + cch_bot * td[nlev - 2, t, lane]
                            ) * tmp1d
                else:
                    for lane in range(nlane):
                        value = qt[nlev - 1, t, lane]
                        bm[t, lane] += value * mass_bot
                        td[nlev - 1, t, lane] = (
                            value
                            + surface_flux[lat, lon, lane] * tmp1_val
                            + cch_bot * td[nlev - 2, t, lane]
                        ) * tmp1d

            any_adjust = False
            if tile_had_cgs:
                for t in range(tlen):
                    for lane in range(nlane):
                        if adj[t, lane]:
                            any_adjust = True
                            break
                    if any_adjust:
                        break
            if any_adjust:
                for t in range(tlen):
                    lon = lon0 + t
                    cch_bot = cch[nlev - 1, lat, lon]
                    tmp1d = 1.0 / (
                        1.0 + cch_bot * (1.0 - zeh[nlev - 2, lat, lon])
                    )
                    tmp1_val = tmp1[lat, lon]
                    for lane in range(nlane):
                        if not adj[t, lane]:
                            continue
                        s0 = start_level
                        if s0 == 0:
                            td[0, t, lane] = qt[0, t, lane] * termh[0, lat, lon]
                            s0 = 1
                        for lev in range(s0, nlev - 1):
                            td[lev, t, lane] = (
                                qt[lev, t, lane]
                                + cch[lev, lat, lon] * td[lev - 1, t, lane]
                            ) * termh[lev, lat, lon]
                        td[nlev - 1, t, lane] = (
                            qt[nlev - 1, t, lane]
                            + surface_flux[lat, lon, lane] * tmp1_val
                            + cch_bot * td[nlev - 2, t, lane]
                        ) * tmp1d

        for lev in range(nlev - 2, -1, -1):
            for t in range(tlen):
                zeh_value = zeh[lev, lat, lon0 + t]
                for lane in range(nlane):
                    td[lev, t, lane] += zeh_value * td[lev + 1, t, lane]

        for t in range(tlen):
            for lane in range(nlane):
                am[t, lane] = 0.0
        for lev in range(nlev):
            for t in range(tlen):
                mass = dry_mass[lev, lat, lon0 + t]
                for lane in range(nlane):
                    value = td[lev, t, lane]
                    if value < 0.0:
                        negative_count += 1
                        value = 0.0
                        td[lev, t, lane] = 0.0
                    am[t, lane] += value * mass

        for t in range(tlen):
            lon = lon0 + t
            area_val = area_m2[lat, lon]
            for lane in range(nlane):
                ratio = 1.0
                if tile_has_flux:
                    bm[t, lane] += surface_flux[lat, lon, lane] * area_val * dt_s
                if abs(bm[t, lane]) > 0.0 and abs(am[t, lane]) > 0.0:
                    ratio = bm[t, lane] / am[t, lane]
                bm[t, lane] = ratio

        tile_has_conv = False
        for t in range(tlen):
            if conv_top_active[lat, lon0 + t] >= 0:
                tile_has_conv = True
                break
        if tile_has_conv:
            for lev in range(nlev):
                for t in range(tlen):
                    for lane in range(nlane):
                        td[lev, t, lane] *= bm[t, lane]
            _convect_tile_in_place(
                td, lat, lon0, tlen,
                cmfmc, dtrain, delp_dry, bmass,
                conv_cloud_base, conv_top_active, conv_mixes,
                conv_mass_below, conv_cmfmc_base,
                conv_inv_denom, conv_inv_denom_qc,
                conv_internal_steps, conv_internal_dt_s,
                qc, qb_num,
            )
            for lev in range(nlev):
                for t in range(tlen):
                    lon = lon0 + t
                    for lane in range(nlane):
                        tracer_out[lev, lat, lon, lane] = td[lev, t, lane]
        else:
            for lev in range(nlev):
                for t in range(tlen):
                    lon = lon0 + t
                    for lane in range(nlane):
                        tracer_out[lev, lat, lon, lane] = (
                            td[lev, t, lane] * bm[t, lane]
                        )
        return negative_count

    def _apply_fzppm_vdiff_convect_block_impl(
        q: np.ndarray,
        dq1: np.ndarray,
        delp1: np.ndarray,
        delp2: np.ndarray,
        wz: np.ndarray,
        normalized_vertical_courant: np.ndarray,
        fill: bool,
        q_tile_z: np.ndarray,
        dpi_z: np.ndarray,
        dc_z: np.ndarray,
        al_z: np.ndarray,
        ar_z: np.ndarray,
        a6_z: np.ndarray,
        prev_flux_z: np.ndarray,
        col_neg_z: np.ndarray,
        cch: np.ndarray,
        zeh: np.ndarray,
        termh: np.ndarray,
        dry_mass: np.ndarray,
        area_m2: np.ndarray,
        cgs: np.ndarray,
        kvh: np.ndarray,
        potbar: np.ndarray,
        rpdel: np.ndarray,
        rrho: np.ndarray,
        tmp1: np.ndarray,
        dt_s: float,
        start_level: int,
        surface_flux: np.ndarray,
        has_flux: bool,
        tracer_diffused_workspace: np.ndarray,
        before_mass_workspace: np.ndarray,
        after_mass_workspace: np.ndarray,
        qmx_workspace: np.ndarray,
        adjust_workspace: np.ndarray,
        cmfmc: np.ndarray,
        dtrain: np.ndarray,
        delp_dry: np.ndarray,
        bmass: np.ndarray,
        conv_cloud_base: np.ndarray,
        conv_top_active: np.ndarray,
        conv_mixes: np.ndarray,
        conv_mass_below: np.ndarray,
        conv_cmfmc_base: np.ndarray,
        conv_inv_denom: np.ndarray,
        conv_inv_denom_qc: np.ndarray,
        conv_internal_steps: int,
        conv_internal_dt_s: float,
        conv_qc_workspace: np.ndarray,
        conv_qb_num_workspace: np.ndarray,
    ) -> int:
        """L2-fused FZPPM + qck_fill -> VDIFF -> Convection per (lat, tile) strip."""
        _nlev, nlat, nlon, _nlane = q.shape
        has_precomputed_courant = normalized_vertical_courant.size != 0
        tile_lon = q_tile_z.shape[2]
        negative_count = 0
        ztodtgor = dt_s * _G0_M_PER_S2 / _RD_J_PER_KG_K
        for j in prange(nlat):
            if j == 1 or j == nlat - 2:
                continue
            do_fill_row = fill and j >= 2 and j <= nlat - 3
            thread = get_thread_id()
            qt = q_tile_z[thread]
            dpi = dpi_z[thread]
            dc = dc_z[thread]
            al = al_z[thread]
            ar = ar_z[thread]
            a6 = a6_z[thread]
            pf = prev_flux_z[thread]
            col_neg = col_neg_z[thread]
            td = tracer_diffused_workspace[thread]
            bm = before_mass_workspace[thread]
            am = after_mass_workspace[thread]
            fr = qmx_workspace[thread, 0]
            adj = adjust_workspace[thread]
            qc = conv_qc_workspace[thread]
            qb_num = conv_qb_num_workspace[thread]
            for lon0 in range(0, nlon, tile_lon):
                tlen = nlon - lon0
                if tlen > tile_lon:
                    tlen = tile_lon
                _fzppm_tile_to_vmr_qt(
                    delp1, delp2, wz, normalized_vertical_courant,
                    has_precomputed_courant, dq1, q,
                    j, lon0, tlen, do_fill_row,
                    qt, dpi, dc, al, ar, a6, pf, col_neg,
                )
                negative_count += _vdiff_convect_from_qt_to_out(
                    qt, q, j, lon0, tlen,
                    cch, zeh, termh, dry_mass, area_m2,
                    cgs, kvh, potbar, rpdel, rrho, tmp1,
                    dt_s, ztodtgor, start_level, surface_flux, has_flux,
                    td, bm, am, fr, adj,
                    cmfmc, dtrain, delp_dry, bmass,
                    conv_cloud_base, conv_top_active, conv_mixes,
                    conv_mass_below, conv_cmfmc_base,
                    conv_inv_denom, conv_inv_denom_qc,
                    conv_internal_steps, conv_internal_dt_s,
                    qc, qb_num,
                )
                if j == 0:
                    negative_count += _vdiff_convect_from_qt_to_out(
                        qt, q, 1, lon0, tlen,
                        cch, zeh, termh, dry_mass, area_m2,
                        cgs, kvh, potbar, rpdel, rrho, tmp1,
                        dt_s, ztodtgor, start_level, surface_flux, has_flux,
                        td, bm, am, fr, adj,
                        cmfmc, dtrain, delp_dry, bmass,
                        conv_cloud_base, conv_top_active, conv_mixes,
                        conv_mass_below, conv_cmfmc_base,
                        conv_inv_denom, conv_inv_denom_qc,
                        conv_internal_steps, conv_internal_dt_s,
                        qc, qb_num,
                    )
                elif j == nlat - 1:
                    negative_count += _vdiff_convect_from_qt_to_out(
                        qt, q, nlat - 2, lon0, tlen,
                        cch, zeh, termh, dry_mass, area_m2,
                        cgs, kvh, potbar, rpdel, rrho, tmp1,
                        dt_s, ztodtgor, start_level, surface_flux, has_flux,
                        td, bm, am, fr, adj,
                        cmfmc, dtrain, delp_dry, bmass,
                        conv_cloud_base, conv_top_active, conv_mixes,
                        conv_mass_below, conv_cmfmc_base,
                        conv_inv_denom, conv_inv_denom_qc,
                        conv_internal_steps, conv_internal_dt_s,
                        qc, qb_num,
                    )
        return negative_count

    _apply_vdiff_block_serial = njit(nogil=True, pipeline_class=NoAliasCompiler)(
        _apply_vdiff_block_impl
    )
    _apply_vdiff_block_spatial = njit(
        parallel=True,
        nogil=True,
        cache=True,
        pipeline_class=NoAliasCompiler,
    )(
        _apply_vdiff_block_impl
    )
    _apply_vdiff_convect_block_serial = njit(
        nogil=True, pipeline_class=NoAliasCompiler
    )(
        _apply_vdiff_convect_block_impl
    )
    _apply_vdiff_convect_block_spatial = njit(
        parallel=True,
        nogil=True,
        cache=True,
        pipeline_class=NoAliasCompiler,
    )(
        _apply_vdiff_convect_block_impl
    )
    _apply_fzppm_vdiff_convect_block_serial = njit(
        nogil=True, pipeline_class=NoAliasCompiler
    )(
        _apply_fzppm_vdiff_convect_block_impl
    )
    _apply_fzppm_vdiff_convect_block_spatial = njit(
        parallel=True,
        nogil=True,
        cache=True,
        pipeline_class=NoAliasCompiler,
    )(
        _apply_fzppm_vdiff_convect_block_impl
    )

else:
    _apply_vdiff_block_serial = None
    _apply_vdiff_block_spatial = None
    _apply_vdiff_convect_block_serial = None
    _apply_vdiff_convect_block_spatial = None
    _apply_fzppm_vdiff_convect_block_serial = None
    _apply_fzppm_vdiff_convect_block_spatial = None


@dataclass
class _VdiffOneBlockWorkspace:
    shape: tuple[int, int, int, int, int]
    plan: VdiffPlanWorkspace
    tracer_out: np.ndarray
    tracer_diffused: np.ndarray
    before_mass: np.ndarray
    after_mass: np.ndarray
    qmx: np.ndarray
    adjust: np.ndarray
    input_converted: np.ndarray


_VDIFF_ONE_BLOCK_WORKSPACES = threading.local()


def _get_vdiff_one_block_workspace(
    workers: int, nlev: int, nlat: int, nlon: int, ntracer: int
) -> _VdiffOneBlockWorkspace:
    shape = (workers, nlev, nlat, nlon, ntracer)
    existing = getattr(_VDIFF_ONE_BLOCK_WORKSPACES, "workspace", None)
    if existing is not None and existing.shape == shape:
        return existing
    tile_lon = min(nlon, _VDIFF_LON_TILE)
    workspace = _VdiffOneBlockWorkspace(
        shape=shape,
        plan=make_vdiff_plan_workspace(nlev, nlat, nlon, diagnostics=True),
        tracer_out=np.empty((nlev, nlat, nlon, ntracer), dtype=np.float64),
        tracer_diffused=np.empty((workers, nlev, tile_lon, ntracer), dtype=np.float64),
        before_mass=np.empty((workers, tile_lon, ntracer), dtype=np.float64),
        after_mass=np.empty((workers, tile_lon, ntracer), dtype=np.float64),
        qmx=np.empty((workers, 1, tile_lon, ntracer), dtype=np.float64),
        adjust=np.empty((workers, tile_lon, ntracer), dtype=np.bool_),
        input_converted=np.empty((nlev, nlat, nlon, ntracer), dtype=np.float64),
    )
    _VDIFF_ONE_BLOCK_WORKSPACES.workspace = workspace
    return workspace


@synchronized_transport_numba
def run_vdiff_one_block_compiled(
    *,
    tracer_top: np.ndarray,
    u_top: np.ndarray,
    v_top: np.ndarray,
    temperature_top: np.ndarray,
    sphu_top: np.ndarray,
    pmid_hpa: np.ndarray,
    pint_hpa: np.ndarray,
    virtual_temperature_top: np.ndarray,
    bxheight_top: np.ndarray,
    dry_mass_top: np.ndarray,
    pblh_m: np.ndarray,
    hflux_w_m2: np.ndarray,
    water_flux_kg_m2_s: np.ndarray,
    surface_flux_kg_m2_s: np.ndarray,
    ustar_m_s: np.ndarray,
    area_m2: np.ndarray,
    dt_s: float,
    workers: int,
    diagnostics: bool,
    reuse_output: bool,
    output_buffer: np.ndarray | None,
    input_mass_pressure_hpa: np.ndarray | None,
):
    """Run the shared prepare/apply VDIFF path for one canonical tracer block."""

    if _apply_vdiff_block_spatial is None:
        raise RuntimeError("numba is not available")
    nlev, nlat, nlon, ntracer = tracer_top.shape
    workspace = _get_vdiff_one_block_workspace(workers, nlev, nlat, nlon, ntracer)
    tracer_input = tracer_top
    if input_mass_pressure_hpa is not None:
        nb._finalize_deferred_tpcore_poles_numba_kernel(tracer_top, input_mass_pressure_hpa)
        np.copyto(workspace.input_converted, tracer_top)
        for lat in range(nlat):
            if lat == 1 or lat == nlat - 2:
                continue
            workspace.input_converted[:, lat, :, :] *= (
                1.0 / input_mass_pressure_hpa[:, lat, :]
            )[..., np.newaxis]
            converted = workspace.input_converted[:, lat, :, :]
            converted[converted < 0.0] = 1.0e-26
        tracer_input = workspace.input_converted
    if output_buffer is not None:
        tracer_out = np.asarray(output_buffer)
        if tracer_out.shape != tracer_top.shape or tracer_out.dtype != np.float64:
            raise ValueError("output_buffer must match tracer_conc shape and float64 dtype")
        if not tracer_out.flags.c_contiguous or not tracer_out.flags.writeable:
            raise ValueError("output_buffer must be writable and C-contiguous")
        if np.shares_memory(tracer_out, tracer_top):
            raise ValueError("output_buffer must not overlap tracer_conc")
    elif reuse_output and not np.shares_memory(tracer_top, workspace.tracer_out):
        tracer_out = workspace.tracer_out
    else:
        tracer_out = np.empty_like(tracer_top)

    initial_mass = (
        nb._tracer_working_mass_numba_kernel(tracer_input, dry_mass_top)
        if diagnostics
        else np.empty((0,), dtype=np.float64)
    )
    plan = prepare_vdiff_met_plan(
        u_top=u_top,
        v_top=v_top,
        temperature_top=temperature_top,
        sphu_top=sphu_top,
        pmid_hpa=pmid_hpa,
        pint_hpa=pint_hpa,
        virtual_temperature_top=virtual_temperature_top,
        bxheight_top=bxheight_top,
        dry_mass_top=dry_mass_top,
        pblh_m=pblh_m,
        hflux_w_m2=hflux_w_m2,
        water_flux_kg_m2_s=water_flux_kg_m2_s,
        ustar_m_s=ustar_m_s,
        area_m2=area_m2,
        dt_s=dt_s,
        workers=workers,
        workspace=workspace.plan,
    )
    negative_count = _apply_vdiff_block_spatial(
        tracer_input,
        tracer_out,
        plan.cch,
        plan.zeh,
        plan.termh,
        plan.dry_mass,
        plan.area_m2,
        plan.cgs,
        plan.kvh,
        plan.potbar,
        plan.rpdel,
        plan.rrho,
        plan.tmp1,
        plan.dt_s,
        plan.start_level,
        surface_flux_kg_m2_s,
        bool(np.any(surface_flux_kg_m2_s != 0.0)),
        pmid_hpa,
        False,
        workspace.tracer_diffused,
        workspace.before_mass,
        workspace.after_mass,
        workspace.qmx,
        workspace.adjust,
    )
    final_mass = (
        nb._tracer_working_mass_numba_kernel(tracer_out, dry_mass_top)
        if diagnostics
        else np.empty((0,), dtype=np.float64)
    )
    empty = np.empty((0,), dtype=np.float64)
    return VdiffDrResult(
        tracer_conc=tracer_out,
        specific_humidity_kg_kg=(
            plan.specific_humidity_after
            if reuse_output and not diagnostics
            else plan.specific_humidity_after.copy()
        ),
        kvh_m2_s=plan.kvh if diagnostics else empty,
        kvm_m2_s=workspace.plan.diagnostic_kvm if diagnostics else empty,
        pbl_top_m=np.asarray(pblh_m).copy(),
        tpert_k=workspace.plan.diagnostic_tpert if diagnostics else empty,
        qpert_kg_kg=workspace.plan.diagnostic_qpert if diagnostics else empty,
        negative_count_before_clip=int(negative_count),
        negative_count_after_clip=0,
        initial_tracer_mass=initial_mass,
        final_tracer_mass=final_mass,
    )


@wraps(_reference.run_vdiffdr_one_step)
def run_vdiffdr_one_step(*args, **kwargs):
    """Run VDIFF through the reference or compiled operator implementation."""

    if nb._numba_vdiff_enabled():
        kwargs["_compiled_impl"] = run_vdiff_one_block_compiled
        kwargs["_compiled_workers"] = nb._numba_vdiff_thread_count()
        kwargs["_mass_impl"] = nb._tracer_working_mass_numba
    return _reference.run_vdiffdr_one_step(*args, **kwargs)
