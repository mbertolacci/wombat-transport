"""Numba-accelerated TPCORE kernels.

This module contains numerical kernels only; operator dispatch and workspaces
live in ``_operator.py``.
"""

from __future__ import annotations

import threading

import numpy as np

from wombat_transport.transport.numba_control import configure_numba_threads
from wombat_transport.transport.numba_control import NoAliasCompiler
from wombat_transport.transport.numba_control import synchronized_transport_numba
from wombat_transport.transport.numba_control import numba_available_and_enabled
from wombat_transport.transport.numba_control import numba_mode
from wombat_transport.transport.tpcore.types import TpcoreSetup

try:  # Optional acceleration dependency.
    from numba import get_thread_id
    from numba import njit
    from numba import prange
except ImportError:  # pragma: no cover - exercised in environments without numba.
    get_thread_id = None
    njit = None
    prange = range


_NUMBA_AVAILABLE = njit is not None
_TPCORE_NUMBA_WORKSPACES = threading.local()
_EMPTY_NORMALIZED_VERTICAL_COURANT = np.empty((0, 0, 0), dtype=np.float64)
_TPCORE_YTP_TILE_SERIAL = 36
_TPCORE_YTP_TILE_SPATIAL = 18
_TPCORE_FZPPM_TILE = 18


def _make_ytp_streaming_workspace(
    nthreads: int, tile_i: int, nlon: int, ntracer: int
) -> tuple[np.ndarray, ...]:
    tile = max(1, min(nlon, tile_i))
    return (
        np.empty((nthreads, 8, tile, ntracer), dtype=np.float64),
        np.empty((nlon, ntracer), dtype=np.float64),
        np.empty((nlon, ntracer), dtype=np.float64),
    )


def _make_fzppm_tiled_workspace(
    nthreads: int, nlev: int, nlon: int, ntracer: int
) -> tuple[np.ndarray, ...]:
    tile = max(1, min(nlon, _TPCORE_FZPPM_TILE))
    return (
        np.empty((nthreads, nlev, tile, ntracer), dtype=np.float64),
        np.empty((nthreads, max(1, nlev - 1), tile, ntracer), dtype=np.float64),
        np.empty((nthreads, nlev, tile, ntracer), dtype=np.float64),
        np.empty((nthreads, nlev, tile, ntracer), dtype=np.float64),
        np.empty((nthreads, nlev, tile, ntracer), dtype=np.float64),
        np.empty((nthreads, nlev, tile, ntracer), dtype=np.float64),
        np.empty((nthreads, tile, ntracer), dtype=np.float64),
        np.empty((nthreads, tile), dtype=np.bool_),
    )


class _TpcoreNumbaWorkspace:
    __slots__ = (
        "shape",
        "nthreads",
        "q",
        "dq1",
        "qqu",
        "qqv",
        "x_workspace",
        "y_workspace",
        "y_stream_workspace",
        "z_workspace",
        "z_tiled_workspace",
        "ua",
        "va",
        "jn",
        "js",
    )

    def __init__(self, nlev: int, nlat: int, nlon: int, ntracer: int, nthreads: int) -> None:
        self.shape = (nlev, nlat, nlon, ntracer)
        self.nthreads = nthreads
        self.q = np.empty((nlev, nlat, nlon, ntracer), dtype=np.float64)
        self.dq1 = np.empty((nlev, nlat, nlon, ntracer), dtype=np.float64)
        self.qqu = np.empty((nlat, nlon, ntracer), dtype=np.float64)
        self.qqv = np.empty((nlat, nlon, ntracer), dtype=np.float64)
        self.x_workspace = _make_xtp_numba_workspace(nthreads, nlat, nlon, ntracer)
        self.y_workspace = _make_ytp_numba_workspace(nthreads, nlat, nlon, ntracer)
        self.y_stream_workspace = _make_ytp_streaming_workspace(
            nthreads, _TPCORE_YTP_TILE_SPATIAL, nlon, ntracer
        )
        self.z_workspace = _make_fzppm_numba_workspace(nthreads, nlev, ntracer)
        self.z_tiled_workspace = _make_fzppm_tiled_workspace(
            nthreads, nlev, nlon, ntracer
        )
        self.ua = np.empty((nlev, nlat, nlon), dtype=np.float64)
        self.va = np.empty((nlev, nlat, nlon), dtype=np.float64)
        self.jn = np.empty(nlev, dtype=np.int64)
        self.js = np.empty(nlev, dtype=np.int64)


def _get_tpcore_numba_workspace(
    nlev: int,
    nlat: int,
    nlon: int,
    ntracer: int,
    nthreads: int,
) -> _TpcoreNumbaWorkspace:
    shape = (nlev, nlat, nlon, ntracer)
    workspace = getattr(_TPCORE_NUMBA_WORKSPACES, "workspace", None)
    if workspace is None or workspace.shape != shape or workspace.nthreads != nthreads:
        workspace = _TpcoreNumbaWorkspace(nlev, nlat, nlon, ntracer, nthreads)
        _TPCORE_NUMBA_WORKSPACES.workspace = workspace
    return workspace

def _xtp_batch_numba(
    dq1: np.ndarray,
    qqv: np.ndarray,
    pu: np.ndarray,
    cx: np.ndarray,
    xmass: np.ndarray,
    jn: int,
    js: int,
    workspace: tuple[np.ndarray, ...],
) -> None:
    if not _NUMBA_AVAILABLE:
        raise RuntimeError("numba is not available")
    _xtp_batch_numba_kernel(dq1, qqv, pu, cx, xmass, jn, js, *workspace)


def _ytp_batch_numba(
    dq1: np.ndarray,
    qqu: np.ndarray,
    qqv: np.ndarray,
    cy: np.ndarray,
    ymass: np.ndarray,
    geofac: np.ndarray,
    geofac_pc: float,
    workspace: tuple[np.ndarray, ...],
) -> None:
    if not _NUMBA_AVAILABLE:
        raise RuntimeError("numba is not available")
    _ytp_batch_numba_kernel(dq1, qqu, qqv, cy, ymass, geofac, geofac_pc, *workspace)


def _calc_advec_cross_terms_batch_numba(
    q: np.ndarray,
    ua: np.ndarray,
    va: np.ndarray,
    jn: int,
    js: int,
    qqu: np.ndarray,
    qqv: np.ndarray,
) -> None:
    if not _NUMBA_AVAILABLE:
        raise RuntimeError("numba is not available")
    _calc_advec_cross_terms_batch_numba_kernel(q, ua, va, jn, js, qqu, qqv)


def _xadv_dao2_batch_numba(qqv: np.ndarray, ua: np.ndarray, jn: int, js: int, adx: np.ndarray) -> None:
    if not _NUMBA_AVAILABLE:
        raise RuntimeError("numba is not available")
    _xadv_dao2_batch_numba_kernel(qqv, ua, jn, js, adx)


def _yadv_dao2_batch_numba(qqu: np.ndarray, va: np.ndarray, ady: np.ndarray) -> None:
    if not _NUMBA_AVAILABLE:
        raise RuntimeError("numba is not available")
    _yadv_dao2_batch_numba_kernel(qqu, va, ady)


def _make_tpcore_prepass_numba_workspace(nlat: int, nlon: int, ntracer: int) -> tuple[np.ndarray, ...]:
    return (
        np.empty((nlat, nlon, ntracer), dtype=np.float64),
        np.empty((nlat, nlon, ntracer), dtype=np.float64),
        np.empty((nlat, nlon, ntracer), dtype=np.float64),
        np.empty((nlat, nlon, ntracer), dtype=np.float64),
    )


def _make_xtp_numba_workspace(nthreads: int, nlat: int, nlon: int, ntracer: int) -> tuple[np.ndarray, ...]:
    return (
        np.empty((nthreads, nlon, ntracer), dtype=np.float64),
        np.empty((nthreads, nlon, ntracer), dtype=np.float64),
        np.empty((nthreads, nlon, ntracer), dtype=np.float64),
        np.empty((nthreads, nlon, ntracer), dtype=np.float64),
        np.empty((nthreads, nlon, ntracer), dtype=np.float64),
        np.empty((nthreads, nlon, ntracer), dtype=np.float64),
        np.empty((nthreads, nlon, ntracer), dtype=np.float64),
    )


def _make_ytp_numba_workspace(nthreads: int, nlat: int, nlon: int, ntracer: int) -> tuple[np.ndarray, ...]:
    return (
        np.empty((nthreads, nlat, ntracer), dtype=np.float64),
        np.empty((nthreads, nlat, ntracer), dtype=np.float64),
        np.empty((nthreads, nlat, ntracer), dtype=np.float64),
        np.empty((nthreads, nlat, ntracer), dtype=np.float64),
        np.empty((nlon, ntracer), dtype=np.float64),
        np.empty((nlon, ntracer), dtype=np.float64),
        np.empty((nlon, ntracer), dtype=np.float64),
        np.empty((nlon, ntracer), dtype=np.float64),
    )


def _make_fzppm_numba_workspace(nthreads: int, nlev: int, ntracer: int) -> tuple[np.ndarray, ...]:
    return (
        np.empty((nthreads, nlev, ntracer), dtype=np.float64),
        np.empty((nthreads, nlev, ntracer), dtype=np.float64),
        np.empty((nthreads, nlev, ntracer), dtype=np.float64),
        np.empty((nthreads, nlev, ntracer), dtype=np.float64),
        np.empty((nthreads, nlev, ntracer), dtype=np.float64),
        np.empty((nthreads, nlev, ntracer), dtype=np.float64),
        np.empty((nthreads, ntracer), dtype=np.float64),
    )


@synchronized_transport_numba
def _advect_tracers_fused_numba(
    *,
    tracer_conc: np.ndarray,
    setup: TpcoreSetup,
    area_m2: np.ndarray,
    fill: bool,
    reuse_output: bool = False,
    reuse_input: bool = False,
    defer_finalization: bool = False,
) -> np.ndarray:
    if not _NUMBA_AVAILABLE:
        raise RuntimeError("numba is not available")
    nlev, nlat, nlon, ntracer = tracer_conc.shape
    nthreads = configure_numba_threads(available=_NUMBA_AVAILABLE)
    workspace = _get_tpcore_numba_workspace(nlev, nlat, nlon, ntracer, nthreads)
    if reuse_input:
        if not tracer_conc.flags.c_contiguous or not tracer_conc.flags.writeable:
            raise ValueError("reuse_input requires a writable C-contiguous tracer array")
        q = tracer_conc
    else:
        q = workspace.q
        np.copyto(q, tracer_conc)
    dq1 = workspace.dq1 if reuse_output else np.empty_like(q)
    _set_cross_terms_numba_kernel(setup.cx, setup.cy, workspace.ua, workspace.va)
    _set_jn_js_numba_kernel(setup.cx, workspace.jn, workspace.js)
    _advect_tracers_fast_numba_kernel(
        q,
        dq1,
        setup.delp1_hpa,
        setup.delp2_hpa,
        setup.pu_hpa,
        setup.xmass_hpa,
        setup.ymass_hpa,
        setup.vertical_mass_flux_hpa,
        _EMPTY_NORMALIZED_VERTICAL_COURANT,
        setup.cx,
        setup.cy,
        setup.geofac,
        setup.geofac_pc,
        workspace.ua,
        workspace.va,
        workspace.jn,
        workspace.js,
        area_m2[:, 0],
        bool(fill),
        workspace.qqu,
        workspace.qqv,
        *workspace.x_workspace,
        workspace.y_stream_workspace[0],
        workspace.y_stream_workspace[1],
        workspace.y_stream_workspace[2],
        workspace.y_workspace[6],
        workspace.y_workspace[7],
        *workspace.z_tiled_workspace,
        not defer_finalization,
    )
    return dq1


def _numba_tpcore_mode() -> str:
    return numba_mode()


def _numba_tpcore_enabled() -> bool:
    return numba_available_and_enabled(available=_NUMBA_AVAILABLE)


def _numba_tpcore_z_enabled() -> bool:
    return _numba_tpcore_enabled()


def _numba_tpcore_x_enabled() -> bool:
    return _numba_tpcore_enabled()


def _numba_tpcore_y_enabled() -> bool:
    return _numba_tpcore_enabled()


def _numba_tpcore_prepass_enabled() -> bool:
    return _numba_tpcore_enabled()


def _finalize_tpcore_output_numba(dq1: np.ndarray, delp2: np.ndarray) -> None:
    if not _NUMBA_AVAILABLE:
        raise RuntimeError("numba is not available")
    _finalize_tpcore_output_numba_kernel(dq1, delp2)


def _fzppm_batch_numba(delp1: np.ndarray, wz: np.ndarray, dq1: np.ndarray, q: np.ndarray) -> None:
    if not _NUMBA_AVAILABLE:
        raise RuntimeError("numba is not available")
    nthreads = configure_numba_threads(available=_NUMBA_AVAILABLE)
    workspace = _make_fzppm_numba_workspace(nthreads, q.shape[0], q.shape[3])
    _fzppm_batch_numba_kernel(
        delp1, wz, _EMPTY_NORMALIZED_VERTICAL_COURANT, dq1, q, *workspace
    )


def _normalized_vertical_courant_numba(
    delp1: np.ndarray, wz: np.ndarray
) -> np.ndarray:
    if not _NUMBA_AVAILABLE:
        raise RuntimeError("numba is not available")
    result = np.empty_like(wz)
    _normalized_vertical_courant_numba_kernel(delp1, wz, result)
    return result


if njit is not None:

    @njit(cache=True, parallel=True, nogil=True)
    def _normalized_vertical_courant_numba_kernel(
        delp1: np.ndarray, wz: np.ndarray, result: np.ndarray
    ) -> None:
        nlev, nlat, nlon = wz.shape
        for lev in prange(nlev - 1):
            for lat in range(nlat):
                for lon in range(nlon):
                    if wz[lev, lat, lon] > 0.0:
                        result[lev, lat, lon] = (
                            wz[lev, lat, lon] / delp1[lev, lat, lon]
                        )
                    else:
                        result[lev, lat, lon] = (
                            wz[lev, lat, lon] / delp1[lev + 1, lat, lon]
                        )
        for lat in range(nlat):
            for lon in range(nlon):
                result[nlev - 1, lat, lon] = 0.0

    @njit(cache=True, parallel=True, nogil=True, fastmath={"contract"})
    def _set_cross_terms_numba_kernel(cx: np.ndarray, cy: np.ndarray, ua: np.ndarray, va: np.ndarray) -> None:
        nlev = cx.shape[0]
        nlat = cx.shape[1]
        nlon = cx.shape[2]
        j1p = 2
        j2p = nlat - 3
        for level in prange(nlev):
            for j in range(nlat):
                for i in range(nlon):
                    ua[level, j, i] = 0.0
                    va[level, j, i] = 0.0
            for j in range(j1p, j2p + 1):
                for i in range(nlon - 1):
                    ua[level, j, i] = 0.5 * (cx[level, j, i] + cx[level, j, i + 1])
                ua[level, j, nlon - 1] = 0.5 * (cx[level, j, nlon - 1] + cx[level, j, 0])
            for j in range(1, nlat - 1):
                for i in range(nlon):
                    va[level, j, i] = 0.5 * (cy[level, j, i] + cy[level, j + 1, i])


    @njit(cache=True, nogil=True)
    def _set_jn_js_numba_kernel(cx: np.ndarray, jn: np.ndarray, js: np.ndarray) -> None:
        nlev = cx.shape[0]
        nlat = cx.shape[1]
        nlon = cx.shape[2]
        j1p = 2
        j2p = nlat - 3
        js0 = (nlat + 1) // 2 - 1
        jn0 = nlat - (js0 + 1)
        for level in range(nlev):
            js_value = j1p
            for j in range(min(nlat - 1, js0), max(0, j1p) - 1, -1):
                found = False
                for i in range(nlon):
                    if abs(cx[level, j, i]) > 1.0:
                        found = True
                        break
                if found:
                    js_value = j
                    break
            jn_value = j2p
            for j in range(max(0, jn0), min(nlat - 1, j2p) + 1):
                found = False
                for i in range(nlon):
                    if abs(cx[level, j, i]) > 1.0:
                        found = True
                        break
                if found:
                    jn_value = j
                    break
            js[level] = js_value
            jn[level] = jn_value

    @njit(cache=True, parallel=True, nogil=True, pipeline_class=NoAliasCompiler)
    def _average_const_poles_batch_numba_kernel(q: np.ndarray, delp1: np.ndarray, area_1d: np.ndarray) -> None:
        nlat = q.shape[0]
        nlon = q.shape[1]
        ntracer = q.shape[2]

        south_denom = 0.0
        north_denom = 0.0
        for j in range(2):
            area = area_1d[j]
            for i in range(nlon):
                south_denom += delp1[j, i] * area
        for j in range(nlat - 2, nlat):
            area = area_1d[j]
            for i in range(nlon):
                north_denom += delp1[j, i] * area

        for tracer in prange(ntracer):
            south = 0.0
            north = 0.0
            for j in range(2):
                area = area_1d[j]
                for i in range(nlon):
                    south += q[j, i, tracer] * delp1[j, i] * area
            for j in range(nlat - 2, nlat):
                area = area_1d[j]
                for i in range(nlon):
                    north += q[j, i, tracer] * delp1[j, i] * area
            south /= south_denom
            north /= north_denom
            for j in range(2):
                for i in range(nlon):
                    q[j, i, tracer] = south
            for j in range(nlat - 2, nlat):
                for i in range(nlon):
                    q[j, i, tracer] = north


    @njit(cache=True, parallel=True, nogil=True, pipeline_class=NoAliasCompiler)
    def _init_dq_mass_numba_kernel(q: np.ndarray, dq1: np.ndarray, delp1: np.ndarray) -> None:
        nlat = q.shape[0]
        nlon = q.shape[1]
        ntracer = q.shape[2]
        for cell in prange(nlat * nlon):
            j = cell // nlon
            i = cell - j * nlon
            mass = delp1[j, i]
            for tracer in range(ntracer):
                dq1[j, i, tracer] = q[j, i, tracer] * mass


    @njit(cache=True, nogil=True)
    def _qckxyz_batch_numba_kernel(dq1: np.ndarray) -> None:
        nlev = dq1.shape[0]
        nlat = dq1.shape[1]
        nlon = dq1.shape[2]
        ntracer = dq1.shape[3]
        j1p = 2
        j2p = nlat - 3
        for j in range(j1p, j2p + 1):
            for i in range(nlon):
                for tracer in range(ntracer):
                    if dq1[0, j, i, tracer] < 0.0:
                        dq1[1, j, i, tracer] += dq1[0, j, i, tracer]
                        dq1[0, j, i, tracer] = 0.0
                    for k in range(1, nlev - 1):
                        if dq1[k, j, i, tracer] < 0.0:
                            qup = dq1[k - 1, j, i, tracer]
                            qly = -dq1[k, j, i, tracer]
                            dup = min(qly, qup)
                            dq1[k - 1, j, i, tracer] = qup - dup
                            dq1[k, j, i, tracer] = dup - qly
                            dq1[k + 1, j, i, tracer] += dq1[k, j, i, tracer]
                            dq1[k, j, i, tracer] = 0.0
                    if dq1[nlev - 1, j, i, tracer] < 0.0:
                        qup = dq1[nlev - 2, j, i, tracer]
                        qly = -dq1[nlev - 1, j, i, tracer]
                        dup = min(qly, qup)
                        dq1[nlev - 2, j, i, tracer] = qup - dup
                        dq1[nlev - 1, j, i, tracer] = 0.0


    @njit(cache=True, nogil=True)
    def _qckxyz_needs_fill_numba_kernel(dq1: np.ndarray) -> bool:
        nlev = dq1.shape[0]
        nlat = dq1.shape[1]
        nlon = dq1.shape[2]
        ntracer = dq1.shape[3]
        j1p = 2
        j2p = nlat - 3
        for k in range(nlev):
            for j in range(j1p, j2p + 1):
                for i in range(nlon):
                    for tracer in range(ntracer):
                        if dq1[k, j, i, tracer] < 0.0:
                            return True
        return False


    @njit(cache=True, parallel=True, nogil=True)
    def _qckxyz_columns_numba_kernel(dq1: np.ndarray) -> None:
        nlev = dq1.shape[0]
        nlat = dq1.shape[1]
        nlon = dq1.shape[2]
        ntracer = dq1.shape[3]
        j1p = 2
        nrows = nlat - 4
        for column in prange(nrows * nlon):
            j = j1p + column // nlon
            i = column % nlon
            needs_fill = False
            for k in range(nlev):
                for tracer in range(ntracer):
                    if dq1[k, j, i, tracer] < 0.0:
                        needs_fill = True
                        break
                if needs_fill:
                    break
            if not needs_fill:
                continue

            for tracer in range(ntracer):
                if dq1[0, j, i, tracer] < 0.0:
                    dq1[1, j, i, tracer] += dq1[0, j, i, tracer]
                    dq1[0, j, i, tracer] = 0.0
                for k in range(1, nlev - 1):
                    if dq1[k, j, i, tracer] < 0.0:
                        qup = dq1[k - 1, j, i, tracer]
                        qly = -dq1[k, j, i, tracer]
                        dup = min(qly, qup)
                        dq1[k - 1, j, i, tracer] = qup - dup
                        dq1[k, j, i, tracer] = dup - qly
                        dq1[k + 1, j, i, tracer] += dq1[k, j, i, tracer]
                        dq1[k, j, i, tracer] = 0.0
                if dq1[nlev - 1, j, i, tracer] < 0.0:
                    qup = dq1[nlev - 2, j, i, tracer]
                    qly = -dq1[nlev - 1, j, i, tracer]
                    dup = min(qly, qup)
                    dq1[nlev - 2, j, i, tracer] = qup - dup
                    dq1[nlev - 1, j, i, tracer] = 0.0


    @njit(cache=True, parallel=True, nogil=True, pipeline_class=NoAliasCompiler)
    def _finalize_tpcore_output_numba_kernel(dq1: np.ndarray, delp2: np.ndarray) -> None:
        nlev = dq1.shape[0]
        nlat = dq1.shape[1]
        nlon = dq1.shape[2]
        ntracer = dq1.shape[3]

        for lev in prange(nlev):
            for lat in range(nlat):
                if lat == 1 or lat == nlat - 2:
                    continue
                for lon in range(nlon):
                    inv_delp = 1.0 / delp2[lev, lat, lon]
                    for tracer in range(ntracer):
                        value = dq1[lev, lat, lon, tracer] * inv_delp
                        if value < 0.0:
                            value = 1.0e-26
                        dq1[lev, lat, lon, tracer] = value

            for lon in range(nlon):
                for tracer in range(ntracer):
                    dq1[lev, 1, lon, tracer] = dq1[lev, 0, lon, tracer]
                    dq1[lev, nlat - 2, lon, tracer] = dq1[lev, nlat - 1, lon, tracer]

    @njit(cache=True, nogil=True)
    def _advect_tracers_fused_numba_kernel(
        q: np.ndarray,
        dq1: np.ndarray,
        delp1: np.ndarray,
        delp2: np.ndarray,
        pu: np.ndarray,
        xmass: np.ndarray,
        ymass: np.ndarray,
        wz: np.ndarray,
        normalized_vertical_courant: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        geofac: np.ndarray,
        geofac_pc: float,
        ua: np.ndarray,
        va: np.ndarray,
        jn: np.ndarray,
        js: np.ndarray,
        area_1d: np.ndarray,
        fill: bool,
        qqu: np.ndarray,
        qqv: np.ndarray,
        dcx: np.ndarray,
        fx: np.ndarray,
        al_x: np.ndarray,
        ar_x: np.ndarray,
        a6_x: np.ndarray,
        dc_x: np.ndarray,
        qa_x: np.ndarray,
        dcy: np.ndarray,
        al_y: np.ndarray,
        ar_y: np.ndarray,
        a6_y: np.ndarray,
        south_flux_y: np.ndarray,
        north_flux_y: np.ndarray,
        south_dao2_y: np.ndarray,
        north_dao2_y: np.ndarray,
        dpi_z: np.ndarray,
        dc_z: np.ndarray,
        al_z: np.ndarray,
        ar_z: np.ndarray,
        a6_z: np.ndarray,
        dca_z: np.ndarray,
        prev_flux_z: np.ndarray,
        finalize_output: bool,
    ) -> None:
        nlev = q.shape[0]

        for level in range(nlev):
            _average_const_poles_batch_numba_kernel(q[level], delp1[level], area_1d)
            _init_dq_mass_numba_kernel(q[level], dq1[level], delp1[level])

            _calc_advec_cross_terms_batch_numba_kernel(
                q[level],
                ua[level],
                va[level],
                int(jn[level]),
                int(js[level]),
                qqu,
                qqv,
            )
            _xadv_dao2_apply_batch_numba_kernel(q[level], qqv, ua[level], int(jn[level]), int(js[level]))
            _yadv_dao2_apply_batch_numba_kernel(q[level], qqu, va[level], south_dao2_y, north_dao2_y)

            _xtp_batch_numba_kernel(
                dq1[level],
                qqv,
                pu[level],
                cx[level],
                xmass[level],
                int(jn[level]),
                int(js[level]),
                dcx,
                fx,
                al_x,
                ar_x,
                a6_x,
                dc_x,
                qa_x,
            )
            _ytp_batch_numba_kernel(
                dq1[level],
                qqu,
                qqv,
                cy[level],
                ymass[level],
                geofac,
                geofac_pc,
                dcy,
                al_y,
                ar_y,
                a6_y,
                south_flux_y,
                north_flux_y,
            )

        _fzppm_batch_numba_kernel(
            delp1,
            wz,
            normalized_vertical_courant,
            dq1,
            q,
            dpi_z,
            dc_z,
            al_z,
            ar_z,
            a6_z,
            dca_z,
            prev_flux_z,
        )
        if fill:
            _qckxyz_columns_numba_kernel(dq1)
        if finalize_output:
            _finalize_tpcore_output_numba_kernel(dq1, delp2)


    @njit(
        cache=True,
        parallel=True,
        nogil=True,
        fastmath={"contract"},
        pipeline_class=NoAliasCompiler,
    )
    def _calc_advec_cross_terms_batch_numba_kernel(
        q: np.ndarray,
        ua: np.ndarray,
        va: np.ndarray,
        jn: int,
        js: int,
        qqu: np.ndarray,
        qqv: np.ndarray,
    ) -> None:
        nlat = q.shape[0]
        nlon = q.shape[1]
        ntracer = q.shape[2]
        j1p = 2
        j2p = nlat - 3

        for j in prange(j1p):
            for i in range(nlon):
                for tracer in range(ntracer):
                    qqu[j, i, tracer] = q[j, i, tracer]
                    qqv[j, i, tracer] = q[j, i, tracer]
        for j in prange(j2p + 1, nlat):
            for i in range(nlon):
                for tracer in range(ntracer):
                    qqu[j, i, tracer] = q[j, i, tracer]
                    qqv[j, i, tracer] = q[j, i, tracer]

        for j in prange(j1p, j2p + 1):
            if j <= js or j >= jn:
                for i in range(nlon):
                    ua_value = ua[j, i]
                    va_value = va[j, i]
                    iu0 = int(ua_value)
                    ru = ua_value - float(iu0)
                    iu = i - iu0
                    iu_mod = iu % nlon
                    im1 = (iu - 1) % nlon
                    ip1 = (iu + 1) % nlon
                    jv = int((j + 1.0) - va_value) - 1
                    jvp1 = jv + 1
                    coeff_v = va_value
                    left_valid = jv >= 0 and jv < nlat
                    right_valid = jvp1 >= 0 and jvp1 < nlat
                    if ua_value >= 0.0:
                        if left_valid and right_valid:
                            for tracer in range(ntracer):
                                q_center = q[j, i, tracer]
                                q_i = q[j, iu_mod, tracer]
                                delta = q_i + ru * (q[j, im1, tracer] - q_i) - q_center
                                qqu[j, i, tracer] = q_center + 0.5 * delta
                                qqv[j, i, tracer] = q_center + 0.5 * (coeff_v * (q[jv, i, tracer] - q[jvp1, i, tracer]))
                        elif left_valid:
                            for tracer in range(ntracer):
                                q_center = q[j, i, tracer]
                                q_i = q[j, iu_mod, tracer]
                                delta = q_i + ru * (q[j, im1, tracer] - q_i) - q_center
                                qqu[j, i, tracer] = q_center + 0.5 * delta
                                qqv[j, i, tracer] = q_center + 0.5 * (coeff_v * q[jv, i, tracer])
                        elif right_valid:
                            for tracer in range(ntracer):
                                q_center = q[j, i, tracer]
                                q_i = q[j, iu_mod, tracer]
                                delta = q_i + ru * (q[j, im1, tracer] - q_i) - q_center
                                qqu[j, i, tracer] = q_center + 0.5 * delta
                                qqv[j, i, tracer] = q_center + 0.5 * (coeff_v * (0.0 - q[jvp1, i, tracer]))
                        else:
                            for tracer in range(ntracer):
                                q_center = q[j, i, tracer]
                                q_i = q[j, iu_mod, tracer]
                                delta = q_i + ru * (q[j, im1, tracer] - q_i) - q_center
                                qqu[j, i, tracer] = q_center + 0.5 * delta
                                qqv[j, i, tracer] = q_center
                    else:
                        if left_valid and right_valid:
                            for tracer in range(ntracer):
                                q_center = q[j, i, tracer]
                                q_i = q[j, iu_mod, tracer]
                                delta = q_i + ru * (q_i - q[j, ip1, tracer]) - q_center
                                qqu[j, i, tracer] = q_center + 0.5 * delta
                                qqv[j, i, tracer] = q_center + 0.5 * (coeff_v * (q[jv, i, tracer] - q[jvp1, i, tracer]))
                        elif left_valid:
                            for tracer in range(ntracer):
                                q_center = q[j, i, tracer]
                                q_i = q[j, iu_mod, tracer]
                                delta = q_i + ru * (q_i - q[j, ip1, tracer]) - q_center
                                qqu[j, i, tracer] = q_center + 0.5 * delta
                                qqv[j, i, tracer] = q_center + 0.5 * (coeff_v * q[jv, i, tracer])
                        elif right_valid:
                            for tracer in range(ntracer):
                                q_center = q[j, i, tracer]
                                q_i = q[j, iu_mod, tracer]
                                delta = q_i + ru * (q_i - q[j, ip1, tracer]) - q_center
                                qqu[j, i, tracer] = q_center + 0.5 * delta
                                qqv[j, i, tracer] = q_center + 0.5 * (coeff_v * (0.0 - q[jvp1, i, tracer]))
                        else:
                            for tracer in range(ntracer):
                                q_center = q[j, i, tracer]
                                q_i = q[j, iu_mod, tracer]
                                delta = q_i + ru * (q_i - q[j, ip1, tracer]) - q_center
                                qqu[j, i, tracer] = q_center + 0.5 * delta
                                qqv[j, i, tracer] = q_center
            else:
                for i in range(nlon):
                    ua_value = ua[j, i]
                    va_value = va[j, i]
                    iu = int((i + 1.0) - ua_value) - 1
                    iu_mod = iu % nlon
                    ip1 = (iu + 1) % nlon
                    coeff = ua_value
                    jv = int((j + 1.0) - va_value) - 1
                    jvp1 = jv + 1
                    coeff_v = va_value
                    left_valid = jv >= 0 and jv < nlat
                    right_valid = jvp1 >= 0 and jvp1 < nlat
                    if left_valid and right_valid:
                        for tracer in range(ntracer):
                            q_center = q[j, i, tracer]
                            delta = coeff * (q[j, iu_mod, tracer] - q[j, ip1, tracer])
                            qqu[j, i, tracer] = q_center + 0.5 * delta
                            qqv[j, i, tracer] = q_center + 0.5 * (coeff_v * (q[jv, i, tracer] - q[jvp1, i, tracer]))
                    elif left_valid:
                        for tracer in range(ntracer):
                            q_center = q[j, i, tracer]
                            delta = coeff * (q[j, iu_mod, tracer] - q[j, ip1, tracer])
                            qqu[j, i, tracer] = q_center + 0.5 * delta
                            qqv[j, i, tracer] = q_center + 0.5 * (coeff_v * q[jv, i, tracer])
                    elif right_valid:
                        for tracer in range(ntracer):
                            q_center = q[j, i, tracer]
                            delta = coeff * (q[j, iu_mod, tracer] - q[j, ip1, tracer])
                            qqu[j, i, tracer] = q_center + 0.5 * delta
                            qqv[j, i, tracer] = q_center + 0.5 * (coeff_v * (0.0 - q[jvp1, i, tracer]))
                    else:
                        for tracer in range(ntracer):
                            q_center = q[j, i, tracer]
                            delta = coeff * (q[j, iu_mod, tracer] - q[j, ip1, tracer])
                            qqu[j, i, tracer] = q_center + 0.5 * delta
                            qqv[j, i, tracer] = q_center


    @njit(cache=True, nogil=True)
    def _xadv_dao2_batch_numba_kernel(
        qqv: np.ndarray,
        ua: np.ndarray,
        jn: int,
        js: int,
        adx: np.ndarray,
    ) -> None:
        nlat = qqv.shape[0]
        nlon = qqv.shape[1]
        ntracer = qqv.shape[2]
        j1p = 2
        j2p = nlat - 3

        for j in range(nlat):
            for i in range(nlon):
                for tracer in range(ntracer):
                    adx[j, i, tracer] = 0.0

        for j in range(j1p, j2p + 1):
            for i in range(nlon):
                iu0 = int(np.rint(ua[j, i]))
                ru = float(iu0) - ua[j, i]
                iu = i - iu0
                im1 = (iu - 1) % nlon
                iu_mod = iu % nlon
                ip1 = (iu + 1) % nlon
                for tracer in range(ntracer):
                    q_i = qqv[j, iu_mod, tracer]
                    q_ip1 = qqv[j, ip1, tracer]
                    q_im1 = qqv[j, im1, tracer]
                    a1 = 0.5 * (q_ip1 + q_im1) - q_i
                    b1 = 0.5 * (q_ip1 - q_im1)
                    c1 = q_i - qqv[j, i, tracer]
                    adx[j, i, tracer] = ru * (a1 * ru + b1) + c1


    @njit(cache=True, nogil=True)
    def _yadv_dao2_batch_numba_kernel(qqu: np.ndarray, va: np.ndarray, ady: np.ndarray) -> None:
        nlat = qqu.shape[0]
        nlon = qqu.shape[1]
        ntracer = qqu.shape[2]
        j1p = 2
        j2p = nlat - 3

        for j in range(nlat):
            for i in range(nlon):
                for tracer in range(ntracer):
                    ady[j, i, tracer] = 0.0

        for j in range(j1p - 1, j2p + 2):
            for i in range(nlon):
                jv0 = int(np.rint(va[j, i]))
                rv = float(jv0) - va[j, i]
                jv = j - jv0
                jm1 = jv - 1
                jp1 = jv + 1
                q_j_valid = jv >= 0 and jv < nlat
                q_jm1_valid = jm1 >= 0 and jm1 < nlat
                q_jp1_valid = jp1 >= 0 and jp1 < nlat
                for tracer in range(ntracer):
                    q_j = qqu[jv, i, tracer] if q_j_valid else 0.0
                    q_jp1 = qqu[jp1, i, tracer] if q_jp1_valid else 0.0
                    q_jm1 = qqu[jm1, i, tracer] if q_jm1_valid else 0.0
                    a1 = 0.5 * (q_jp1 + q_jm1) - q_j
                    b1 = 0.5 * (q_jp1 - q_jm1)
                    c1 = q_j - qqu[j, i, tracer]
                    ady[j, i, tracer] = rv * (a1 * rv + b1) + c1

        for tracer in range(ntracer):
            south = 0.0
            north = 0.0
            for i in range(nlon):
                south += ady[1, i, tracer]
                north += ady[nlat - 2, i, tracer]
            south /= float(nlon)
            north /= float(nlon)
            for i in range(nlon):
                ady[0, i, tracer] = south
                ady[1, i, tracer] = south
                ady[nlat - 2, i, tracer] = north
                ady[nlat - 1, i, tracer] = north


    @njit(
        cache=True,
        parallel=True,
        nogil=True,
        fastmath={"contract"},
        pipeline_class=NoAliasCompiler,
    )
    def _xadv_dao2_apply_batch_numba_kernel(
        q: np.ndarray,
        qqv: np.ndarray,
        ua: np.ndarray,
        jn: int,
        js: int,
    ) -> None:
        nlat = qqv.shape[0]
        nlon = qqv.shape[1]
        ntracer = qqv.shape[2]
        j1p = 2
        j2p = nlat - 3

        for j in prange(j1p, j2p + 1):
            for i in range(nlon):
                iu0 = int(np.rint(ua[j, i]))
                ru = float(iu0) - ua[j, i]
                iu = i - iu0
                im1 = (iu - 1) % nlon
                iu_mod = iu % nlon
                ip1 = (iu + 1) % nlon
                for tracer in range(ntracer):
                    q_i = qqv[j, iu_mod, tracer]
                    q_ip1 = qqv[j, ip1, tracer]
                    q_im1 = qqv[j, im1, tracer]
                    a1 = 0.5 * (q_ip1 + q_im1) - q_i
                    b1 = 0.5 * (q_ip1 - q_im1)
                    c1 = q_i - qqv[j, i, tracer]
                    q[j, i, tracer] += ru * (a1 * ru + b1) + c1


    @njit(
        cache=True,
        parallel=True,
        nogil=True,
        fastmath={"contract"},
        pipeline_class=NoAliasCompiler,
    )
    def _yadv_dao2_apply_batch_numba_kernel(
        q: np.ndarray,
        qqu: np.ndarray,
        va: np.ndarray,
        south_flux: np.ndarray,
        north_flux: np.ndarray,
    ) -> None:
        nlat = qqu.shape[0]
        nlon = qqu.shape[1]
        ntracer = qqu.shape[2]
        j1p = 2
        j2p = nlat - 3

        for j in prange(j1p, j2p + 1):
            for i in range(nlon):
                jv0 = int(np.rint(va[j, i]))
                rv = float(jv0) - va[j, i]
                jv = j - jv0
                jm1 = jv - 1
                jp1 = jv + 1
                q_j_valid = jv >= 0 and jv < nlat
                q_jm1_valid = jm1 >= 0 and jm1 < nlat
                q_jp1_valid = jp1 >= 0 and jp1 < nlat
                for tracer in range(ntracer):
                    q_j = qqu[jv, i, tracer] if q_j_valid else 0.0
                    q_jp1 = qqu[jp1, i, tracer] if q_jp1_valid else 0.0
                    q_jm1 = qqu[jm1, i, tracer] if q_jm1_valid else 0.0
                    a1 = 0.5 * (q_jp1 + q_jm1) - q_j
                    b1 = 0.5 * (q_jp1 - q_jm1)
                    c1 = q_j - qqu[j, i, tracer]
                    q[j, i, tracer] += rv * (a1 * rv + b1) + c1

        for i in prange(nlon):
            j = 1
            jv0 = int(np.rint(va[j, i]))
            rv = float(jv0) - va[j, i]
            jv = j - jv0
            jm1 = jv - 1
            jp1 = jv + 1
            for tracer in range(ntracer):
                q_j = qqu[jv, i, tracer] if jv >= 0 and jv < nlat else 0.0
                q_jp1 = qqu[jp1, i, tracer] if jp1 >= 0 and jp1 < nlat else 0.0
                q_jm1 = qqu[jm1, i, tracer] if jm1 >= 0 and jm1 < nlat else 0.0
                a1 = 0.5 * (q_jp1 + q_jm1) - q_j
                b1 = 0.5 * (q_jp1 - q_jm1)
                c1 = q_j - qqu[j, i, tracer]
                south_flux[i, tracer] = rv * (a1 * rv + b1) + c1

            j = nlat - 2
            jv0 = int(np.rint(va[j, i]))
            rv = float(jv0) - va[j, i]
            jv = j - jv0
            jm1 = jv - 1
            jp1 = jv + 1
            for tracer in range(ntracer):
                q_j = qqu[jv, i, tracer] if jv >= 0 and jv < nlat else 0.0
                q_jp1 = qqu[jp1, i, tracer] if jp1 >= 0 and jp1 < nlat else 0.0
                q_jm1 = qqu[jm1, i, tracer] if jm1 >= 0 and jm1 < nlat else 0.0
                a1 = 0.5 * (q_jp1 + q_jm1) - q_j
                b1 = 0.5 * (q_jp1 - q_jm1)
                c1 = q_j - qqu[j, i, tracer]
                north_flux[i, tracer] = rv * (a1 * rv + b1) + c1

        for tracer in range(ntracer):
            south = 0.0
            north = 0.0
            for i in range(nlon):
                south += south_flux[i, tracer]
                north += north_flux[i, tracer]
            south /= float(nlon)
            north /= float(nlon)
            for i in range(nlon):
                q[0, i, tracer] += south
                q[1, i, tracer] += south
                q[nlat - 2, i, tracer] += north
                q[nlat - 1, i, tracer] += north


    @njit(
        cache=True,
        parallel=True,
        nogil=True,
        fastmath={"contract"},
        pipeline_class=NoAliasCompiler,
    )
    def _xtp_batch_numba_kernel(
        dq1: np.ndarray,
        qqv: np.ndarray,
        pu: np.ndarray,
        cx: np.ndarray,
        xmass: np.ndarray,
        jn: int,
        js: int,
        dcx: np.ndarray,
        fx: np.ndarray,
        al: np.ndarray,
        ar: np.ndarray,
        a6: np.ndarray,
        dc: np.ndarray,
        qa: np.ndarray,
    ) -> None:
        nlat = dq1.shape[0]
        nlon = dq1.shape[1]
        ntracer = dq1.shape[2]
        j1p = 2
        j2p = nlat - 3
        jvan = max(1, nlat // 18)
        r13 = 1.0 / 3.0
        r23 = 2.0 / 3.0
        r24 = 1.0 / 24.0

        for j in prange(j1p, j2p + 1):
            thread_id = get_thread_id()
            dcx_row = dcx[thread_id]
            fx_row = fx[thread_id]
            al_row = al[thread_id]
            ar_row = ar[thread_id]
            a6_row = a6[thread_id]
            _ = dc
            _ = qa
            if j > j1p and j < j2p:
                for i in range(nlon):
                    im1 = (i - 1) % nlon
                    ip1 = (i + 1) % nlon
                    im2 = (i - 2) % nlon
                    ip2 = (i + 2) % nlon
                    for tracer in range(ntracer):
                        q_im1 = qqv[j, im1, tracer]
                        q_i = qqv[j, i, tracer]
                        q_ip1 = qqv[j, ip1, tracer]
                        tmp = (8.0 * (q_ip1 - q_im1) + qqv[j, im2, tracer] - qqv[j, ip2, tracer]) * r24
                        pmax = max(q_im1, q_i, q_ip1) - q_i
                        pmin = q_i - min(q_im1, q_i, q_ip1)
                        bounded = min(abs(tmp), pmin, pmax)
                        dcx_row[i, tracer] = bounded if tmp >= 0.0 else -bounded

            if j > js and j < jn:
                if j == j1p or j == j2p:
                    for i in range(nlon):
                        iu = (int((i + 1.0) - cx[j, i]) - 1) % nlon
                        xm = xmass[j, i]
                        for tracer in range(ntracer):
                            fx_row[i, tracer] = qqv[j, iu, tracer] * xm
                elif j <= j1p + jvan or j >= j2p - jvan:
                    for i in range(nlon):
                        c = cx[j, i]
                        iu = (int((i + 1.0) - c) - 1) % nlon
                        sign_value = 1.0 if c >= 0.0 else -1.0
                        xm = xmass[j, i]
                        for tracer in range(ntracer):
                            fx_row[i, tracer] = (
                                qqv[j, iu, tracer] + dcx_row[iu, tracer] * (sign_value - c)
                            ) * xm
                else:
                    for i in range(nlon):
                        im1 = (i - 1) % nlon
                        for tracer in range(ntracer):
                            rval = 0.5 * (qqv[j, im1, tracer] + qqv[j, i, tracer])
                            rval += (dcx_row[im1, tracer] - dcx_row[i, tracer]) * r13
                            al_row[i, tracer] = rval
                            ar_row[im1, tracer] = rval
                    for i in range(nlon):
                        for tracer in range(ntracer):
                            qa_val = qqv[j, i, tracer]
                            al_val = al_row[i, tracer]
                            ar_val = ar_row[i, tracer]
                            a6_val = 3.0 * (qa_val + qa_val - (al_val + ar_val))
                            if dcx_row[i, tracer] == 0.0:
                                a6_row[i, tracer] = 0.0
                                al_row[i, tracer] = qa_val
                                ar_row[i, tracer] = qa_val
                            else:
                                da1 = ar_val - al_val
                                da2 = da1 * da1
                                a6da = a6_val * da1
                                if a6da < -da2:
                                    a6_val = 3.0 * (al_val - qa_val)
                                    ar_row[i, tracer] = al_val - a6_val
                                elif a6da > da2:
                                    a6_val = 3.0 * (ar_val - qa_val)
                                    al_row[i, tracer] = ar_val - a6_val
                                a6_row[i, tracer] = a6_val
                    for i in range(nlon):
                        c = cx[j, i]
                        xm = xmass[j, i]
                        if c > 0.0:
                            im1 = (i - 1) % nlon
                            for tracer in range(ntracer):
                                fx_row[i, tracer] = (
                                    ar_row[im1, tracer]
                                    + 0.5
                                    * c
                                    * (
                                        al_row[im1, tracer]
                                        - ar_row[im1, tracer]
                                        + a6_row[im1, tracer] * (1.0 - r23 * c)
                                    )
                                ) * xm
                        else:
                            for tracer in range(ntracer):
                                fx_row[i, tracer] = (
                                    al_row[i, tracer]
                                    - 0.5
                                    * c
                                    * (
                                        ar_row[i, tracer]
                                        - al_row[i, tracer]
                                        + a6_row[i, tracer] * (1.0 + r23 * c)
                                    )
                                ) * xm
            else:
                for i in range(nlon):
                    ic = int(cx[j, i])
                    isav = i - ic
                    iu_mod = (int((i + 1.0) - cx[j, i]) - 1) % nlon
                    rc = cx[j, i] - float(ic)
                    sign_value = 1.0 if rc >= 0.0 else -1.0
                    if j == j1p or j == j2p:
                        if cx[j, i] > 1.0:
                            for tracer in range(ntracer):
                                val = rc * qqv[j, iu_mod, tracer]
                                for ix in range(isav, i):
                                    val += qqv[j, ix % nlon, tracer]
                                fx_row[i, tracer] = pu[j, i] * val
                        elif cx[j, i] < -1.0:
                            for tracer in range(ntracer):
                                val = rc * qqv[j, iu_mod, tracer]
                                for ix in range(i, isav):
                                    val -= qqv[j, ix % nlon, tracer]
                                fx_row[i, tracer] = pu[j, i] * val
                        else:
                            for tracer in range(ntracer):
                                fx_row[i, tracer] = pu[j, i] * (rc * qqv[j, iu_mod, tracer])
                    else:
                        if cx[j, i] > 1.0:
                            for tracer in range(ntracer):
                                val = rc * (qqv[j, iu_mod, tracer] + dcx_row[iu_mod, tracer] * (sign_value - rc))
                                for ix in range(isav, i):
                                    val += qqv[j, ix % nlon, tracer]
                                fx_row[i, tracer] = pu[j, i] * val
                        elif cx[j, i] < -1.0:
                            for tracer in range(ntracer):
                                val = rc * (qqv[j, iu_mod, tracer] + dcx_row[iu_mod, tracer] * (sign_value - rc))
                                for ix in range(i, isav):
                                    val -= qqv[j, ix % nlon, tracer]
                                fx_row[i, tracer] = pu[j, i] * val
                        else:
                            for tracer in range(ntracer):
                                fx_row[i, tracer] = pu[j, i] * (
                                    rc * (qqv[j, iu_mod, tracer] + dcx_row[iu_mod, tracer] * (sign_value - rc))
                                )

            for i in range(nlon - 1):
                for tracer in range(ntracer):
                    dq1[j, i, tracer] += fx_row[i, tracer] - fx_row[i + 1, tracer]
            for tracer in range(ntracer):
                dq1[j, nlon - 1, tracer] += fx_row[nlon - 1, tracer] - fx_row[0, tracer]


    @njit(
        cache=True,
        parallel=True,
        nogil=True,
        fastmath={"contract"},
        pipeline_class=NoAliasCompiler,
    )
    def _ytp_batch_numba_kernel(
        dq1: np.ndarray,
        qqu: np.ndarray,
        qqv: np.ndarray,
        cy: np.ndarray,
        ymass: np.ndarray,
        geofac: np.ndarray,
        geofac_pc: float,
        dcy: np.ndarray,
        al: np.ndarray,
        ar: np.ndarray,
        a6: np.ndarray,
        south_flux: np.ndarray,
        north_flux: np.ndarray,
    ) -> None:
        nlat = dq1.shape[0]
        nlon = dq1.shape[1]
        ntracer = dq1.shape[2]
        j1p = 2
        j2p = nlat - 3
        r13 = 1.0 / 3.0
        r23 = 2.0 / 3.0
        r24 = 1.0 / 24.0

        for i in prange(nlon):
            thread_id = get_thread_id()
            dcy_col = dcy[thread_id]
            al_col = al[thread_id]
            ar_col = ar[thread_id]
            a6_col = a6[thread_id]
            for tracer in range(ntracer):
                dcy_col[0, tracer] = 0.0
                dcy_col[nlat - 1, tracer] = 0.0

            for j in range(1, nlat - 1):
                for tracer in range(ntracer):
                    qjm2 = 0.0 if j < 2 else qqu[j - 2, i, tracer]
                    qjm1 = qqu[j - 1, i, tracer]
                    qj = qqu[j, i, tracer]
                    qjp1 = qqu[j + 1, i, tracer]
                    qjp2 = 0.0 if j + 2 >= nlat else qqu[j + 2, i, tracer]
                    tmp = (8.0 * (qjp1 - qjm1) + qjm2 - qjp2) * r24
                    pmax = max(qjm1, qj, qjp1) - qj
                    pmin = qj - min(qjm1, qj, qjp1)
                    bounded = min(abs(tmp), pmin, pmax)
                    dcy_col[j, tracer] = bounded if tmp >= 0.0 else -bounded

            for j in range(1, nlat):
                for tracer in range(ntracer):
                    al_col[j, tracer] = 0.5 * (qqu[j - 1, i, tracer] + qqu[j, i, tracer])
                    al_col[j, tracer] += (dcy_col[j - 1, tracer] - dcy_col[j, tracer]) * r13
                    ar_col[j - 1, tracer] = al_col[j, tracer]

            for j in range(1, nlat - 1):
                for tracer in range(ntracer):
                    a6_col[j, tracer] = 3.0 * (
                        qqu[j, i, tracer] + qqu[j, i, tracer] - (al_col[j, tracer] + ar_col[j, tracer])
                    )
                    if dcy_col[j, tracer] == 0.0:
                        a6_col[j, tracer] = 0.0
                        al_col[j, tracer] = qqu[j, i, tracer]
                        ar_col[j, tracer] = qqu[j, i, tracer]
                    else:
                        da1 = ar_col[j, tracer] - al_col[j, tracer]
                        da2 = da1 * da1
                        a6da = a6_col[j, tracer] * da1
                        if a6da < -da2:
                            a6_col[j, tracer] = 3.0 * (al_col[j, tracer] - qqu[j, i, tracer])
                            ar_col[j, tracer] = al_col[j, tracer] - a6_col[j, tracer]
                        elif a6da > da2:
                            a6_col[j, tracer] = 3.0 * (ar_col[j, tracer] - qqu[j, i, tracer])
                            al_col[j, tracer] = ar_col[j, tracer] - a6_col[j, tracer]

            for j in range(j1p, j2p + 2):
                jm1 = j - 1
                c = cy[j, i]
                if c > 0.0:
                    for tracer in range(ntracer):
                        qqv[j, i, tracer] = ar_col[jm1, tracer] + 0.5 * c * (
                            al_col[jm1, tracer]
                            - ar_col[jm1, tracer]
                            + a6_col[jm1, tracer] * (1.0 - r23 * c)
                        )
                else:
                    for tracer in range(ntracer):
                        qqv[j, i, tracer] = al_col[j, tracer] - 0.5 * c * (
                            ar_col[j, tracer] - al_col[j, tracer] + a6_col[j, tracer] * (1.0 + r23 * c)
                        )

            for tracer in range(ntracer):
                qqv[j1p, i, tracer] *= ymass[j1p, i]
            for j in range(j1p, j2p + 1):
                for tracer in range(ntracer):
                    qqv[j + 1, i, tracer] *= ymass[j + 1, i]
                    dq1[j, i, tracer] += (qqv[j, i, tracer] - qqv[j + 1, i, tracer]) * geofac[j]
            for tracer in range(ntracer):
                south_flux[i, tracer] = qqv[j1p, i, tracer]
                north_flux[i, tracer] = qqv[j2p + 1, i, tracer]

        for tracer in range(ntracer):
            sumsp = 0.0
            sumnp = 0.0
            for i in range(nlon):
                sumsp += south_flux[i, tracer]
                sumnp += north_flux[i, tracer]
            dq_sp = dq1[0, 0, tracer] - sumsp / float(nlon) * geofac_pc
            dq_np = dq1[nlat - 1, 0, tracer] + sumnp / float(nlon) * geofac_pc
            for i in range(nlon):
                dq1[0, i, tracer] = dq_sp
                dq1[nlat - 1, i, tracer] = dq_np
                dq1[1, i, tracer] = dq_sp
                dq1[nlat - 2, i, tracer] = dq_np


    @njit(cache=True, parallel=True, nogil=True, pipeline_class=NoAliasCompiler)
    def _fzppm_batch_numba_kernel(
        delp1: np.ndarray,
        wz: np.ndarray,
        normalized_vertical_courant: np.ndarray,
        dq1: np.ndarray,
        q: np.ndarray,
        dpi_workspace: np.ndarray,
        dc_workspace: np.ndarray,
        al_workspace: np.ndarray,
        ar_workspace: np.ndarray,
        a6_workspace: np.ndarray,
        dca_workspace: np.ndarray,
        prev_flux_workspace: np.ndarray,
    ) -> None:
        nlev = q.shape[0]
        nlat = q.shape[1]
        nlon = q.shape[2]
        ntracer = q.shape[3]
        has_precomputed_courant = normalized_vertical_courant.size != 0
        r13 = 1.0 / 3.0
        r23 = 2.0 / 3.0

        for j in prange(nlat):
            if j == 1 or j == nlat - 2:
                continue
            thread_id = get_thread_id()
            dpi = dpi_workspace[thread_id]
            dc = dc_workspace[thread_id]
            al = al_workspace[thread_id]
            ar = ar_workspace[thread_id]
            a6 = a6_workspace[thread_id]
            dca = dca_workspace[thread_id]
            prev_flux = prev_flux_workspace[thread_id]

            for i in range(nlon):
                for k in range(nlev - 1):
                    for tracer in range(ntracer):
                        dpi[k, tracer] = q[k + 1, j, i, tracer] - q[k, j, i, tracer]

                for k in range(1, nlev - 1):
                    dlp_km1 = delp1[k - 1, j, i]
                    dlp_k = delp1[k, j, i]
                    dlp_kp1 = delp1[k + 1, j, i]
                    c0 = dlp_k / (dlp_km1 + dlp_k + dlp_kp1)
                    c1 = (dlp_km1 + 0.5 * dlp_k) / (dlp_kp1 + dlp_k)
                    c2 = (dlp_kp1 + 0.5 * dlp_k) / (dlp_km1 + dlp_k)
                    for tracer in range(ntracer):
                        tmp = c0 * (c1 * dpi[k, tracer] + c2 * dpi[k - 1, tracer])
                        q_center = q[k, j, i, tracer]
                        q_prev = q[k - 1, j, i, tracer]
                        q_next = q[k + 1, j, i, tracer]
                        qmax = max(q_prev, q_center, q_next) - q_center
                        qmin = q_center - min(q_prev, q_center, q_next)
                        bounded = min(abs(tmp), qmax, qmin)
                        dc[k, tracer] = np.copysign(bounded, tmp)

                dlp0 = delp1[0, j, i]
                dlp1_i = delp1[1, j, i]
                dlp2_i = delp1[2, j, i]
                fac2 = (dlp1_i + dlp2_i) * (dlp0 + dlp1_i + dlp2_i)
                top_ratio = (dlp1_i + dlp2_i) / (dlp0 + dlp1_i)
                for tracer in range(ntracer):
                    fac1 = dpi[1, tracer] - dpi[0, tracer] * top_ratio
                    aa = 3.0 * fac1 / fac2
                    bb = 2.0 * dpi[0, tracer] / (dlp0 + dlp1_i)
                    bb -= r23 * aa * (2.0 * dlp0 + dlp1_i)
                    al[0, tracer] = q[0, j, i, tracer] - dlp0 * (r13 * aa * dlp0 + 0.5 * bb)
                    al[1, tracer] = dlp0 * (aa * dlp0 + bb) + al[0, tracer]
                    if q[0, j, i, tracer] * al[0, tracer] <= 0.0:
                        al[0, tracer] = 0.0
                        dca[0, tracer] = 0.0
                    else:
                        dca[0, tracer] = q[0, j, i, tracer] - al[0, tracer]

                dlp_last = delp1[nlev - 1, j, i]
                dlp_prev = delp1[nlev - 2, j, i]
                bottom_ratio = (dlp_last * dlp_last) / ((dlp_last + dlp_prev) * (2.0 * dlp_last + dlp_prev))
                for tracer in range(ntracer):
                    fac1b = dpi[nlev - 2, tracer] * bottom_ratio
                    ar[nlev - 1, tracer] = q[nlev - 1, j, i, tracer] + fac1b
                    al[nlev - 1, tracer] = q[nlev - 1, j, i, tracer] - (fac1b + fac1b)
                    if q[nlev - 1, j, i, tracer] * ar[nlev - 1, tracer] <= 0.0:
                        ar[nlev - 1, tracer] = 0.0
                    dca[nlev - 1, tracer] = ar[nlev - 1, tracer] - q[nlev - 1, j, i, tracer]

                for k in range(2, nlev - 1):
                    dlp_km2 = delp1[k - 2, j, i]
                    dlp_km1 = delp1[k - 1, j, i]
                    dlp_k = delp1[k, j, i]
                    dlp_kp1 = delp1[k + 1, j, i]
                    c2 = 2.0 / (dlp_km2 + dlp_km1 + dlp_k + dlp_kp1)
                    a1 = (dlp_km2 + dlp_km1) / (2.0 * dlp_km1 + dlp_k)
                    a2 = (dlp_k + dlp_kp1) / (2.0 * dlp_k + dlp_km1)
                    c1_scale = dlp_km1 / (dlp_km1 + dlp_k)
                    for tracer in range(ntracer):
                        c1 = dpi[k - 1, tracer] * c1_scale
                        al[k, tracer] = q[k - 1, j, i, tracer] + c1 + c2 * (
                            dlp_k * (c1 * (a1 - a2) + a2 * dc[k - 1, tracer])
                            - dlp_km1 * a1 * dc[k, tracer]
                        )

                for k in range(nlev - 1):
                    for tracer in range(ntracer):
                        ar[k, tracer] = al[k + 1, tracer]

                for kk in range(2):
                    if kk == 0:
                        k = 0
                    else:
                        k = nlev - 1
                    for tracer in range(ntracer):
                        qa = q[k, j, i, tracer]
                        a6[k, tracer] = 3.0 * (qa + qa - (al[k, tracer] + ar[k, tracer]))
                        if dca[k, tracer] == 0.0:
                            a6[k, tracer] = 0.0
                            al[k, tracer] = qa
                            ar[k, tracer] = qa
                        else:
                            da1 = ar[k, tracer] - al[k, tracer]
                            da2 = da1 * da1
                            a6da = a6[k, tracer] * da1
                            if a6da < -da2:
                                a6[k, tracer] = 3.0 * (al[k, tracer] - qa)
                                ar[k, tracer] = al[k, tracer] - a6[k, tracer]
                            elif a6da > da2:
                                a6[k, tracer] = 3.0 * (ar[k, tracer] - qa)
                                al[k, tracer] = ar[k, tracer] - a6[k, tracer]

                for kk in range(2):
                    if kk == 0:
                        k = 1
                    else:
                        k = nlev - 2
                    for tracer in range(ntracer):
                        qa = q[k, j, i, tracer]
                        a6[k, tracer] = 3.0 * (qa + qa - (al[k, tracer] + ar[k, tracer]))
                        if dc[k, tracer] == 0.0:
                            a6[k, tracer] = 0.0
                            al[k, tracer] = qa
                            ar[k, tracer] = qa
                        else:
                            da1 = ar[k, tracer] - al[k, tracer]
                            da2 = da1 * da1
                            a6da = a6[k, tracer] * da1
                            if a6da < -da2:
                                a6[k, tracer] = 3.0 * (al[k, tracer] - qa)
                                ar[k, tracer] = al[k, tracer] - a6[k, tracer]
                            elif a6da > da2:
                                a6[k, tracer] = 3.0 * (ar[k, tracer] - qa)
                                al[k, tracer] = ar[k, tracer] - a6[k, tracer]

                for k in range(1, nlev - 1):
                    for tracer in range(ntracer):
                        dca[k, tracer] = dpi[k, tracer] - dpi[k - 1, tracer]

                for k in range(2, nlev - 2):
                    for tracer in range(ntracer):
                        qq = q[k, j, i, tracer]
                        qmp = qq + 2.0 * dpi[k - 1, tracer]
                        lac = qq + 1.5 * dca[k - 1, tracer] + 0.5 * dpi[k - 1, tracer]
                        qmin = min(qq, qmp, lac)
                        qmax = max(qq, qmp, lac)
                        if ar[k, tracer] < qmin:
                            ar[k, tracer] = qmin
                        elif ar[k, tracer] > qmax:
                            ar[k, tracer] = qmax

                        qmp = qq - 2.0 * dpi[k, tracer]
                        lac = qq + 1.5 * dca[k + 1, tracer] - 0.5 * dpi[k, tracer]
                        qmin = min(qq, qmp, lac)
                        qmax = max(qq, qmp, lac)
                        if al[k, tracer] < qmin:
                            al[k, tracer] = qmin
                        elif al[k, tracer] > qmax:
                            al[k, tracer] = qmax
                        a6[k, tracer] = 3.0 * (qq + qq - (ar[k, tracer] + al[k, tracer]))

                if has_precomputed_courant:
                    vertical_courant = normalized_vertical_courant[0, j, i]
                elif wz[0, j, i] > 0.0:
                    vertical_courant = wz[0, j, i] / delp1[0, j, i]
                else:
                    vertical_courant = wz[0, j, i] / delp1[1, j, i]
                if vertical_courant > 0.0:
                    cm = vertical_courant
                    for tracer in range(ntracer):
                        val = ar[0, tracer] + 0.5 * cm * (
                            al[0, tracer] - ar[0, tracer] + a6[0, tracer] * (1.0 - r23 * cm)
                        )
                        flux = wz[0, j, i] * val
                        dq1[0, j, i, tracer] -= flux
                        prev_flux[tracer] = flux
                else:
                    cp = vertical_courant
                    for tracer in range(ntracer):
                        val = al[1, tracer] + 0.5 * cp * (
                            al[1, tracer] - ar[1, tracer] - a6[1, tracer] * (1.0 + r23 * cp)
                        )
                        flux = wz[0, j, i] * val
                        dq1[0, j, i, tracer] -= flux
                        prev_flux[tracer] = flux
                for k in range(1, nlev - 1):
                    if has_precomputed_courant:
                        vertical_courant = normalized_vertical_courant[k, j, i]
                    elif wz[k, j, i] > 0.0:
                        vertical_courant = wz[k, j, i] / delp1[k, j, i]
                    else:
                        vertical_courant = wz[k, j, i] / delp1[k + 1, j, i]
                    if vertical_courant > 0.0:
                        cm = vertical_courant
                        for tracer in range(ntracer):
                            val = ar[k, tracer] + 0.5 * cm * (
                                al[k, tracer] - ar[k, tracer] + a6[k, tracer] * (1.0 - r23 * cm)
                            )
                            flux = wz[k, j, i] * val
                            dq1[k, j, i, tracer] += prev_flux[tracer] - flux
                            prev_flux[tracer] = flux
                    else:
                        cp = vertical_courant
                        for tracer in range(ntracer):
                            val = al[k + 1, tracer] + 0.5 * cp * (
                                al[k + 1, tracer]
                                - ar[k + 1, tracer]
                                - a6[k + 1, tracer] * (1.0 + r23 * cp)
                            )
                            flux = wz[k, j, i] * val
                            dq1[k, j, i, tracer] += prev_flux[tracer] - flux
                            prev_flux[tracer] = flux
                for tracer in range(ntracer):
                    dq1[nlev - 1, j, i, tracer] += prev_flux[tracer]

    @njit(
        cache=True,
        parallel=True,
        nogil=True,
        fastmath={"contract"},
        pipeline_class=NoAliasCompiler,
    )
    def _xyadv_dao2_apply_batch_numba_kernel(
        q: np.ndarray,
        qqu: np.ndarray,
        qqv: np.ndarray,
        ua: np.ndarray,
        va: np.ndarray,
        south_flux: np.ndarray,
        north_flux: np.ndarray,
    ) -> None:
        nlat, nlon, ntracer = q.shape
        j1p = 2
        j2p = nlat - 3
        for j in prange(j1p, j2p + 1):
            for i in range(nlon):
                iu0 = int(np.rint(ua[j, i]))
                ru = float(iu0) - ua[j, i]
                iu = i - iu0
                im1 = (iu - 1) % nlon
                iu_mod = iu % nlon
                ip1 = (iu + 1) % nlon

                jv0 = int(np.rint(va[j, i]))
                rv = float(jv0) - va[j, i]
                jv = j - jv0
                jm1 = jv - 1
                jp1 = jv + 1
                q_j_valid = jv >= 0 and jv < nlat
                q_jm1_valid = jm1 >= 0 and jm1 < nlat
                q_jp1_valid = jp1 >= 0 and jp1 < nlat

                for tracer in range(ntracer):
                    q_i = qqv[j, iu_mod, tracer]
                    q_ip1 = qqv[j, ip1, tracer]
                    q_im1 = qqv[j, im1, tracer]
                    a1x = 0.5 * (q_ip1 + q_im1) - q_i
                    b1x = 0.5 * (q_ip1 - q_im1)
                    c1x = q_i - qqv[j, i, tracer]
                    val = q[j, i, tracer] + (ru * (a1x * ru + b1x) + c1x)

                    q_j = qqu[jv, i, tracer] if q_j_valid else 0.0
                    q_jp1 = qqu[jp1, i, tracer] if q_jp1_valid else 0.0
                    q_jm1 = qqu[jm1, i, tracer] if q_jm1_valid else 0.0
                    a1y = 0.5 * (q_jp1 + q_jm1) - q_j
                    b1y = 0.5 * (q_jp1 - q_jm1)
                    c1y = q_j - qqu[j, i, tracer]
                    q[j, i, tracer] = val + (rv * (a1y * rv + b1y) + c1y)

        for i in prange(nlon):
            j = 1
            jv0 = int(np.rint(va[j, i]))
            rv = float(jv0) - va[j, i]
            jv = j - jv0
            jm1 = jv - 1
            jp1 = jv + 1
            for tracer in range(ntracer):
                q_j = qqu[jv, i, tracer] if jv >= 0 and jv < nlat else 0.0
                q_jp1 = qqu[jp1, i, tracer] if jp1 >= 0 and jp1 < nlat else 0.0
                q_jm1 = qqu[jm1, i, tracer] if jm1 >= 0 and jm1 < nlat else 0.0
                a1 = 0.5 * (q_jp1 + q_jm1) - q_j
                b1 = 0.5 * (q_jp1 - q_jm1)
                c1 = q_j - qqu[j, i, tracer]
                south_flux[i, tracer] = rv * (a1 * rv + b1) + c1

            j = nlat - 2
            jv0 = int(np.rint(va[j, i]))
            rv = float(jv0) - va[j, i]
            jv = j - jv0
            jm1 = jv - 1
            jp1 = jv + 1
            for tracer in range(ntracer):
                q_j = qqu[jv, i, tracer] if jv >= 0 and jv < nlat else 0.0
                q_jp1 = qqu[jp1, i, tracer] if jp1 >= 0 and jp1 < nlat else 0.0
                q_jm1 = qqu[jm1, i, tracer] if jm1 >= 0 and jm1 < nlat else 0.0
                a1 = 0.5 * (q_jp1 + q_jm1) - q_j
                b1 = 0.5 * (q_jp1 - q_jm1)
                c1 = q_j - qqu[j, i, tracer]
                north_flux[i, tracer] = rv * (a1 * rv + b1) + c1

        for tracer in range(ntracer):
            south = 0.0
            north = 0.0
            for i in range(nlon):
                south += south_flux[i, tracer]
                north += north_flux[i, tracer]
            south /= float(nlon)
            north /= float(nlon)
            for i in range(nlon):
                q[0, i, tracer] += south
                q[1, i, tracer] += south
                q[nlat - 2, i, tracer] += north
                q[nlat - 1, i, tracer] += north

    @njit(
        cache=True,
        parallel=True,
        nogil=True,
        fastmath={"contract"},
        pipeline_class=NoAliasCompiler,
    )
    def _ytp_streaming_batch_numba_kernel(
        dq1: np.ndarray,
        qqu: np.ndarray,
        cy: np.ndarray,
        ymass: np.ndarray,
        geofac: np.ndarray,
        geofac_pc: float,
        work_8x: np.ndarray,
        south_flux: np.ndarray,
        north_flux: np.ndarray,
    ) -> None:
        nlat, nlon, ntracer = dq1.shape
        j1p = 2
        j2p = nlat - 3
        r13 = 1.0 / 3.0
        r23 = 2.0 / 3.0
        r24 = 1.0 / 24.0
        tile_i = work_8x.shape[2]
        ntiles = (nlon + tile_i - 1) // tile_i

        for tile_idx in prange(ntiles):
            i0 = tile_idx * tile_i
            tlen = nlon - i0
            if tlen > tile_i:
                tlen = tile_i
            tid = get_thread_id()
            dcy_0 = work_8x[tid, 1]
            dcy_p1 = work_8x[tid, 2]
            al_prev = work_8x[tid, 3]
            ar_prev = work_8x[tid, 4]
            a6_prev = work_8x[tid, 5]
            al_raw = work_8x[tid, 6]
            prev_flux = work_8x[tid, 7]

            has_3 = 3 < nlat
            for t in range(tlen):
                i = i0 + t
                for tracer in range(ntracer):
                    qjm1 = qqu[0, i, tracer]
                    qj = qqu[1, i, tracer]
                    qjp1 = qqu[2, i, tracer]
                    qjp2 = qqu[3, i, tracer] if has_3 else 0.0
                    tmp = (8.0 * (qjp1 - qjm1) - qjp2) * r24
                    pmax = max(qjm1, qj, qjp1) - qj
                    pmin = qj - min(qjm1, qj, qjp1)
                    bounded = min(abs(tmp), pmin, pmax)
                    dcy1 = bounded if tmp >= 0.0 else -bounded
                    dcy_0[t, tracer] = dcy1
                    al_raw[t, tracer] = 0.5 * (qjm1 + qj) + (0.0 - dcy1) * r13

            for j in range(1, nlat - 1):
                jp1 = j + 1
                if jp1 < nlat - 1:
                    if jp1 >= 2 and jp1 + 2 < nlat:
                        for t in range(tlen):
                            i = i0 + t
                            for tracer in range(ntracer):
                                qjm2 = qqu[jp1 - 2, i, tracer]
                                qjm1 = qqu[jp1 - 1, i, tracer]
                                qj = qqu[jp1, i, tracer]
                                qjp1 = qqu[jp1 + 1, i, tracer]
                                qjp2 = qqu[jp1 + 2, i, tracer]
                                tmp = (8.0 * (qjp1 - qjm1) + qjm2 - qjp2) * r24
                                pmax = max(qjm1, qj, qjp1) - qj
                                pmin = qj - min(qjm1, qj, qjp1)
                                bounded = min(abs(tmp), pmin, pmax)
                                dcy_p1[t, tracer] = bounded if tmp >= 0.0 else -bounded
                    else:
                        has_m2 = jp1 >= 2
                        has_p2 = jp1 + 2 < nlat
                        for t in range(tlen):
                            i = i0 + t
                            for tracer in range(ntracer):
                                qjm2 = qqu[jp1 - 2, i, tracer] if has_m2 else 0.0
                                qjm1 = qqu[jp1 - 1, i, tracer]
                                qj = qqu[jp1, i, tracer]
                                qjp1 = qqu[jp1 + 1, i, tracer]
                                qjp2 = qqu[jp1 + 2, i, tracer] if has_p2 else 0.0
                                tmp = (8.0 * (qjp1 - qjm1) + qjm2 - qjp2) * r24
                                pmax = max(qjm1, qj, qjp1) - qj
                                pmin = qj - min(qjm1, qj, qjp1)
                                bounded = min(abs(tmp), pmin, pmax)
                                dcy_p1[t, tracer] = bounded if tmp >= 0.0 else -bounded
                else:
                    for t in range(tlen):
                        for tracer in range(ntracer):
                            dcy_p1[t, tracer] = 0.0

                if j < j1p:
                    for t in range(tlen):
                        i = i0 + t
                        for tracer in range(ntracer):
                            qj = qqu[j, i, tracer]
                            alv = al_raw[t, tracer]
                            dcy0 = dcy_0[t, tracer]
                            dcyp1 = dcy_p1[t, tracer]
                            arv = 0.5 * (qj + qqu[jp1, i, tracer]) + (dcy0 - dcyp1) * r13
                            al_raw[t, tracer] = arv

                            a6v = 3.0 * (qj + qj - (alv + arv))
                            da1 = arv - alv
                            da2 = da1 * da1
                            a6da = a6v * da1
                            lt = a6da < -da2
                            gt = (not lt) and (a6da > da2)
                            a6_lt = 3.0 * (alv - qj)
                            a6_gt = 3.0 * (arv - qj)
                            a6_nz = a6_lt if lt else (a6_gt if gt else a6v)
                            ar_nz = (alv - a6_lt) if lt else arv
                            al_nz = (arv - a6_gt) if gt else alv
                            is_zero = dcy0 == 0.0
                            al_prev[t, tracer] = qj if is_zero else al_nz
                            ar_prev[t, tracer] = qj if is_zero else ar_nz
                            a6_prev[t, tracer] = 0.0 if is_zero else a6_nz
                            dcy_0[t, tracer] = dcyp1
                elif j == j1p:
                    for t in range(tlen):
                        i = i0 + t
                        c = cy[j, i]
                        ym = ymass[j, i]
                        if c > 0.0:
                            hc = 0.5 * c
                            c_a6 = 1.0 - r23 * c
                            for tracer in range(ntracer):
                                qj = qqu[j, i, tracer]
                                alv = al_raw[t, tracer]
                                dcy0 = dcy_0[t, tracer]
                                dcyp1 = dcy_p1[t, tracer]
                                arv = 0.5 * (qj + qqu[jp1, i, tracer]) + (dcy0 - dcyp1) * r13
                                al_raw[t, tracer] = arv

                                fy = (
                                    ar_prev[t, tracer]
                                    + hc * (
                                        al_prev[t, tracer]
                                        - ar_prev[t, tracer]
                                        + a6_prev[t, tracer] * c_a6
                                    )
                                ) * ym
                                prev_flux[t, tracer] = fy
                                south_flux[i, tracer] = fy

                                a6v = 3.0 * (qj + qj - (alv + arv))
                                da1 = arv - alv
                                da2 = da1 * da1
                                a6da = a6v * da1
                                lt = a6da < -da2
                                gt = (not lt) and (a6da > da2)
                                a6_lt = 3.0 * (alv - qj)
                                a6_gt = 3.0 * (arv - qj)
                                a6_nz = a6_lt if lt else (a6_gt if gt else a6v)
                                ar_nz = (alv - a6_lt) if lt else arv
                                al_nz = (arv - a6_gt) if gt else alv
                                is_zero = dcy0 == 0.0
                                al_prev[t, tracer] = qj if is_zero else al_nz
                                ar_prev[t, tracer] = qj if is_zero else ar_nz
                                a6_prev[t, tracer] = 0.0 if is_zero else a6_nz
                                dcy_0[t, tracer] = dcyp1
                        else:
                            hc = 0.5 * c
                            c_a6 = 1.0 + r23 * c
                            for tracer in range(ntracer):
                                qj = qqu[j, i, tracer]
                                alv = al_raw[t, tracer]
                                dcy0 = dcy_0[t, tracer]
                                dcyp1 = dcy_p1[t, tracer]
                                arv = 0.5 * (qj + qqu[jp1, i, tracer]) + (dcy0 - dcyp1) * r13
                                al_raw[t, tracer] = arv

                                a6v = 3.0 * (qj + qj - (alv + arv))
                                da1 = arv - alv
                                da2 = da1 * da1
                                a6da = a6v * da1
                                lt = a6da < -da2
                                gt = (not lt) and (a6da > da2)
                                a6_lt = 3.0 * (alv - qj)
                                a6_gt = 3.0 * (arv - qj)
                                a6_nz = a6_lt if lt else (a6_gt if gt else a6v)
                                ar_nz = (alv - a6_lt) if lt else arv
                                al_nz = (arv - a6_gt) if gt else alv
                                is_zero = dcy0 == 0.0
                                al_lim = qj if is_zero else al_nz
                                ar_lim = qj if is_zero else ar_nz
                                a6_lim = 0.0 if is_zero else a6_nz

                                fy = (al_lim - hc * (ar_lim - al_lim + a6_lim * c_a6)) * ym
                                prev_flux[t, tracer] = fy
                                south_flux[i, tracer] = fy

                                al_prev[t, tracer] = al_lim
                                ar_prev[t, tracer] = ar_lim
                                a6_prev[t, tracer] = a6_lim
                                dcy_0[t, tracer] = dcyp1
                else:
                    jm1 = j - 1
                    gf = geofac[jm1]
                    is_north = j == j2p + 1
                    for t in range(tlen):
                        i = i0 + t
                        c = cy[j, i]
                        ym = ymass[j, i]
                        if c > 0.0:
                            hc = 0.5 * c
                            c_a6 = 1.0 - r23 * c
                            for tracer in range(ntracer):
                                qj = qqu[j, i, tracer]
                                alv = al_raw[t, tracer]
                                dcy0 = dcy_0[t, tracer]
                                dcyp1 = dcy_p1[t, tracer]
                                arv = 0.5 * (qj + qqu[jp1, i, tracer]) + (dcy0 - dcyp1) * r13
                                al_raw[t, tracer] = arv

                                fy = (
                                    ar_prev[t, tracer]
                                    + hc * (
                                        al_prev[t, tracer]
                                        - ar_prev[t, tracer]
                                        + a6_prev[t, tracer] * c_a6
                                    )
                                ) * ym
                                dq1[jm1, i, tracer] += (prev_flux[t, tracer] - fy) * gf
                                prev_flux[t, tracer] = fy

                                a6v = 3.0 * (qj + qj - (alv + arv))
                                da1 = arv - alv
                                da2 = da1 * da1
                                a6da = a6v * da1
                                lt = a6da < -da2
                                gt = (not lt) and (a6da > da2)
                                a6_lt = 3.0 * (alv - qj)
                                a6_gt = 3.0 * (arv - qj)
                                a6_nz = a6_lt if lt else (a6_gt if gt else a6v)
                                ar_nz = (alv - a6_lt) if lt else arv
                                al_nz = (arv - a6_gt) if gt else alv
                                is_zero = dcy0 == 0.0
                                al_prev[t, tracer] = qj if is_zero else al_nz
                                ar_prev[t, tracer] = qj if is_zero else ar_nz
                                a6_prev[t, tracer] = 0.0 if is_zero else a6_nz
                                dcy_0[t, tracer] = dcyp1
                        else:
                            hc = 0.5 * c
                            c_a6 = 1.0 + r23 * c
                            for tracer in range(ntracer):
                                qj = qqu[j, i, tracer]
                                alv = al_raw[t, tracer]
                                dcy0 = dcy_0[t, tracer]
                                dcyp1 = dcy_p1[t, tracer]
                                arv = 0.5 * (qj + qqu[jp1, i, tracer]) + (dcy0 - dcyp1) * r13
                                al_raw[t, tracer] = arv

                                a6v = 3.0 * (qj + qj - (alv + arv))
                                da1 = arv - alv
                                da2 = da1 * da1
                                a6da = a6v * da1
                                lt = a6da < -da2
                                gt = (not lt) and (a6da > da2)
                                a6_lt = 3.0 * (alv - qj)
                                a6_gt = 3.0 * (arv - qj)
                                a6_nz = a6_lt if lt else (a6_gt if gt else a6v)
                                ar_nz = (alv - a6_lt) if lt else arv
                                al_nz = (arv - a6_gt) if gt else alv
                                is_zero = dcy0 == 0.0
                                al_lim = qj if is_zero else al_nz
                                ar_lim = qj if is_zero else ar_nz
                                a6_lim = 0.0 if is_zero else a6_nz

                                fy = (al_lim - hc * (ar_lim - al_lim + a6_lim * c_a6)) * ym
                                dq1[jm1, i, tracer] += (prev_flux[t, tracer] - fy) * gf
                                prev_flux[t, tracer] = fy

                                al_prev[t, tracer] = al_lim
                                ar_prev[t, tracer] = ar_lim
                                a6_prev[t, tracer] = a6_lim
                                dcy_0[t, tracer] = dcyp1
                        if is_north:
                            for tracer in range(ntracer):
                                north_flux[i, tracer] = prev_flux[t, tracer]

        for tracer in range(ntracer):
            sumsp = 0.0
            sumnp = 0.0
            for i in range(nlon):
                sumsp += south_flux[i, tracer]
                sumnp += north_flux[i, tracer]
            dq_sp = dq1[0, 0, tracer] - sumsp / float(nlon) * geofac_pc
            dq_np = dq1[nlat - 1, 0, tracer] + sumnp / float(nlon) * geofac_pc
            for i in range(nlon):
                dq1[0, i, tracer] = dq_sp
                dq1[nlat - 1, i, tracer] = dq_np
                dq1[1, i, tracer] = dq_sp
                dq1[nlat - 2, i, tracer] = dq_np

    @njit(
        cache=True,
        parallel=True,
        nogil=True,
        fastmath={"contract"},
        pipeline_class=NoAliasCompiler,
    )
    def _fzppm_tiled_batch_numba_kernel(
        delp1: np.ndarray,
        wz: np.ndarray,
        normalized_vertical_courant: np.ndarray,
        dq1: np.ndarray,
        q: np.ndarray,
        fill: bool,
        q_workspace: np.ndarray,
        dpi_workspace: np.ndarray,
        dc_workspace: np.ndarray,
        al_workspace: np.ndarray,
        ar_workspace: np.ndarray,
        a6_workspace: np.ndarray,
        prev_flux_workspace: np.ndarray,
        col_neg_workspace: np.ndarray,
    ) -> None:
        nlev, nlat, nlon, ntracer = q.shape
        has_precomputed_courant = normalized_vertical_courant.size != 0
        tile = q_workspace.shape[2]
        r13 = 1.0 / 3.0
        r23 = 2.0 / 3.0

        for j in prange(nlat):
            if j == 1 or j == nlat - 2:
                continue
            do_fill_row = fill and j >= 2 and j <= nlat - 3
            tid = get_thread_id()
            qt = q_workspace[tid]
            dpi = dpi_workspace[tid]
            dc = dc_workspace[tid]
            al = al_workspace[tid]
            ar = ar_workspace[tid]
            a6 = a6_workspace[tid]
            pf = prev_flux_workspace[tid]
            col_neg = col_neg_workspace[tid]

            for i0 in range(0, nlon, tile):
                tlen = nlon - i0
                if tlen > tile:
                    tlen = tile

                for t in range(tlen):
                    i = i0 + t
                    for tr in range(ntracer):
                        qt[0, t, tr] = q[0, j, i, tr]
                for k in range(1, nlev):
                    for t in range(tlen):
                        i = i0 + t
                        for tr in range(ntracer):
                            qv = q[k, j, i, tr]
                            qt[k, t, tr] = qv
                            dpi[k - 1, t, tr] = qv - qt[k - 1, t, tr]

                for k in range(1, nlev - 1):
                    for t in range(tlen):
                        i = i0 + t
                        dlp_km1 = delp1[k - 1, j, i]
                        dlp_k = delp1[k, j, i]
                        dlp_kp1 = delp1[k + 1, j, i]
                        c0 = dlp_k / (dlp_km1 + dlp_k + dlp_kp1)
                        c1 = (dlp_km1 + 0.5 * dlp_k) / (dlp_kp1 + dlp_k)
                        c2 = (dlp_kp1 + 0.5 * dlp_k) / (dlp_km1 + dlp_k)
                        for tr in range(ntracer):
                            tmp = c0 * (c1 * dpi[k, t, tr] + c2 * dpi[k - 1, t, tr])
                            q_center = qt[k, t, tr]
                            q_prev = qt[k - 1, t, tr]
                            q_next = qt[k + 1, t, tr]
                            qmax = max(q_prev, q_center, q_next) - q_center
                            qmin = q_center - min(q_prev, q_center, q_next)
                            bounded = min(abs(tmp), qmax, qmin)
                            dc[k, t, tr] = np.copysign(bounded, tmp)

                for t in range(tlen):
                    i = i0 + t
                    dlp0 = delp1[0, j, i]
                    dlp1_i = delp1[1, j, i]
                    dlp2_i = delp1[2, j, i]
                    fac2 = (dlp1_i + dlp2_i) * (dlp0 + dlp1_i + dlp2_i)
                    top_ratio = (dlp1_i + dlp2_i) / (dlp0 + dlp1_i)
                    dlp_last = delp1[nlev - 1, j, i]
                    dlp_prev = delp1[nlev - 2, j, i]
                    bottom_ratio = (dlp_last * dlp_last) / (
                        (dlp_last + dlp_prev) * (2.0 * dlp_last + dlp_prev)
                    )
                    for tr in range(ntracer):
                        fac1 = dpi[1, t, tr] - dpi[0, t, tr] * top_ratio
                        aa = 3.0 * fac1 / fac2
                        bb = 2.0 * dpi[0, t, tr] / (dlp0 + dlp1_i)
                        bb -= r23 * aa * (2.0 * dlp0 + dlp1_i)
                        q0 = qt[0, t, tr]
                        al0 = q0 - dlp0 * (r13 * aa * dlp0 + 0.5 * bb)
                        al1 = dlp0 * (aa * dlp0 + bb) + al0
                        if q0 * al0 <= 0.0:
                            al0 = 0.0
                            dca0 = 0.0
                        else:
                            dca0 = q0 - al0
                        al[0, t, tr] = al0
                        al[1, t, tr] = al1
                        ar[0, t, tr] = al1
                        dc[0, t, tr] = dca0

                        ql = qt[nlev - 1, t, tr]
                        fac1b = dpi[nlev - 2, t, tr] * bottom_ratio
                        arl = ql + fac1b
                        all_ = ql - (fac1b + fac1b)
                        if ql * arl <= 0.0:
                            arl = 0.0
                        ar[nlev - 1, t, tr] = arl
                        al[nlev - 1, t, tr] = all_
                        ar[nlev - 2, t, tr] = all_
                        dc[nlev - 1, t, tr] = arl - ql

                for k in range(2, nlev - 1):
                    for t in range(tlen):
                        i = i0 + t
                        dlp_km2 = delp1[k - 2, j, i]
                        dlp_km1 = delp1[k - 1, j, i]
                        dlp_k = delp1[k, j, i]
                        dlp_kp1 = delp1[k + 1, j, i]
                        c2 = 2.0 / (dlp_km2 + dlp_km1 + dlp_k + dlp_kp1)
                        a1 = (dlp_km2 + dlp_km1) / (2.0 * dlp_km1 + dlp_k)
                        a2 = (dlp_k + dlp_kp1) / (2.0 * dlp_k + dlp_km1)
                        c1_scale = dlp_km1 / (dlp_km1 + dlp_k)
                        for tr in range(ntracer):
                            c1 = dpi[k - 1, t, tr] * c1_scale
                            alk = qt[k - 1, t, tr] + c1 + c2 * (
                                dlp_k * (c1 * (a1 - a2) + a2 * dc[k - 1, t, tr])
                                - dlp_km1 * a1 * dc[k, t, tr]
                            )
                            al[k, t, tr] = alk
                            ar[k - 1, t, tr] = alk

                for kk in range(4):
                    if kk == 0:
                        k = 0
                    elif kk == 1:
                        k = nlev - 1
                    elif kk == 2:
                        k = 1
                    else:
                        k = nlev - 2
                    for t in range(tlen):
                        for tr in range(ntracer):
                            qa = qt[k, t, tr]
                            a6v = 3.0 * (qa + qa - (al[k, t, tr] + ar[k, t, tr]))
                            if dc[k, t, tr] == 0.0:
                                a6[k, t, tr] = 0.0
                                al[k, t, tr] = qa
                                ar[k, t, tr] = qa
                            else:
                                da1 = ar[k, t, tr] - al[k, t, tr]
                                da2 = da1 * da1
                                a6da = a6v * da1
                                if a6da < -da2:
                                    a6v = 3.0 * (al[k, t, tr] - qa)
                                    ar[k, t, tr] = al[k, t, tr] - a6v
                                elif a6da > da2:
                                    a6v = 3.0 * (ar[k, t, tr] - qa)
                                    al[k, t, tr] = ar[k, t, tr] - a6v
                                a6[k, t, tr] = a6v

                for k in range(2, nlev - 2):
                    for t in range(tlen):
                        for tr in range(ntracer):
                            qq = qt[k, t, tr]
                            dpi_km1 = dpi[k - 1, t, tr]
                            dpi_k = dpi[k, t, tr]
                            dca_km1 = dpi_km1 - dpi[k - 2, t, tr]
                            qmp = qq + 2.0 * dpi_km1
                            lac = qq + 1.5 * dca_km1 + 0.5 * dpi_km1
                            qmin = min(qq, qmp, lac)
                            qmax = max(qq, qmp, lac)
                            arv = ar[k, t, tr]
                            if arv < qmin:
                                arv = qmin
                            elif arv > qmax:
                                arv = qmax
                            ar[k, t, tr] = arv

                            dca_kp1 = dpi[k + 1, t, tr] - dpi_k
                            qmp = qq - 2.0 * dpi_k
                            lac = qq + 1.5 * dca_kp1 - 0.5 * dpi_k
                            qmin = min(qq, qmp, lac)
                            qmax = max(qq, qmp, lac)
                            alv = al[k, t, tr]
                            if alv < qmin:
                                alv = qmin
                            elif alv > qmax:
                                alv = qmax
                            al[k, t, tr] = alv
                            a6[k, t, tr] = 3.0 * (qq + qq - (arv + alv))

                for t in range(tlen):
                    col_neg[t] = False

                for t in range(tlen):
                    i = i0 + t
                    wzv = wz[0, j, i]
                    if has_precomputed_courant:
                        vc = normalized_vertical_courant[0, j, i]
                    elif wzv > 0.0:
                        vc = wzv / delp1[0, j, i]
                    else:
                        vc = wzv / delp1[1, j, i]
                    if vc > 0.0:
                        for tr in range(ntracer):
                            val = ar[0, t, tr] + 0.5 * vc * (
                                al[0, t, tr]
                                - ar[0, t, tr]
                                + a6[0, t, tr] * (1.0 - r23 * vc)
                            )
                            flux = wzv * val
                            nv = dq1[0, j, i, tr] - flux
                            dq1[0, j, i, tr] = nv
                            pf[t, tr] = flux
                            if do_fill_row and nv < 0.0:
                                col_neg[t] = True
                    else:
                        for tr in range(ntracer):
                            val = al[1, t, tr] + 0.5 * vc * (
                                al[1, t, tr]
                                - ar[1, t, tr]
                                - a6[1, t, tr] * (1.0 + r23 * vc)
                            )
                            flux = wzv * val
                            nv = dq1[0, j, i, tr] - flux
                            dq1[0, j, i, tr] = nv
                            pf[t, tr] = flux
                            if do_fill_row and nv < 0.0:
                                col_neg[t] = True

                for k in range(1, nlev - 1):
                    for t in range(tlen):
                        i = i0 + t
                        wzv = wz[k, j, i]
                        if has_precomputed_courant:
                            vc = normalized_vertical_courant[k, j, i]
                        elif wzv > 0.0:
                            vc = wzv / delp1[k, j, i]
                        else:
                            vc = wzv / delp1[k + 1, j, i]
                        if vc > 0.0:
                            for tr in range(ntracer):
                                val = ar[k, t, tr] + 0.5 * vc * (
                                    al[k, t, tr]
                                    - ar[k, t, tr]
                                    + a6[k, t, tr] * (1.0 - r23 * vc)
                                )
                                flux = wzv * val
                                nv = dq1[k, j, i, tr] + (pf[t, tr] - flux)
                                dq1[k, j, i, tr] = nv
                                pf[t, tr] = flux
                                if do_fill_row and nv < 0.0:
                                    col_neg[t] = True
                        else:
                            for tr in range(ntracer):
                                val = al[k + 1, t, tr] + 0.5 * vc * (
                                    al[k + 1, t, tr]
                                    - ar[k + 1, t, tr]
                                    - a6[k + 1, t, tr] * (1.0 + r23 * vc)
                                )
                                flux = wzv * val
                                nv = dq1[k, j, i, tr] + (pf[t, tr] - flux)
                                dq1[k, j, i, tr] = nv
                                pf[t, tr] = flux
                                if do_fill_row and nv < 0.0:
                                    col_neg[t] = True

                for t in range(tlen):
                    i = i0 + t
                    for tr in range(ntracer):
                        nv = dq1[nlev - 1, j, i, tr] + pf[t, tr]
                        dq1[nlev - 1, j, i, tr] = nv
                        if do_fill_row and nv < 0.0:
                            col_neg[t] = True

                if do_fill_row:
                    for t in range(tlen):
                        if not col_neg[t]:
                            continue
                        i = i0 + t
                        for tr in range(ntracer):
                            if dq1[0, j, i, tr] < 0.0:
                                dq1[1, j, i, tr] += dq1[0, j, i, tr]
                                dq1[0, j, i, tr] = 0.0
                            for k in range(1, nlev - 1):
                                if dq1[k, j, i, tr] < 0.0:
                                    qup = dq1[k - 1, j, i, tr]
                                    qly = -dq1[k, j, i, tr]
                                    dup = min(qly, qup)
                                    dq1[k - 1, j, i, tr] = qup - dup
                                    dq1[k, j, i, tr] = dup - qly
                                    dq1[k + 1, j, i, tr] += dq1[k, j, i, tr]
                                    dq1[k, j, i, tr] = 0.0
                            if dq1[nlev - 1, j, i, tr] < 0.0:
                                qup = dq1[nlev - 2, j, i, tr]
                                qly = -dq1[nlev - 1, j, i, tr]
                                dup = min(qly, qup)
                                dq1[nlev - 2, j, i, tr] = qup - dup
                                dq1[nlev - 1, j, i, tr] = 0.0

    @njit(
        nogil=True,
        fastmath={"contract"},
        pipeline_class=NoAliasCompiler,
    )
    def _fzppm_tile_to_vmr_qt(
        delp1: np.ndarray,
        delp2: np.ndarray,
        wz: np.ndarray,
        normalized_vertical_courant: np.ndarray,
        has_precomputed_courant: bool,
        dq1: np.ndarray,
        q: np.ndarray,
        j: int,
        i0: int,
        tlen: int,
        do_fill_row: bool,
        qt: np.ndarray,
        dpi: np.ndarray,
        dc: np.ndarray,
        al: np.ndarray,
        ar: np.ndarray,
        a6: np.ndarray,
        pf: np.ndarray,
        col_neg: np.ndarray,
    ) -> None:
        """Run tiled FZPPM + optional vertical fill + /delp2 conversion into L2-hot qt."""
        nlev = q.shape[0]
        ntracer = q.shape[3]
        r13 = 1.0 / 3.0
        r23 = 2.0 / 3.0

        for t in range(tlen):
            i = i0 + t
            for tr in range(ntracer):
                qt[0, t, tr] = q[0, j, i, tr]
        for k in range(1, nlev):
            for t in range(tlen):
                i = i0 + t
                for tr in range(ntracer):
                    qv = q[k, j, i, tr]
                    qt[k, t, tr] = qv
                    dpi[k - 1, t, tr] = qv - qt[k - 1, t, tr]

        for k in range(1, nlev - 1):
            for t in range(tlen):
                i = i0 + t
                dlp_km1 = delp1[k - 1, j, i]
                dlp_k = delp1[k, j, i]
                dlp_kp1 = delp1[k + 1, j, i]
                c0 = dlp_k / (dlp_km1 + dlp_k + dlp_kp1)
                c1 = (dlp_km1 + 0.5 * dlp_k) / (dlp_kp1 + dlp_k)
                c2 = (dlp_kp1 + 0.5 * dlp_k) / (dlp_km1 + dlp_k)
                for tr in range(ntracer):
                    tmp = c0 * (c1 * dpi[k, t, tr] + c2 * dpi[k - 1, t, tr])
                    q_center = qt[k, t, tr]
                    q_prev = qt[k - 1, t, tr]
                    q_next = qt[k + 1, t, tr]
                    qmax = max(q_prev, q_center, q_next) - q_center
                    qmin = q_center - min(q_prev, q_center, q_next)
                    bounded = min(abs(tmp), qmax, qmin)
                    dc[k, t, tr] = np.copysign(bounded, tmp)

        for t in range(tlen):
            i = i0 + t
            dlp0 = delp1[0, j, i]
            dlp1_i = delp1[1, j, i]
            dlp2_i = delp1[2, j, i]
            fac2 = (dlp1_i + dlp2_i) * (dlp0 + dlp1_i + dlp2_i)
            top_ratio = (dlp1_i + dlp2_i) / (dlp0 + dlp1_i)
            dlp_last = delp1[nlev - 1, j, i]
            dlp_prev = delp1[nlev - 2, j, i]
            bottom_ratio = (dlp_last * dlp_last) / (
                (dlp_last + dlp_prev) * (2.0 * dlp_last + dlp_prev)
            )
            for tr in range(ntracer):
                fac1 = dpi[1, t, tr] - dpi[0, t, tr] * top_ratio
                aa = 3.0 * fac1 / fac2
                bb = 2.0 * dpi[0, t, tr] / (dlp0 + dlp1_i)
                bb -= r23 * aa * (2.0 * dlp0 + dlp1_i)
                q0 = qt[0, t, tr]
                al0 = q0 - dlp0 * (r13 * aa * dlp0 + 0.5 * bb)
                al1 = dlp0 * (aa * dlp0 + bb) + al0
                if q0 * al0 <= 0.0:
                    al0 = 0.0
                    dca0 = 0.0
                else:
                    dca0 = q0 - al0
                al[0, t, tr] = al0
                al[1, t, tr] = al1
                ar[0, t, tr] = al1
                dc[0, t, tr] = dca0

                ql = qt[nlev - 1, t, tr]
                fac1b = dpi[nlev - 2, t, tr] * bottom_ratio
                arl = ql + fac1b
                all_ = ql - (fac1b + fac1b)
                if ql * arl <= 0.0:
                    arl = 0.0
                ar[nlev - 1, t, tr] = arl
                al[nlev - 1, t, tr] = all_
                ar[nlev - 2, t, tr] = all_
                dc[nlev - 1, t, tr] = arl - ql

        for k in range(2, nlev - 1):
            for t in range(tlen):
                i = i0 + t
                dlp_km2 = delp1[k - 2, j, i]
                dlp_km1 = delp1[k - 1, j, i]
                dlp_k = delp1[k, j, i]
                dlp_kp1 = delp1[k + 1, j, i]
                c2 = 2.0 / (dlp_km2 + dlp_km1 + dlp_k + dlp_kp1)
                a1 = (dlp_km2 + dlp_km1) / (2.0 * dlp_km1 + dlp_k)
                a2 = (dlp_k + dlp_kp1) / (2.0 * dlp_k + dlp_km1)
                c1_scale = dlp_km1 / (dlp_km1 + dlp_k)
                for tr in range(ntracer):
                    c1 = dpi[k - 1, t, tr] * c1_scale
                    alk = qt[k - 1, t, tr] + c1 + c2 * (
                        dlp_k * (c1 * (a1 - a2) + a2 * dc[k - 1, t, tr])
                        - dlp_km1 * a1 * dc[k, t, tr]
                    )
                    al[k, t, tr] = alk
                    ar[k - 1, t, tr] = alk

        for kk in range(4):
            if kk == 0:
                k = 0
            elif kk == 1:
                k = nlev - 1
            elif kk == 2:
                k = 1
            else:
                k = nlev - 2
            for t in range(tlen):
                for tr in range(ntracer):
                    qa = qt[k, t, tr]
                    alv = al[k, t, tr]
                    arv = ar[k, t, tr]
                    a6v = 3.0 * (qa + qa - (alv + arv))
                    da1 = arv - alv
                    da2 = da1 * da1
                    a6da = a6v * da1
                    lt = a6da < -da2
                    gt = (not lt) and (a6da > da2)
                    a6_lt = 3.0 * (alv - qa)
                    a6_gt = 3.0 * (arv - qa)
                    a6_nz = a6_lt if lt else (a6_gt if gt else a6v)
                    ar_nz = (alv - a6_lt) if lt else arv
                    al_nz = (arv - a6_gt) if gt else alv
                    is_zero = dc[k, t, tr] == 0.0
                    a6[k, t, tr] = 0.0 if is_zero else a6_nz
                    al[k, t, tr] = qa if is_zero else al_nz
                    ar[k, t, tr] = qa if is_zero else ar_nz

        for k in range(2, nlev - 2):
            for t in range(tlen):
                for tr in range(ntracer):
                    qq = qt[k, t, tr]
                    dpi_km1 = dpi[k - 1, t, tr]
                    dpi_k = dpi[k, t, tr]
                    dca_km1 = dpi_km1 - dpi[k - 2, t, tr]
                    qmp = qq + 2.0 * dpi_km1
                    lac = qq + 1.5 * dca_km1 + 0.5 * dpi_km1
                    qmin = min(qq, qmp, lac)
                    qmax = max(qq, qmp, lac)
                    arv = min(max(ar[k, t, tr], qmin), qmax)
                    ar[k, t, tr] = arv

                    dca_kp1 = dpi[k + 1, t, tr] - dpi_k
                    qmp = qq - 2.0 * dpi_k
                    lac = qq + 1.5 * dca_kp1 - 0.5 * dpi_k
                    qmin = min(qq, qmp, lac)
                    qmax = max(qq, qmp, lac)
                    alv = min(max(al[k, t, tr], qmin), qmax)
                    al[k, t, tr] = alv
                    a6[k, t, tr] = 3.0 * (qq + qq - (arv + alv))

        for t in range(tlen):
            col_neg[t] = False

        for t in range(tlen):
            i = i0 + t
            wzv = wz[0, j, i]
            if has_precomputed_courant:
                vc = normalized_vertical_courant[0, j, i]
            elif wzv > 0.0:
                vc = wzv / delp1[0, j, i]
            else:
                vc = wzv / delp1[1, j, i]
            if vc > 0.0:
                for tr in range(ntracer):
                    val = ar[0, t, tr] + 0.5 * vc * (
                        al[0, t, tr]
                        - ar[0, t, tr]
                        + a6[0, t, tr] * (1.0 - r23 * vc)
                    )
                    flux = wzv * val
                    nv = dq1[0, j, i, tr] - flux
                    qt[0, t, tr] = nv
                    pf[t, tr] = flux
                    if do_fill_row and nv < 0.0:
                        col_neg[t] = True
            else:
                for tr in range(ntracer):
                    val = al[1, t, tr] + 0.5 * vc * (
                        al[1, t, tr]
                        - ar[1, t, tr]
                        - a6[1, t, tr] * (1.0 + r23 * vc)
                    )
                    flux = wzv * val
                    nv = dq1[0, j, i, tr] - flux
                    qt[0, t, tr] = nv
                    pf[t, tr] = flux
                    if do_fill_row and nv < 0.0:
                        col_neg[t] = True

        for k in range(1, nlev - 1):
            for t in range(tlen):
                i = i0 + t
                wzv = wz[k, j, i]
                if has_precomputed_courant:
                    vc = normalized_vertical_courant[k, j, i]
                elif wzv > 0.0:
                    vc = wzv / delp1[k, j, i]
                else:
                    vc = wzv / delp1[k + 1, j, i]
                if vc > 0.0:
                    for tr in range(ntracer):
                        val = ar[k, t, tr] + 0.5 * vc * (
                            al[k, t, tr]
                            - ar[k, t, tr]
                            + a6[k, t, tr] * (1.0 - r23 * vc)
                        )
                        flux = wzv * val
                        nv = dq1[k, j, i, tr] + (pf[t, tr] - flux)
                        qt[k, t, tr] = nv
                        pf[t, tr] = flux
                        if do_fill_row and nv < 0.0:
                            col_neg[t] = True
                else:
                    for tr in range(ntracer):
                        val = al[k + 1, t, tr] + 0.5 * vc * (
                            al[k + 1, t, tr]
                            - ar[k + 1, t, tr]
                            - a6[k + 1, t, tr] * (1.0 + r23 * vc)
                        )
                        flux = wzv * val
                        nv = dq1[k, j, i, tr] + (pf[t, tr] - flux)
                        qt[k, t, tr] = nv
                        pf[t, tr] = flux
                        if do_fill_row and nv < 0.0:
                            col_neg[t] = True

        for t in range(tlen):
            i = i0 + t
            for tr in range(ntracer):
                nv = dq1[nlev - 1, j, i, tr] + pf[t, tr]
                qt[nlev - 1, t, tr] = nv
                if do_fill_row and nv < 0.0:
                    col_neg[t] = True

        if do_fill_row:
            for t in range(tlen):
                if not col_neg[t]:
                    continue
                for tr in range(ntracer):
                    if qt[0, t, tr] < 0.0:
                        qt[1, t, tr] += qt[0, t, tr]
                        qt[0, t, tr] = 0.0
                    for k in range(1, nlev - 1):
                        if qt[k, t, tr] < 0.0:
                            qup = qt[k - 1, t, tr]
                            qly = -qt[k, t, tr]
                            dup = min(qly, qup)
                            qt[k - 1, t, tr] = qup - dup
                            qt[k, t, tr] = dup - qly
                            qt[k + 1, t, tr] += qt[k, t, tr]
                            qt[k, t, tr] = 0.0
                    if qt[nlev - 1, t, tr] < 0.0:
                        qup = qt[nlev - 2, t, tr]
                        qly = -qt[nlev - 1, t, tr]
                        dup = min(qly, qup)
                        qt[nlev - 2, t, tr] = qup - dup
                        qt[nlev - 1, t, tr] = 0.0

        for k in range(nlev):
            for t in range(tlen):
                inv_delp2 = 1.0 / delp2[k, j, i0 + t]
                for tr in range(ntracer):
                    val = qt[k, t, tr] * inv_delp2
                    if val < 0.0:
                        val = 1.0e-26
                    qt[k, t, tr] = val

    @njit(cache=True, nogil=True)
    def _advect_tracers_horiz_fast_numba_kernel(
        q: np.ndarray,
        dq1: np.ndarray,
        delp1: np.ndarray,
        pu: np.ndarray,
        xmass: np.ndarray,
        ymass: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        geofac: np.ndarray,
        geofac_pc: float,
        ua: np.ndarray,
        va: np.ndarray,
        jn: np.ndarray,
        js: np.ndarray,
        area_1d: np.ndarray,
        qqu: np.ndarray,
        qqv: np.ndarray,
        dcx: np.ndarray,
        fx: np.ndarray,
        al_x: np.ndarray,
        ar_x: np.ndarray,
        a6_x: np.ndarray,
        dc_x: np.ndarray,
        qa_x: np.ndarray,
        y_work_8x: np.ndarray,
        south_flux_y: np.ndarray,
        north_flux_y: np.ndarray,
        south_dao2_y: np.ndarray,
        north_dao2_y: np.ndarray,
    ) -> None:
        nlev = q.shape[0]
        for level in range(nlev):
            _average_const_poles_batch_numba_kernel(q[level], delp1[level], area_1d)
            _init_dq_mass_numba_kernel(q[level], dq1[level], delp1[level])
            _calc_advec_cross_terms_batch_numba_kernel(
                q[level],
                ua[level],
                va[level],
                int(jn[level]),
                int(js[level]),
                qqu,
                qqv,
            )
            _xyadv_dao2_apply_batch_numba_kernel(
                q[level], qqu, qqv, ua[level], va[level], south_dao2_y, north_dao2_y
            )
            _xtp_batch_numba_kernel(
                dq1[level],
                qqv,
                pu[level],
                cx[level],
                xmass[level],
                int(jn[level]),
                int(js[level]),
                dcx,
                fx,
                al_x,
                ar_x,
                a6_x,
                dc_x,
                qa_x,
            )
            _ytp_streaming_batch_numba_kernel(
                dq1[level],
                qqu,
                cy[level],
                ymass[level],
                geofac,
                geofac_pc,
                y_work_8x,
                south_flux_y,
                north_flux_y,
            )

    @njit(cache=True, nogil=True)
    def _advect_tracers_fast_numba_kernel(
        q: np.ndarray,
        dq1: np.ndarray,
        delp1: np.ndarray,
        delp2: np.ndarray,
        pu: np.ndarray,
        xmass: np.ndarray,
        ymass: np.ndarray,
        wz: np.ndarray,
        normalized_vertical_courant: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        geofac: np.ndarray,
        geofac_pc: float,
        ua: np.ndarray,
        va: np.ndarray,
        jn: np.ndarray,
        js: np.ndarray,
        area_1d: np.ndarray,
        fill: bool,
        qqu: np.ndarray,
        qqv: np.ndarray,
        dcx: np.ndarray,
        fx: np.ndarray,
        al_x: np.ndarray,
        ar_x: np.ndarray,
        a6_x: np.ndarray,
        dc_x: np.ndarray,
        qa_x: np.ndarray,
        y_work_8x: np.ndarray,
        south_flux_y: np.ndarray,
        north_flux_y: np.ndarray,
        south_dao2_y: np.ndarray,
        north_dao2_y: np.ndarray,
        q_tile_z: np.ndarray,
        dpi_z: np.ndarray,
        dc_z: np.ndarray,
        al_z: np.ndarray,
        ar_z: np.ndarray,
        a6_z: np.ndarray,
        prev_flux_z: np.ndarray,
        col_neg_z: np.ndarray,
        finalize_output: bool,
    ) -> None:
        _advect_tracers_horiz_fast_numba_kernel(
            q,
            dq1,
            delp1,
            pu,
            xmass,
            ymass,
            cx,
            cy,
            geofac,
            geofac_pc,
            ua,
            va,
            jn,
            js,
            area_1d,
            qqu,
            qqv,
            dcx,
            fx,
            al_x,
            ar_x,
            a6_x,
            dc_x,
            qa_x,
            y_work_8x,
            south_flux_y,
            north_flux_y,
            south_dao2_y,
            north_dao2_y,
        )
        _fzppm_tiled_batch_numba_kernel(
            delp1,
            wz,
            normalized_vertical_courant,
            dq1,
            q,
            fill,
            q_tile_z,
            dpi_z,
            dc_z,
            al_z,
            ar_z,
            a6_z,
            prev_flux_z,
            col_neg_z,
        )
        if finalize_output:
            _finalize_tpcore_output_numba_kernel(dq1, delp2)


else:

    def _fzppm_tile_to_vmr_qt(*args, **kwargs) -> None:
        raise RuntimeError("numba is not available")

    def _advect_tracers_horiz_fast_numba_kernel(*args, **kwargs) -> None:
        raise RuntimeError("numba is not available")

    def _advect_tracers_fast_numba_kernel(*args, **kwargs) -> None:
        raise RuntimeError("numba is not available")

    def _xyadv_dao2_apply_batch_numba_kernel(*args, **kwargs) -> None:
        raise RuntimeError("numba is not available")

    def _ytp_streaming_batch_numba_kernel(*args, **kwargs) -> None:
        raise RuntimeError("numba is not available")

    def _fzppm_tiled_batch_numba_kernel(*args, **kwargs) -> None:
        raise RuntimeError("numba is not available")

    def _normalized_vertical_courant_numba_kernel(
        delp1: np.ndarray, wz: np.ndarray, result: np.ndarray
    ) -> None:
        raise RuntimeError("numba is not available")

    def _average_const_poles_batch_numba_kernel(q: np.ndarray, delp1: np.ndarray, area_1d: np.ndarray) -> None:
        raise RuntimeError("numba is not available")


    def _qckxyz_batch_numba_kernel(dq1: np.ndarray) -> None:
        raise RuntimeError("numba is not available")


    def _qckxyz_needs_fill_numba_kernel(dq1: np.ndarray) -> bool:
        raise RuntimeError("numba is not available")


    def _qckxyz_columns_numba_kernel(dq1: np.ndarray) -> None:
        raise RuntimeError("numba is not available")


    def _finalize_tpcore_output_numba_kernel(dq1: np.ndarray, delp2: np.ndarray) -> None:
        raise RuntimeError("numba is not available")


    def _advect_tracers_fused_numba_kernel(
        q: np.ndarray,
        dq1: np.ndarray,
        delp1: np.ndarray,
        delp2: np.ndarray,
        pu: np.ndarray,
        xmass: np.ndarray,
        ymass: np.ndarray,
        wz: np.ndarray,
        normalized_vertical_courant: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        geofac: np.ndarray,
        geofac_pc: float,
        ua: np.ndarray,
        va: np.ndarray,
        jn: np.ndarray,
        js: np.ndarray,
        area_1d: np.ndarray,
        fill: bool,
        qqu: np.ndarray,
        qqv: np.ndarray,
        dcx: np.ndarray,
        fx: np.ndarray,
        al_x: np.ndarray,
        ar_x: np.ndarray,
        a6_x: np.ndarray,
        dc_x: np.ndarray,
        qa_x: np.ndarray,
        dcy: np.ndarray,
        al_y: np.ndarray,
        ar_y: np.ndarray,
        a6_y: np.ndarray,
        south_flux_y: np.ndarray,
        north_flux_y: np.ndarray,
        south_dao2_y: np.ndarray,
        north_dao2_y: np.ndarray,
        dpi_z: np.ndarray,
        dc_z: np.ndarray,
        al_z: np.ndarray,
        ar_z: np.ndarray,
        a6_z: np.ndarray,
        dca_z: np.ndarray,
        prev_flux_z: np.ndarray,
        finalize_output: bool,
    ) -> None:
        raise RuntimeError("numba is not available")


    def _fzppm_batch_numba_kernel(
        delp1: np.ndarray,
        wz: np.ndarray,
        normalized_vertical_courant: np.ndarray,
        dq1: np.ndarray,
        q: np.ndarray,
        dpi_workspace: np.ndarray,
        dc_workspace: np.ndarray,
        al_workspace: np.ndarray,
        ar_workspace: np.ndarray,
        a6_workspace: np.ndarray,
        dca_workspace: np.ndarray,
        prev_flux_workspace: np.ndarray,
    ) -> None:
        raise RuntimeError("numba is not available")
