"""Runtime TPCORE operator, workspaces, and execution composition."""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps

import numpy as np

from wombat_transport.transport.numba_control import (
    NoAliasCompiler,
    configure_numba_threads,
    numba_available_and_enabled,
    numba_thread_count,
)
from wombat_transport.transport.tpcore import _kernels as nb
from wombat_transport.transport.tpcore import _reference

if nb._NUMBA_AVAILABLE:
    from numba import get_thread_id, njit, prange
else:  # pragma: no cover - exercised in environments without numba.
    get_thread_id = None
    njit = None
    prange = range

_TPCORE_QQV_RING_CAP = 8

_numba_tpcore_mode = nb._numba_tpcore_mode
_numba_tpcore_enabled = nb._numba_tpcore_enabled
_numba_tpcore_z_enabled = nb._numba_tpcore_z_enabled
_numba_tpcore_x_enabled = nb._numba_tpcore_x_enabled
_numba_tpcore_y_enabled = nb._numba_tpcore_y_enabled
_numba_tpcore_prepass_enabled = nb._numba_tpcore_prepass_enabled


@dataclass
class TpcoreWorkspace:
    """Reusable contiguous storage owned independently by each tracer block."""

    tracer_shape: tuple[int, int, int, int]
    lane_width: int
    state_a: np.ndarray
    state_b: np.ndarray
    blocks: list[nb._TpcoreNumbaWorkspace]

    def bind_state_storage(self, storage: np.ndarray) -> None:
        """Bind caller-owned block storage without copying tracer values."""

        if not isinstance(storage, np.ndarray):
            raise TypeError("TPCORE state storage must be a NumPy array")
        if storage.shape != self.state_a.shape:
            raise ValueError("TPCORE state storage shape does not match the workspace")
        if storage.dtype != np.dtype(np.float64):
            raise ValueError("TPCORE state storage must use float64")
        if not storage.flags.c_contiguous or not storage.flags.writeable:
            raise ValueError("TPCORE state storage must be writable and C-contiguous")
        self.state_a = storage
        for block_index, block in enumerate(self.blocks):
            block.q = self.state_a[block_index]
            block.dq1 = self.state_b[block_index]


def make_tpcore_workspace(
    tracer_shape: tuple[int, int, int, int], lane_width: int
) -> TpcoreWorkspace:
    """Allocate reusable per-block input, output, and scratch arrays."""

    if len(tracer_shape) != 4 or tracer_shape[-1] < 1:
        raise ValueError("tracer_shape must describe at least one canonical tracer")
    if lane_width < 1:
        raise ValueError("lane_width must be positive")
    nlev, nlat, nlon, ntracer = tracer_shape
    nblock = (ntracer + lane_width - 1) // lane_width
    state_a = np.empty((nblock, nlev, nlat, nlon, lane_width), dtype=np.float64)
    state_b = np.empty_like(state_a)
    blocks = [nb._TpcoreNumbaWorkspace(nlev, nlat, nlon, lane_width, 1) for _ in range(nblock)]
    for block_index, block in enumerate(blocks):
        block.q = state_a[block_index]
        block.dq1 = state_b[block_index]
    return TpcoreWorkspace(
        tracer_shape=tracer_shape,
        lane_width=lane_width,
        state_a=state_a,
        state_b=state_b,
        blocks=blocks,
    )


def pack_tracer_blocks(tracer_conc: np.ndarray, lane_width: int) -> tuple[np.ndarray, int]:
    """Pack canonical tracers for private harness and benchmark tooling."""

    if tracer_conc.ndim != 4:
        raise ValueError("tracer_conc must have shape (lev, lat, lon, tracer)")
    if lane_width < 1:
        raise ValueError("lane_width must be positive")
    nlev, nlat, nlon, ntracer = tracer_conc.shape
    nblock = (ntracer + lane_width - 1) // lane_width
    blocks = np.zeros((nblock, nlev, nlat, nlon, lane_width), dtype=np.float64)
    for block in range(nblock):
        start = block * lane_width
        stop = min(start + lane_width, ntracer)
        blocks[block, :, :, :, : stop - start] = tracer_conc[:, :, :, start:stop]
    return blocks, ntracer


def unpack_tracer_blocks(blocks: np.ndarray, ntracer: int) -> np.ndarray:
    """Unpack private harness block storage into canonical tracer layout."""

    if blocks.ndim != 5:
        raise ValueError("blocks must have shape (block, lev, lat, lon, lane)")
    lane_width = blocks.shape[-1]
    if ntracer < 1 or ntracer > blocks.shape[0] * lane_width:
        raise ValueError("ntracer is outside the capacity of blocks")
    output = np.empty((*blocks.shape[1:4], ntracer), dtype=np.float64)
    for block in range(blocks.shape[0]):
        start = block * lane_width
        stop = min(start + lane_width, ntracer)
        if start >= stop:
            break
        output[:, :, :, start:stop] = blocks[block, :, :, :, : stop - start]
    return output


def load_tpcore_workspace(tracer_conc: np.ndarray, workspace: TpcoreWorkspace) -> None:
    """Load private harness and benchmark workspace storage."""

    tracer_conc = np.asarray(tracer_conc, dtype=np.float64)
    if tracer_conc.shape != workspace.tracer_shape:
        raise ValueError("block workspace does not match tracer_conc")
    lane_width = workspace.lane_width
    ntracer = tracer_conc.shape[-1]
    if (
        _load_tpcore_blocks_parallel is not None
        and len(workspace.blocks) >= 2
        and numba_available_and_enabled()
        and numba_thread_count() > 1
    ):
        configure_numba_threads(available=True)
        _load_tpcore_blocks_parallel(
            np.ascontiguousarray(tracer_conc),
            workspace.state_a,
            ntracer,
        )
        return
    for block, block_workspace in enumerate(workspace.blocks):
        start = block * lane_width
        stop = min(start + lane_width, ntracer)
        block_workspace.q.fill(0.0)
        block_workspace.q[:, :, :, : stop - start] = tracer_conc[:, :, :, start:stop]


def unpack_tpcore_workspace(workspace: TpcoreWorkspace) -> np.ndarray:
    """Copy private harness block outputs back to canonical storage."""

    nlev, nlat, nlon, ntracer = workspace.tracer_shape
    lane_width = workspace.lane_width
    output = np.empty((nlev, nlat, nlon, ntracer), dtype=np.float64)
    for block, block_workspace in enumerate(workspace.blocks):
        start = block * lane_width
        stop = min(start + lane_width, ntracer)
        output[:, :, :, start:stop] = block_workspace.dq1[:, :, :, : stop - start]
    return output


if njit is not None:
    @njit(parallel=True, nogil=True, cache=True)
    def _load_tpcore_blocks_parallel(
        src: np.ndarray,
        dst: np.ndarray,
        ntracer: int,
    ) -> None:
        """Pack canonical tracers into block storage with parallel NUMA first-touch."""
        nblock, nlev, nlat, nlon, lane = dst.shape
        for block in prange(nblock):
            start = block * lane
            width = ntracer - start
            if width > lane:
                width = lane
            for k in range(nlev):
                for j in range(nlat):
                    for i in range(nlon):
                        for tr in range(width):
                            dst[block, k, j, i, tr] = src[k, j, i, start + tr]
                        for tr in range(width, lane):
                            dst[block, k, j, i, tr] = 0.0

    @njit(parallel=True, nogil=True, cache=True)
    def _reblock_blocks_parallel(
        src: np.ndarray,
        dst: np.ndarray,
        tracer_count: int,
    ) -> None:
        """Reblock 6-D tracer storage with parallel NUMA first-touch per target block."""
        ntime, nblock, nlev, nlat, nlon, dst_lane = dst.shape
        src_lane = src.shape[5]
        for target_block in prange(nblock):
            block_start = target_block * dst_lane
            active = tracer_count - block_start
            if active > dst_lane:
                active = dst_lane
            for t in range(ntime):
                for k in range(nlev):
                    for j in range(nlat):
                        for i in range(nlon):
                            for lane in range(active):
                                global_tr = block_start + lane
                                sb = global_tr // src_lane
                                sl = global_tr - sb * src_lane
                                dst[t, target_block, k, j, i, lane] = src[
                                    t, sb, k, j, i, sl
                                ]
                            for lane in range(active, dst_lane):
                                dst[t, target_block, k, j, i, lane] = 0.0

    # Recompile the existing leaf implementations without their internal
    # parallel regions.  This keeps arithmetic identical while assigning
    # concurrency exclusively to independent tracer blocks.
    _average_const_poles_serial = njit(
        nogil=True, pipeline_class=NoAliasCompiler
    )(nb._average_const_poles_batch_numba_kernel.py_func)
    _init_dq_mass_serial = njit(
        nogil=True, pipeline_class=NoAliasCompiler
    )(nb._init_dq_mass_numba_kernel.py_func)
    _calc_cross_terms_serial = njit(
        nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler
    )(nb._calc_advec_cross_terms_batch_numba_kernel.py_func)
    _xadv_dao2_apply_serial = njit(
        nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler
    )(nb._xadv_dao2_apply_batch_numba_kernel.py_func)
    _yadv_dao2_apply_serial = njit(
        nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler
    )(nb._yadv_dao2_apply_batch_numba_kernel.py_func)
    _xtp_serial = njit(
        nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler
    )(nb._xtp_batch_numba_kernel.py_func)
    _ytp_serial = njit(
        nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler
    )(nb._ytp_batch_numba_kernel.py_func)
    _fzppm_serial = njit(
        nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler
    )(nb._fzppm_batch_numba_kernel.py_func)
    _xyadv_dao2_apply_serial = njit(
        nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler
    )(nb._xyadv_dao2_apply_batch_numba_kernel.py_func)
    _ytp_streaming_serial = njit(
        nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler
    )(nb._ytp_streaming_batch_numba_kernel.py_func)
    _fzppm_tiled_serial = njit(
        nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler
    )(nb._fzppm_tiled_batch_numba_kernel.py_func)
    _advect_one_block_fast_spatial = nb._advect_tracers_fast_numba_kernel
    _advect_one_block_horiz_fast_spatial = nb._advect_tracers_horiz_fast_numba_kernel

    @njit(nogil=True, pipeline_class=NoAliasCompiler)
    def _qck_finalize_columns_serial(
        dq1: np.ndarray,
        delp2: np.ndarray,
        fill: bool,
        finalize_output: bool,
    ) -> None:
        nlev, nlat, nlon, ntracer = dq1.shape
        for j in range(nlat):
            if j == 1 or j == nlat - 2:
                continue
            for i in range(nlon):
                if fill and j >= 2 and j <= nlat - 3:
                    needs_fill = False
                    for k in range(nlev):
                        for tracer in range(ntracer):
                            if dq1[k, j, i, tracer] < 0.0:
                                needs_fill = True
                                break
                        if needs_fill:
                            break
                    if needs_fill:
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
                if finalize_output:
                    for k in range(nlev):
                        inv_delp = 1.0 / delp2[k, j, i]
                        for tracer in range(ntracer):
                            value = dq1[k, j, i, tracer] * inv_delp
                            if value < 0.0:
                                value = 1.0e-26
                            dq1[k, j, i, tracer] = value
        if finalize_output:
            for k in range(nlev):
                for i in range(nlon):
                    for tracer in range(ntracer):
                        dq1[k, 1, i, tracer] = dq1[k, 0, i, tracer]
                        dq1[k, nlat - 2, i, tracer] = dq1[k, nlat - 1, i, tracer]

    @njit(nogil=True)
    def _advect_one_block_serial(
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
        for level in range(q.shape[0]):
            _average_const_poles_serial(q[level], delp1[level], area_1d)
            _init_dq_mass_serial(q[level], dq1[level], delp1[level])
            _calc_cross_terms_serial(q[level], ua[level], va[level], int(jn[level]), int(js[level]), qqu, qqv)
            _xadv_dao2_apply_serial(q[level], qqv, ua[level], int(jn[level]), int(js[level]))
            _yadv_dao2_apply_serial(q[level], qqu, va[level], south_dao2_y, north_dao2_y)
            _xtp_serial(
                dq1[level], qqv, pu[level], cx[level], xmass[level], int(jn[level]), int(js[level]),
                dcx, fx, al_x, ar_x, a6_x, dc_x, qa_x,
            )
            _ytp_serial(
                dq1[level], qqu, qqv, cy[level], ymass[level], geofac, geofac_pc,
                dcy, al_y, ar_y, a6_y, south_flux_y, north_flux_y,
            )
        _fzppm_serial(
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
        _qck_finalize_columns_serial(dq1, delp2, fill, finalize_output)

    @njit(nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler)
    def _calc_qqu_only_serial(
        q: np.ndarray,
        dq1: np.ndarray,
        delp1: np.ndarray,
        ua: np.ndarray,
        jn: int,
        js: int,
        qqu: np.ndarray,
    ) -> None:
        nlat, nlon, ntracer = q.shape
        j1p = 2
        j2p = nlat - 3
        for j in range(j1p):
            for i in range(nlon):
                mass = delp1[j, i]
                for tr in range(ntracer):
                    qv = q[j, i, tr]
                    qqu[j, i, tr] = qv
                    dq1[j, i, tr] = qv * mass
        for j in range(j2p + 1, nlat):
            for i in range(nlon):
                mass = delp1[j, i]
                for tr in range(ntracer):
                    qv = q[j, i, tr]
                    qqu[j, i, tr] = qv
                    dq1[j, i, tr] = qv * mass

        for j in range(j1p, j2p + 1):
            if j <= js or j >= jn:
                for i in range(nlon):
                    ua_value = ua[j, i]
                    iu0 = int(ua_value)
                    ru = ua_value - float(iu0)
                    iu_mod = i - iu0
                    while iu_mod < 0:
                        iu_mod += nlon
                    while iu_mod >= nlon:
                        iu_mod -= nlon
                    if ua_value >= 0.0:
                        im1 = iu_mod - 1 if iu_mod > 0 else nlon - 1
                        for tr in range(ntracer):
                            q_center = q[j, i, tr]
                            q_i = q[j, iu_mod, tr]
                            delta = q_i + ru * (q[j, im1, tr] - q_i) - q_center
                            qqu[j, i, tr] = q_center + 0.5 * delta
                    else:
                        ip1 = iu_mod + 1 if iu_mod < nlon - 1 else 0
                        for tr in range(ntracer):
                            q_center = q[j, i, tr]
                            q_i = q[j, iu_mod, tr]
                            delta = q_i + ru * (q_i - q[j, ip1, tr]) - q_center
                            qqu[j, i, tr] = q_center + 0.5 * delta
            else:
                for i in range(nlon):
                    ua_value = ua[j, i]
                    iu_mod = int((i + 1.0) - ua_value) - 1
                    while iu_mod < 0:
                        iu_mod += nlon
                    while iu_mod >= nlon:
                        iu_mod -= nlon
                    ip1 = iu_mod + 1 if iu_mod < nlon - 1 else 0
                    half_ua = 0.5 * ua_value
                    for tr in range(ntracer):
                        qqu[j, i, tr] = q[j, i, tr] + half_ua * (
                            q[j, iu_mod, tr] - q[j, ip1, tr]
                        )

    @njit(nogil=True, fastmath={"contract"}, pipeline_class=NoAliasCompiler)
    def _fused_qqv_row_xtp_dao2_serial(
        q: np.ndarray,
        dq1: np.ndarray,
        qqu: np.ndarray,
        delp1: np.ndarray,
        pu: np.ndarray,
        cx: np.ndarray,
        xmass: np.ndarray,
        ua: np.ndarray,
        va: np.ndarray,
        jn: int,
        js: int,
        qqv_row_ws: np.ndarray,
        q_ring_ws: np.ndarray,
        dcx_ws: np.ndarray,
        fx_ws: np.ndarray,
        al_ws: np.ndarray,
        ar_ws: np.ndarray,
        a6_ws: np.ndarray,
        south_dao2: np.ndarray,
        north_dao2: np.ndarray,
    ) -> bool:
        nlat, nlon, ntracer = q.shape
        j1p = 2
        j2p = nlat - 3
        jvan = max(1, nlat // 18)
        r13 = 1.0 / 3.0
        r23 = 2.0 / 3.0
        r24 = 1.0 / 24.0
        ring_cap = q_ring_ws.shape[1]

        max_back = 0
        for j in range(j1p, j2p + 1):
            for i in range(nlon):
                jv = int((j + 1.0) - va[j, i]) - 1
                diff = j - jv
                if diff > max_back:
                    max_back = diff
        lag = max_back + 1
        if lag > ring_cap:
            return False

        tid = get_thread_id()
        qqv_row = qqv_row_ws[tid]
        q_ring = q_ring_ws[tid]
        dcx_row = dcx_ws[tid]
        fx_row = fx_ws[tid]
        al_row = al_ws[tid]
        ar_row = ar_ws[tid]
        a6_row = a6_ws[tid]

        for j in range(j1p, j2p + 1):
            for i in range(nlon):
                va_value = va[j, i]
                jv = int((j + 1.0) - va_value) - 1
                jvp1 = jv + 1
                left_valid = jv >= 0 and jv < nlat
                right_valid = jvp1 >= 0 and jvp1 < nlat
                if left_valid and right_valid:
                    for tr in range(ntracer):
                        qqv_row[i, tr] = q[j, i, tr] + 0.5 * (
                            va_value * (q[jv, i, tr] - q[jvp1, i, tr])
                        )
                elif left_valid:
                    for tr in range(ntracer):
                        qqv_row[i, tr] = q[j, i, tr] + 0.5 * (va_value * q[jv, i, tr])
                elif right_valid:
                    for tr in range(ntracer):
                        qqv_row[i, tr] = q[j, i, tr] + 0.5 * (
                            va_value * (0.0 - q[jvp1, i, tr])
                        )
                else:
                    for tr in range(ntracer):
                        qqv_row[i, tr] = q[j, i, tr]

            if j > j1p and j < j2p:
                for i in range(2):
                    im1 = i - 1 if i > 0 else nlon - 1
                    ip1 = i + 1
                    im2 = i - 2 + nlon
                    ip2 = i + 2
                    for tr in range(ntracer):
                        q_im1 = qqv_row[im1, tr]
                        q_i = qqv_row[i, tr]
                        q_ip1 = qqv_row[ip1, tr]
                        tmp = (
                            8.0 * (q_ip1 - q_im1) + qqv_row[im2, tr] - qqv_row[ip2, tr]
                        ) * r24
                        pmax = max(q_im1, q_i, q_ip1) - q_i
                        pmin = q_i - min(q_im1, q_i, q_ip1)
                        bounded = min(abs(tmp), pmin, pmax)
                        dcx_row[i, tr] = bounded if tmp >= 0.0 else -bounded
                for i in range(2, nlon - 2):
                    for tr in range(ntracer):
                        q_im1 = qqv_row[i - 1, tr]
                        q_i = qqv_row[i, tr]
                        q_ip1 = qqv_row[i + 1, tr]
                        tmp = (
                            8.0 * (q_ip1 - q_im1)
                            + qqv_row[i - 2, tr]
                            - qqv_row[i + 2, tr]
                        ) * r24
                        pmax = max(q_im1, q_i, q_ip1) - q_i
                        pmin = q_i - min(q_im1, q_i, q_ip1)
                        bounded = min(abs(tmp), pmin, pmax)
                        dcx_row[i, tr] = bounded if tmp >= 0.0 else -bounded
                for i in range(nlon - 2, nlon):
                    im1 = i - 1
                    ip1 = i + 1 if i < nlon - 1 else 0
                    im2 = i - 2
                    ip2 = i + 2 - nlon
                    for tr in range(ntracer):
                        q_im1 = qqv_row[im1, tr]
                        q_i = qqv_row[i, tr]
                        q_ip1 = qqv_row[ip1, tr]
                        tmp = (
                            8.0 * (q_ip1 - q_im1) + qqv_row[im2, tr] - qqv_row[ip2, tr]
                        ) * r24
                        pmax = max(q_im1, q_i, q_ip1) - q_i
                        pmin = q_i - min(q_im1, q_i, q_ip1)
                        bounded = min(abs(tmp), pmin, pmax)
                        dcx_row[i, tr] = bounded if tmp >= 0.0 else -bounded

            if j > js and j < jn:
                if j == j1p or j == j2p:
                    for i in range(nlon):
                        iu = int((i + 1.0) - cx[j, i]) - 1
                        while iu < 0:
                            iu += nlon
                        while iu >= nlon:
                            iu -= nlon
                        xm = xmass[j, i]
                        for tr in range(ntracer):
                            fx_row[i, tr] = qqv_row[iu, tr] * xm
                elif j <= j1p + jvan or j >= j2p - jvan:
                    for i in range(nlon):
                        c = cx[j, i]
                        iu = int((i + 1.0) - c) - 1
                        while iu < 0:
                            iu += nlon
                        while iu >= nlon:
                            iu -= nlon
                        sign_c = (1.0 if c >= 0.0 else -1.0) - c
                        xm = xmass[j, i]
                        for tr in range(ntracer):
                            fx_row[i, tr] = (
                                qqv_row[iu, tr] + dcx_row[iu, tr] * sign_c
                            ) * xm
                else:
                    al_prev = al_row[0]
                    al_raw_cur = al_row[1]
                    ar_prev = ar_row[0]
                    a6_prev = a6_row[0]
                    last = nlon - 1
                    last_m1 = nlon - 2
                    for tr in range(ntracer):
                        qa_val = qqv_row[last, tr]
                        dc_val = dcx_row[last, tr]
                        al_val = (
                            0.5 * (qqv_row[last_m1, tr] + qa_val)
                            + (dcx_row[last_m1, tr] - dc_val) * r13
                        )
                        ar_val = (
                            0.5 * (qa_val + qqv_row[0, tr])
                            + (dc_val - dcx_row[0, tr]) * r13
                        )
                        al_raw_cur[tr] = ar_val
                        a6_val = 3.0 * (qa_val + qa_val - (al_val + ar_val))
                        da1 = ar_val - al_val
                        da2 = da1 * da1
                        a6da = a6_val * da1
                        lt = a6da < -da2
                        gt = (not lt) and (a6da > da2)
                        a6_lt = 3.0 * (al_val - qa_val)
                        a6_gt = 3.0 * (ar_val - qa_val)
                        a6_nz = a6_lt if lt else (a6_gt if gt else a6_val)
                        ar_nz = (al_val - a6_lt) if lt else ar_val
                        al_nz = (ar_val - a6_gt) if gt else al_val
                        is_zero = dc_val == 0.0
                        al_prev[tr] = qa_val if is_zero else al_nz
                        ar_prev[tr] = qa_val if is_zero else ar_nz
                        a6_prev[tr] = 0.0 if is_zero else a6_nz

                    for i in range(nlon):
                        ip1 = i + 1 if i < nlon - 1 else 0
                        c = cx[j, i]
                        xm = xmass[j, i]
                        if c > 0.0:
                            hc = 0.5 * c
                            c_a6 = 1.0 - r23 * c
                            for tr in range(ntracer):
                                fx_row[i, tr] = (
                                    ar_prev[tr]
                                    + hc * (
                                        al_prev[tr] - ar_prev[tr] + a6_prev[tr] * c_a6
                                    )
                                ) * xm
                                qa_val = qqv_row[i, tr]
                                dc_val = dcx_row[i, tr]
                                al_val = al_raw_cur[tr]
                                ar_val = (
                                    0.5 * (qa_val + qqv_row[ip1, tr])
                                    + (dc_val - dcx_row[ip1, tr]) * r13
                                )
                                al_raw_cur[tr] = ar_val
                                a6_val = 3.0 * (qa_val + qa_val - (al_val + ar_val))
                                da1 = ar_val - al_val
                                da2 = da1 * da1
                                a6da = a6_val * da1
                                lt = a6da < -da2
                                gt = (not lt) and (a6da > da2)
                                a6_lt = 3.0 * (al_val - qa_val)
                                a6_gt = 3.0 * (ar_val - qa_val)
                                a6_nz = a6_lt if lt else (a6_gt if gt else a6_val)
                                ar_nz = (al_val - a6_lt) if lt else ar_val
                                al_nz = (ar_val - a6_gt) if gt else al_val
                                is_zero = dc_val == 0.0
                                al_prev[tr] = qa_val if is_zero else al_nz
                                ar_prev[tr] = qa_val if is_zero else ar_nz
                                a6_prev[tr] = 0.0 if is_zero else a6_nz
                        else:
                            hc = 0.5 * c
                            c_a6 = 1.0 + r23 * c
                            for tr in range(ntracer):
                                qa_val = qqv_row[i, tr]
                                dc_val = dcx_row[i, tr]
                                al_val = al_raw_cur[tr]
                                ar_val = (
                                    0.5 * (qa_val + qqv_row[ip1, tr])
                                    + (dc_val - dcx_row[ip1, tr]) * r13
                                )
                                al_raw_cur[tr] = ar_val
                                a6_val = 3.0 * (qa_val + qa_val - (al_val + ar_val))
                                da1 = ar_val - al_val
                                da2 = da1 * da1
                                a6da = a6_val * da1
                                lt = a6da < -da2
                                gt = (not lt) and (a6da > da2)
                                a6_lt = 3.0 * (al_val - qa_val)
                                a6_gt = 3.0 * (ar_val - qa_val)
                                a6_nz = a6_lt if lt else (a6_gt if gt else a6_val)
                                ar_nz = (al_val - a6_lt) if lt else ar_val
                                al_nz = (ar_val - a6_gt) if gt else al_val
                                is_zero = dc_val == 0.0
                                al_lim = qa_val if is_zero else al_nz
                                ar_lim = qa_val if is_zero else ar_nz
                                a6_lim = 0.0 if is_zero else a6_nz
                                fx_row[i, tr] = (
                                    al_lim - hc * (ar_lim - al_lim + a6_lim * c_a6)
                                ) * xm
                                al_prev[tr] = al_lim
                                ar_prev[tr] = ar_lim
                                a6_prev[tr] = a6_lim
            else:
                for i in range(nlon):
                    ic = int(cx[j, i])
                    isav = i - ic
                    iu_mod = int((i + 1.0) - cx[j, i]) - 1
                    while iu_mod < 0:
                        iu_mod += nlon
                    while iu_mod >= nlon:
                        iu_mod -= nlon
                    rc = cx[j, i] - float(ic)
                    sign_value = 1.0 if rc >= 0.0 else -1.0
                    if j == j1p or j == j2p:
                        if cx[j, i] > 1.0:
                            for tr in range(ntracer):
                                val = rc * qqv_row[iu_mod, tr]
                                for ix in range(isav, i):
                                    val += qqv_row[ix % nlon, tr]
                                fx_row[i, tr] = pu[j, i] * val
                        elif cx[j, i] < -1.0:
                            for tr in range(ntracer):
                                val = rc * qqv_row[iu_mod, tr]
                                for ix in range(i, isav):
                                    val -= qqv_row[ix % nlon, tr]
                                fx_row[i, tr] = pu[j, i] * val
                        else:
                            for tr in range(ntracer):
                                fx_row[i, tr] = pu[j, i] * (rc * qqv_row[iu_mod, tr])
                    else:
                        if cx[j, i] > 1.0:
                            for tr in range(ntracer):
                                val = rc * (
                                    qqv_row[iu_mod, tr]
                                    + dcx_row[iu_mod, tr] * (sign_value - rc)
                                )
                                for ix in range(isav, i):
                                    val += qqv_row[ix % nlon, tr]
                                fx_row[i, tr] = pu[j, i] * val
                        elif cx[j, i] < -1.0:
                            for tr in range(ntracer):
                                val = rc * (
                                    qqv_row[iu_mod, tr]
                                    + dcx_row[iu_mod, tr] * (sign_value - rc)
                                )
                                for ix in range(i, isav):
                                    val -= qqv_row[ix % nlon, tr]
                                fx_row[i, tr] = pu[j, i] * val
                        else:
                            for tr in range(ntracer):
                                fx_row[i, tr] = pu[j, i] * (
                                    rc
                                    * (
                                        qqv_row[iu_mod, tr]
                                        + dcx_row[iu_mod, tr] * (sign_value - rc)
                                    )
                                )

            slot = (j - j1p) % lag
            for i in range(nlon):
                mass = delp1[j, i]
                ip_fx = i + 1 if i < nlon - 1 else 0

                iu0 = int(np.rint(ua[j, i]))
                ru = float(iu0) - ua[j, i]
                iu_mod = i - iu0
                while iu_mod < 0:
                    iu_mod += nlon
                while iu_mod >= nlon:
                    iu_mod -= nlon
                im1 = iu_mod - 1 if iu_mod > 0 else nlon - 1
                ip1 = iu_mod + 1 if iu_mod < nlon - 1 else 0

                jv0 = int(np.rint(va[j, i]))
                rv = float(jv0) - va[j, i]
                jv = j - jv0
                jm1 = jv - 1
                jp1 = jv + 1
                if jm1 >= 0 and jp1 < nlat:
                    for tr in range(ntracer):
                        q_orig = q[j, i, tr]
                        dq1[j, i, tr] = q_orig * mass + (
                            fx_row[i, tr] - fx_row[ip_fx, tr]
                        )

                        q_i = qqv_row[iu_mod, tr]
                        q_ip1 = qqv_row[ip1, tr]
                        q_im1 = qqv_row[im1, tr]
                        a1x = 0.5 * (q_ip1 + q_im1) - q_i
                        b1x = 0.5 * (q_ip1 - q_im1)
                        c1x = q_i - qqv_row[i, tr]
                        val = q_orig + (ru * (a1x * ru + b1x) + c1x)

                        q_j = qqu[jv, i, tr]
                        q_jp1 = qqu[jp1, i, tr]
                        q_jm1 = qqu[jm1, i, tr]
                        a1y = 0.5 * (q_jp1 + q_jm1) - q_j
                        b1y = 0.5 * (q_jp1 - q_jm1)
                        c1y = q_j - qqu[j, i, tr]
                        q_ring[slot, i, tr] = val + (rv * (a1y * rv + b1y) + c1y)
                else:
                    q_j_valid = jv >= 0 and jv < nlat
                    q_jm1_valid = jm1 >= 0 and jm1 < nlat
                    q_jp1_valid = jp1 >= 0 and jp1 < nlat
                    for tr in range(ntracer):
                        q_orig = q[j, i, tr]
                        dq1[j, i, tr] = q_orig * mass + (
                            fx_row[i, tr] - fx_row[ip_fx, tr]
                        )

                        q_i = qqv_row[iu_mod, tr]
                        q_ip1 = qqv_row[ip1, tr]
                        q_im1 = qqv_row[im1, tr]
                        a1x = 0.5 * (q_ip1 + q_im1) - q_i
                        b1x = 0.5 * (q_ip1 - q_im1)
                        c1x = q_i - qqv_row[i, tr]
                        val = q_orig + (ru * (a1x * ru + b1x) + c1x)

                        q_j = qqu[jv, i, tr] if q_j_valid else 0.0
                        q_jp1 = qqu[jp1, i, tr] if q_jp1_valid else 0.0
                        q_jm1 = qqu[jm1, i, tr] if q_jm1_valid else 0.0
                        a1y = 0.5 * (q_jp1 + q_jm1) - q_j
                        b1y = 0.5 * (q_jp1 - q_jm1)
                        c1y = q_j - qqu[j, i, tr]
                        q_ring[slot, i, tr] = val + (rv * (a1y * rv + b1y) + c1y)

            if j - j1p >= lag - 1:
                j_flush = j - (lag - 1)
                fslot = (j_flush - j1p) % lag
                for i in range(nlon):
                    for tr in range(ntracer):
                        q[j_flush, i, tr] = q_ring[fslot, i, tr]

        start_rem = j2p - (lag - 2)
        if start_rem < j1p:
            start_rem = j1p
        for j_flush in range(start_rem, j2p + 1):
            fslot = (j_flush - j1p) % lag
            for i in range(nlon):
                for tr in range(ntracer):
                    q[j_flush, i, tr] = q_ring[fslot, i, tr]

        for i in range(nlon):
            j = 1
            jv0 = int(np.rint(va[j, i]))
            rv = float(jv0) - va[j, i]
            jv = j - jv0
            jm1 = jv - 1
            jp1 = jv + 1
            for tr in range(ntracer):
                q_j = qqu[jv, i, tr] if jv >= 0 and jv < nlat else 0.0
                q_jp1 = qqu[jp1, i, tr] if jp1 >= 0 and jp1 < nlat else 0.0
                q_jm1 = qqu[jm1, i, tr] if jm1 >= 0 and jm1 < nlat else 0.0
                a1 = 0.5 * (q_jp1 + q_jm1) - q_j
                b1 = 0.5 * (q_jp1 - q_jm1)
                c1 = q_j - qqu[j, i, tr]
                south_dao2[i, tr] = rv * (a1 * rv + b1) + c1

            j = nlat - 2
            jv0 = int(np.rint(va[j, i]))
            rv = float(jv0) - va[j, i]
            jv = j - jv0
            jm1 = jv - 1
            jp1 = jv + 1
            for tr in range(ntracer):
                q_j = qqu[jv, i, tr] if jv >= 0 and jv < nlat else 0.0
                q_jp1 = qqu[jp1, i, tr] if jp1 >= 0 and jp1 < nlat else 0.0
                q_jm1 = qqu[jm1, i, tr] if jm1 >= 0 and jm1 < nlat else 0.0
                a1 = 0.5 * (q_jp1 + q_jm1) - q_j
                b1 = 0.5 * (q_jp1 - q_jm1)
                c1 = q_j - qqu[j, i, tr]
                north_dao2[i, tr] = rv * (a1 * rv + b1) + c1

        for tr in range(ntracer):
            south = 0.0
            north = 0.0
            for i in range(nlon):
                south += south_dao2[i, tr]
                north += north_dao2[i, tr]
            south /= float(nlon)
            north /= float(nlon)
            for i in range(nlon):
                q[0, i, tr] += south
                q[1, i, tr] += south
                q[nlat - 2, i, tr] += north
                q[nlat - 1, i, tr] += north
        return True

    @njit(nogil=True)
    def _advect_one_block_horiz_fast_serial(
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
        qqv_row_ws: np.ndarray,
        q_ring_ws: np.ndarray,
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
        for level in range(q.shape[0]):
            _average_const_poles_serial(q[level], delp1[level], area_1d)
            _calc_qqu_only_serial(
                q[level],
                dq1[level],
                delp1[level],
                ua[level],
                int(jn[level]),
                int(js[level]),
                qqu,
            )
            fused_ok = _fused_qqv_row_xtp_dao2_serial(
                q[level],
                dq1[level],
                qqu,
                delp1[level],
                pu[level],
                cx[level],
                xmass[level],
                ua[level],
                va[level],
                int(jn[level]),
                int(js[level]),
                qqv_row_ws,
                q_ring_ws,
                dcx,
                fx,
                al_x,
                ar_x,
                a6_x,
                south_dao2_y,
                north_dao2_y,
            )
            if not fused_ok:
                _init_dq_mass_serial(q[level], dq1[level], delp1[level])
                _calc_cross_terms_serial(
                    q[level],
                    ua[level],
                    va[level],
                    int(jn[level]),
                    int(js[level]),
                    qqu,
                    qqv,
                )
                _xyadv_dao2_apply_serial(
                    q[level],
                    qqu,
                    qqv,
                    ua[level],
                    va[level],
                    south_dao2_y,
                    north_dao2_y,
                )
                _xtp_serial(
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
            _ytp_streaming_serial(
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

    @njit(nogil=True)
    def _advect_one_block_fast_serial(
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
        qqv_row_ws: np.ndarray,
        q_ring_ws: np.ndarray,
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
        _advect_one_block_horiz_fast_serial(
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
            qqv_row_ws,
            q_ring_ws,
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
        _fzppm_tiled_serial(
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
            _qck_finalize_columns_serial(dq1, delp2, False, True)

else:
    _load_tpcore_blocks_parallel = None
    _reblock_blocks_parallel = None
    _advect_one_block_serial = None
    _advect_one_block_fast_serial = None
    _advect_one_block_fast_spatial = None
    _advect_one_block_horiz_fast_serial = None
    _advect_one_block_horiz_fast_spatial = None


@wraps(_reference.run_tpcore_one_step)
def run_tpcore_one_step(*args, **kwargs):
    """Run TPCORE through the reference or compiled operator implementation."""

    if _numba_tpcore_enabled():
        kwargs["_compiled_impl"] = nb._advect_tracers_fused_numba
    return _reference.run_tpcore_one_step(*args, **kwargs)


@wraps(_reference.run_tpcore_one_step_with_setup)
def run_tpcore_one_step_with_setup(*args, **kwargs):
    """Run a prepared TPCORE step through the selected implementation."""

    if _numba_tpcore_enabled():
        kwargs["_compiled_impl"] = nb._advect_tracers_fused_numba
    return _reference.run_tpcore_one_step_with_setup(*args, **kwargs)


def _run_tpcore_borrowed_with_setup(*args, **kwargs):
    """Return finalized concentration borrowed from the compiled workspace."""

    _require_compiled_tpcore()
    kwargs["_compiled_impl"] = nb._advect_tracers_fused_numba
    return _reference._run_tpcore_borrowed_with_setup(*args, **kwargs)


def _run_tpcore_borrowed_mass_with_setup(*args, **kwargs):
    """Return deferred tracer mass borrowed from the compiled workspace."""

    _require_compiled_tpcore()
    kwargs["_compiled_impl"] = nb._advect_tracers_fused_numba
    return _reference._run_tpcore_borrowed_mass_with_setup(*args, **kwargs)


def _run_tpcore_consuming_mass_with_setup(*args, **kwargs):
    """Consume input and return deferred mass borrowed from compiled workspace."""

    _require_compiled_tpcore()
    kwargs["_compiled_impl"] = nb._advect_tracers_fused_numba
    return _reference._run_tpcore_consuming_mass_with_setup(*args, **kwargs)


def _require_compiled_tpcore() -> None:
    if not _numba_tpcore_enabled():
        raise RuntimeError("borrowed TPCORE storage requires the compiled path")
