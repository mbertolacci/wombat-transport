from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from datetime import timezone
import json
import logging
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from wombat_transport.constants import AIRMW_G_PER_MOL
from wombat_transport.emissions import EmissionsOperator, SurfaceEmissions
from wombat_transport.fields import TracerField
from wombat_transport.grid import load_transport_grid
from wombat_transport.history_accumulation import accumulate_history_sums
from wombat_transport.io import initialize_tracers
from wombat_transport.obsoperator import ObsOperatorManager
from wombat_transport.output import HistoryOutputManager
from wombat_transport.run_config import (
    RunConfig,
    emissions_timestep_s,
    meteorology_chunk_multiple,
    meteorology_initial_time_index,
    meteorology_root,
    simulation_end,
    simulation_start,
    transport_timestep_s,
)
from wombat_transport.species import load_species_database
from wombat_transport.snapshot import CompletedStepSnapshot
from wombat_transport.transport import (
    build_tpcore_static_terms,
    dry_air_mass_from_pressure,
    dry_pressure_thickness_from_surface_hpa,
    TransportForcingProvider,
    TransportExecutor,
    run_transport_one_step,
    run_transport_step_with_executor,
)
from wombat_transport.transport.numba_control import (
    configure_numba_threads,
    numba_available_and_enabled,
    warn_if_numba_disabled,
)

logger = logging.getLogger(__name__)
RUN_METADATA_NAME = "wombat_run_metadata.json"


@dataclass(frozen=True)
class EmissionsStep:
    timestamp: datetime


@dataclass(frozen=True)
class _CudaHostStep:
    timestamp: datetime
    forcing_selection: Any
    emissions: SurfaceEmissions | None
    emission_midpoint: datetime | None


@dataclass(frozen=True)
class TracerSimulationResult:
    state: TracerField
    emissions_processed: tuple[EmissionsStep, ...]
    emitted_mass_by_tracer: np.ndarray
    transport_steps: int
    emissions_steps: int
    transport_dt_s: float
    emissions_dt_s: float
    final_delp_dry_hpa: np.ndarray | None

    @property
    def total_emitted_mass(self) -> float:
        return float(np.sum(self.emitted_mass_by_tracer))

    @property
    def transport_operators(self) -> tuple[str, str, str]:
        return ("tpcore", "vdiff", "convection")


def run_tracer_simulation(config: RunConfig, *, max_steps: int | None = None) -> TracerSimulationResult:
    with ExitStack() as resources:
        return _run_tracer_simulation(config, max_steps=max_steps, resources=resources)


def _run_tracer_simulation(
    config: RunConfig,
    *,
    max_steps: int | None,
    resources: ExitStack,
) -> TracerSimulationResult:
    logger.info("simulation_start name=%s max_steps=%s", config.name, max_steps)
    execution_backend = _execution_backend()
    if execution_backend == "cpu":
        warn_if_numba_disabled(logger)
    _write_run_metadata(config, execution_backend=execution_backend)
    species = load_species_database(config.species_database)
    logger.debug("loaded_species count=%d", len(species))
    initial_state = initialize_tracers(
        config.initial_restart,
        config.species_database,
        template_path=config.grid_template,
    )
    parallel_strategy = _transport_executor()
    numba_transport = numba_available_and_enabled()
    if (
        execution_backend == "cpu"
        and parallel_strategy == "blocks"
        and not numba_transport
    ):
        raise ValueError(
            "WOMBAT_TRANSPORT_EXECUTOR=blocks requires WOMBAT_NUMBA to be enabled"
        )
    cpu_workers = (
        configure_numba_threads(available=numba_transport)
        if execution_backend == "cpu" and numba_transport
        else 1
    )
    block_width = (
        _cuda_block_width(
            initial_state.tracer_count,
            warp_size=_default_cuda_warp_size(),
        )
        if execution_backend == "cuda"
        else _transport_block_width(
            parallel_strategy,
            initial_state.tracer_count,
            workers=cpu_workers,
        )
    )
    state = initial_state.reblock(block_width)
    use_unified_numba = numba_transport and execution_backend == "cpu"
    transport_executor = (
        TransportExecutor.create(state)
        if use_unified_numba
        else None
    )
    surface_flux_to_vmr_factor = _surface_flux_to_vmr_factor(state, species)
    logger.debug(
        "initialized_tracers shape=%s blocks=%d width=%d executor=%s",
        state.shape,
        state.block_count,
        state.block_width,
        parallel_strategy,
    )
    grid = load_transport_grid(config.grid_template)
    cuda_executor = None
    tpcore_static_terms = build_tpcore_static_terms(
        area_m2=grid.area_m2,
        hyai_hpa=grid.hyai_hpa,
        hybi=grid.hybi,
        lat_deg=grid.lat_deg,
    )
    met_root = meteorology_root(config)
    start = simulation_start(config)
    end = simulation_end(config)
    transport_dt_s = float(transport_timestep_s(config))
    emissions_dt_s = float(emissions_timestep_s(config))
    _validate_timestep_schedule(transport_dt_s, emissions_dt_s)
    current = start

    configured_emissions = _load_emissions_operator(config, species, grid)
    logger.debug("loaded_emissions_operator")
    output_manager = HistoryOutputManager.from_run_config(
        config,
        transport_dt_s=transport_dt_s,
    )
    if output_manager is not None:
        resources.callback(_close_output_manager, output_manager)
    logger.debug("output_manager enabled=%s", output_manager is not None)
    obsoperator_manager = ObsOperatorManager.from_run_config(
        config,
        tracer_names=state.names,
        grid=grid,
        transport_dt_s=transport_dt_s,
    )
    if obsoperator_manager is not None:
        resources.callback(_close_obsoperator_manager, obsoperator_manager, lambda: current)
    logger.debug("obsoperator_manager enabled=%s", obsoperator_manager is not None)

    forcing_provider = TransportForcingProvider(
        met_root,
        start,
        grid,
        initial_met_time_index=meteorology_initial_time_index(config),
        chunk_multiple=meteorology_chunk_multiple(config),
    )
    first_forcing = _load_simulation_forcing(
        forcing_provider,
        start,
        transport_dt_s=transport_dt_s,
    )
    dry_air_mass = _initial_dry_air_mass(config, first_forcing, grid)
    if execution_backend == "cuda":
        from wombat_transport.cuda.executor import CudaRunExecutor

        cuda_executor = CudaRunExecutor(
            state,
            dtype=_cuda_dtype(),
            device_id=_cuda_device(),
            grid=grid,
            tpcore_static_terms=tpcore_static_terms,
            initial_dry_surface_pressure_hpa=(
                first_forcing.dry_surface_pressure_start_hpa
            ),
        )
        state = cuda_executor.state
        logger.info(
            "cuda_initialized device=%s dtype=%s block_width=%d",
            cuda_executor.runtime.device_info.name,
            cuda_executor.dtype.name,
            state.block_width,
        )
        if output_manager is not None:
            output_manager.use_cuda(cuda_executor.runtime)
        if obsoperator_manager is not None:
            obsoperator_manager.use_cuda(
                cuda_executor.runtime,
                dtype=cuda_executor.dtype,
            )
    emitted_mass_by_tracer = np.zeros(len(species), dtype=np.float64)
    emissions_processed: list[EmissionsStep] = []
    final_delp_dry_hpa = None
    transport_steps = 0
    emissions_steps = 0
    active_emissions: SurfaceEmissions | None = None
    cuda_host_step: _CudaHostStep | None = None
    cuda_batch_steps = 0

    while current < end:
        if max_steps is not None and transport_steps >= max_steps:
            logger.info("max_steps_stop steps=%d time=%s", transport_steps, current.isoformat())
            break

        logger.info("transport_timestep step=%d time=%s", transport_steps + 1, current.isoformat())
        logger.debug("loading_forcing step=%d time=%s", transport_steps + 1, current.isoformat())
        if execution_backend == "cuda":
            if cuda_host_step is None:
                cuda_host_step = _prepare_cuda_host_step(
                    forcing_provider,
                    configured_emissions,
                    current=current,
                    start=start,
                    transport_dt_s=transport_dt_s,
                    emissions_dt_s=emissions_dt_s,
                )
            if cuda_host_step.timestamp != current:
                raise AssertionError("prefetched CUDA host step is out of sequence")
            forcing = None
            forcing_selection = cuda_host_step.forcing_selection
        else:
            forcing = _load_simulation_forcing(
                forcing_provider,
                current,
                transport_dt_s=transport_dt_s,
            )
            forcing_selection = None
        elapsed_s = int(round((current - start).total_seconds()))
        emissions = None
        if execution_backend == "cuda":
            assert cuda_host_step is not None
            emission_midpoint = cuda_host_step.emission_midpoint
            emissions = cuda_host_step.emissions
        elif _is_time_for_emissions(
            elapsed_s,
            transport_dt_s,
            emissions_dt_s,
        ):
            emission_midpoint, emissions = _evaluate_surface_emissions(
                configured_emissions,
                current=current,
                emissions_dt_s=emissions_dt_s,
            )
        else:
            emission_midpoint = None
        if emission_midpoint is not None:
            assert emissions is not None
            emitted_mass_by_tracer += emitted_mass_by_tracer_for_step(
                emissions,
                emissions_dt_s,
            )
            active_emissions = emissions
            emissions_processed.append(
                EmissionsStep(timestamp=emission_midpoint)
            )
            emissions_steps += 1
            logger.debug(
                "refreshed_emissions step=%d emissions_steps=%d",
                transport_steps + 1,
                emissions_steps,
            )

        logger.debug("running_transport step=%d", transport_steps + 1)
        step_end = current + timedelta(seconds=transport_dt_s)
        transport_kwargs = dict(
            dt_s=transport_dt_s,
            active_emissions=active_emissions,
            surface_flux_to_vmr_factor=surface_flux_to_vmr_factor,
            dry_air_mass_kg=dry_air_mass,
            tpcore_static_terms=tpcore_static_terms,
            validate_tpcore_branches=(
                elapsed_s == 0 or elapsed_s % 10800 < int(round(transport_dt_s))
            ),
        )
        if execution_backend == "cuda":
            assert cuda_executor is not None
            assert forcing_selection is not None
            transport_result = cuda_executor.apply_resident(
                forcing_selection,
                dt_s=transport_dt_s,
                active_emissions=active_emissions,
                surface_flux_to_vmr_factor=surface_flux_to_vmr_factor,
            )
        elif transport_executor is None:
            assert forcing is not None
            transport_result = run_transport_one_step(
                state, forcing, grid, consume_input=True, **transport_kwargs
            )
        else:
            assert forcing is not None
            transport_result = run_transport_step_with_executor(
                state,
                forcing,
                grid,
                transport_executor,
                execution=parallel_strategy,
                **transport_kwargs,
            )
        state = transport_result.state
        dry_air_mass = transport_result.dry_air_mass_kg
        final_delp_dry_hpa = transport_result.delp_dry_hpa
        snapshot: CompletedStepSnapshot | None = None
        if output_manager is not None or obsoperator_manager is not None:
            snapshot_forcing = (
                cuda_executor.snapshot_forcing(first_forcing)
                if execution_backend == "cuda"
                else replace(
                    forcing,
                    specific_humidity_kg_kg=(
                        transport_result.specific_humidity_kg_kg
                    ),
                )
            )
            snapshot = CompletedStepSnapshot(
                timestamp=step_end,
                state=state,
                delp_dry_hpa=transport_result.delp_dry_hpa,
                forcing=snapshot_forcing,
            )
        if execution_backend == "cuda":
            assert cuda_executor is not None
            if obsoperator_manager is not None:
                assert snapshot is not None
                if snapshot.timestamp != step_end:
                    raise AssertionError(
                        "ObsOperator must sample the completed "
                        "transport-step snapshot"
                    )
                logger.debug(
                    "sampling_obsoperator step=%d time_index=%d",
                    transport_steps + 1,
                    transport_steps,
                )
                obsoperator_manager.launch_cuda_sample(
                    step_start=current,
                    time_index=transport_steps,
                    snapshot=snapshot,
                )
            if output_manager is not None and snapshot is not None:
                logger.debug(
                    "recording_outputs step=%d timestamp=%s",
                    transport_steps + 1,
                    step_end.isoformat(),
                )
                output_sums = output_manager.prepare_step(step_end, state)
                if output_sums is not None:
                    from wombat_transport.cuda.history import (
                        accumulate_history_sums as accumulate_cuda_history_sums,
                    )

                    accumulate_cuda_history_sums(
                        output_sums,
                        state.block_data[0],
                    )
            next_cuda_host_step = None
            output_step_detached = False
            try:
                if step_end < end and (
                    max_steps is None or transport_steps + 1 < max_steps
                ):
                    next_cuda_host_step = _prepare_cuda_host_step(
                        forcing_provider,
                        configured_emissions,
                        current=step_end,
                        start=start,
                        transport_dt_s=transport_dt_s,
                        emissions_dt_s=emissions_dt_s,
                    )
            finally:
                cuda_batch_steps += 1
                cuda_batch_boundary = _cuda_batch_requires_completion(
                    current_step=cuda_host_step,
                    next_step=next_cuda_host_step,
                    active_emissions=active_emissions,
                    step_end=step_end,
                    output_manager=output_manager,
                    obsoperator_manager=obsoperator_manager,
                )
                if cuda_batch_boundary:
                    logger.debug(
                        "completing_cuda_batch steps=%d timestamp=%s",
                        cuda_batch_steps,
                        step_end.isoformat(),
                    )
                    _write_detached_cuda_outputs(
                        output_manager,
                        obsoperator_manager,
                    )
                    cuda_executor.runtime.synchronize()
                    if (
                        obsoperator_manager is not None
                        and obsoperator_manager.has_pending_cuda_samples
                    ):
                        obsoperator_manager.detach_cuda_samples()
                    if output_manager is not None and snapshot is not None:
                        output_manager.detach_cuda_step(snapshot)
                        output_step_detached = True
                    if next_cuda_host_step is None:
                        _write_detached_cuda_outputs(
                            output_manager,
                            obsoperator_manager,
                        )
                    cuda_batch_steps = 0
                transport_steps += 1
                logger.debug(
                    "completed_transport step=%d",
                    transport_steps,
                )
                if (
                    output_manager is not None
                    and snapshot is not None
                    and not output_step_detached
                ):
                    output_manager.complete_step(snapshot)
                current = step_end
            cuda_host_step = next_cuda_host_step
            continue
        if obsoperator_manager is not None:
            assert snapshot is not None
            if snapshot.timestamp != step_end:
                raise AssertionError("ObsOperator must sample the completed transport-step snapshot")
            logger.debug("sampling_obsoperator step=%d time_index=%d", transport_steps + 1, transport_steps)
            obsoperator_manager.sample(step_start=current, time_index=transport_steps, snapshot=snapshot)
        transport_steps += 1
        logger.debug("completed_transport step=%d", transport_steps)
        if output_manager is not None and snapshot is not None:
            logger.debug("recording_outputs step=%d timestamp=%s", transport_steps, step_end.isoformat())
            output_sums = output_manager.prepare_step(step_end, state)
            if output_sums is not None:
                accumulate_history_sums(output_sums, state.block_data[0])
            output_manager.complete_step(snapshot)
        current = step_end

    logger.info(
        "simulation_complete transport_steps=%d emissions_steps=%d total_emitted_mass_kg=%.8e",
        transport_steps,
        emissions_steps,
        float(np.sum(emitted_mass_by_tracer)),
    )
    final_state = (
        cuda_executor.to_host_state()
        if cuda_executor is not None
        else state
    )
    if cuda_executor is not None:
        if final_delp_dry_hpa is not None and cuda_executor.runtime.is_device_array(
            final_delp_dry_hpa
        ):
            final_delp_dry_hpa = cuda_executor.runtime.to_host(
                final_delp_dry_hpa
            )
        transfers = cuda_executor.runtime.transfer_stats
        logger.info(
            "cuda_transfers_before_close h2d_count=%d h2d_bytes=%d d2h_count=%d "
            "d2h_bytes=%d synchronizations=%d",
            transfers.host_to_device_count,
            transfers.host_to_device_bytes,
            transfers.device_to_host_count,
            transfers.device_to_host_bytes,
            transfers.explicit_synchronizations,
        )
    return TracerSimulationResult(
        state=final_state,
        emissions_processed=tuple(emissions_processed),
        emitted_mass_by_tracer=emitted_mass_by_tracer,
        transport_steps=transport_steps,
        emissions_steps=emissions_steps,
        transport_dt_s=transport_dt_s,
        emissions_dt_s=emissions_dt_s,
        final_delp_dry_hpa=final_delp_dry_hpa,
    )


def _close_output_manager(manager: HistoryOutputManager) -> None:
    logger.debug("closing_outputs")
    manager.close()


def _close_obsoperator_manager(
    manager: ObsOperatorManager,
    boundary_time: Callable[[], datetime],
) -> None:
    logger.debug("closing_obsoperator")
    manager.close(boundary_time=boundary_time())


def _write_detached_cuda_outputs(
    output_manager: HistoryOutputManager | None,
    obsoperator_manager: ObsOperatorManager | None,
) -> None:
    """Drain the previous host-output slot while the next batch is queued."""

    if obsoperator_manager is not None:
        obsoperator_manager.write_detached_cuda_outputs()
    if output_manager is not None:
        output_manager.write_detached_cuda_outputs()


def _write_run_metadata(
    config: RunConfig,
    *,
    execution_backend: str,
) -> None:
    execution: dict[str, Any] = {
        "backend": execution_backend,
        "transport_executor": _transport_executor(),
    }
    if execution_backend == "cuda":
        execution.update(
            {
                "device_id": _cuda_device(),
                "dtype": _cuda_dtype().name,
                "numerical_mode": "strict",
            }
        )
    metadata = {
        "schema_version": 1,
        "kind": "wombat-run",
        "run_name": config.name,
        "run_directory": str(config.root),
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_provenance(config.root),
        "execution": execution,
    }
    path = config.root / RUN_METADATA_NAME
    try:
        path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as exc:
        logger.warning("failed_to_write_run_metadata path=%s error=%s", path, exc)


def _git_provenance(path: Path) -> dict[str, Any]:
    root = _git_output(path, "rev-parse", "--show-toplevel")
    if root is None:
        fallback = Path(__file__).resolve().parents[2]
        root = _git_output(fallback, "rev-parse", "--show-toplevel")
    if root is None:
        return {"available": False}
    commit = _git_output(Path(root), "rev-parse", "HEAD")
    tracked_dirty = _git_returncode(Path(root), "diff-index", "--quiet", "HEAD", "--") == 1
    untracked_output = _git_output(Path(root), "ls-files", "--others", "--exclude-standard")
    untracked_present = bool(untracked_output)
    return {
        "available": True,
        "root": root,
        "commit": commit,
        "dirty": bool(tracked_dirty or untracked_present),
        "tracked_dirty": bool(tracked_dirty),
        "untracked_present": untracked_present,
    }


def _git_output(path: Path, *args: str) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(path), *args],
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _git_returncode(path: Path, *args: str) -> int:
    completed = subprocess.run(
        ["git", "-C", str(path), *args],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return completed.returncode


def _load_emissions_operator(config: RunConfig, species, grid) -> EmissionsOperator:
    if isinstance(config.emissions, str):
        return EmissionsOperator.from_yaml(config.emissions, root=config.root, species=species, grid=grid)
    if isinstance(config.emissions, dict):
        raw: dict[str, Any] = dict(config.emissions)
        return EmissionsOperator.from_mapping(raw, root=config.root, species=species, grid=grid)
    raise TypeError("emissions must be a path string or an inline emissions mapping")


def _surface_flux_to_vmr_factor(state: TracerField, species) -> np.ndarray:
    species_by_name = {item.name: item for item in species}
    factors = []
    for name in state.names:
        if name not in species_by_name:
            raise ValueError(f"tracer {name!r} is missing from the species database")
        factors.append(AIRMW_G_PER_MOL / species_by_name[name].molecular_weight_g)
    return np.asarray(factors, dtype=np.float64)


def _transport_executor() -> str:
    value = os.environ.get("WOMBAT_TRANSPORT_EXECUTOR", "spatial").strip().lower()
    if value not in {"spatial", "blocks"}:
        raise ValueError("WOMBAT_TRANSPORT_EXECUTOR must be 'spatial' or 'blocks'")
    return value


def _execution_backend() -> str:
    value = os.environ.get("WOMBAT_BACKEND", "cpu").strip().lower()
    if value not in {"cpu", "cuda"}:
        raise ValueError("WOMBAT_BACKEND must be 'cpu' or 'cuda'")
    return value


def _cuda_dtype() -> np.dtype:
    value = os.environ.get("WOMBAT_CUDA_DTYPE", "float64").strip().lower()
    if value not in {"float32", "float64"}:
        raise ValueError("WOMBAT_CUDA_DTYPE must be 'float32' or 'float64'")
    return np.dtype(value)


def _cuda_device() -> int:
    value = os.environ.get("WOMBAT_CUDA_DEVICE", "0").strip()
    try:
        device = int(value)
    except ValueError as exc:
        raise ValueError("WOMBAT_CUDA_DEVICE must be a nonnegative integer") from exc
    if device < 0:
        raise ValueError("WOMBAT_CUDA_DEVICE must be a nonnegative integer")
    return device


def _default_cuda_warp_size() -> int:
    try:
        from wombat_transport.cuda.runtime import is_hip_backend, require_cupy

        return 64 if is_hip_backend(require_cupy()) else 32
    except Exception:
        return 32


def _cuda_block_width(tracer_count: int, *, warp_size: int = 32) -> int:
    configured = os.environ.get("WOMBAT_TRANSPORT_BLOCK_WIDTH")
    if configured is None or not configured.strip():
        return min(warp_size, tracer_count)
    return _transport_block_width("blocks", tracer_count)


def _cpu_has_avx512() -> bool:
    try:
        from llvmlite import binding as llvm

        return bool(llvm.get_host_cpu_features().get("avx512f", False))
    except Exception:
        return False


def _select_cpu_block_width(
    tracer_count: int,
    workers: int,
    *,
    avx512: bool = False,
) -> int:
    if tracer_count <= 8:
        return 8
    candidates = (8, 12, 16, 32) if avx512 else (8, 12, 16)
    best_bw = 8
    best_work = -1
    for bw in candidates:
        if bw > tracer_count and bw > 8:
            continue
        nblocks = (tracer_count + bw - 1) // bw
        waves = (nblocks + workers - 1) // workers
        work = waves * bw
        if best_work < 0 or work < best_work or (work == best_work and bw > best_bw):
            best_work = work
            best_bw = bw
    return best_bw


def _transport_block_width(
    executor: str,
    tracer_count: int,
    *,
    workers: int | None = None,
    avx512: bool | None = None,
) -> int:
    configured = os.environ.get("WOMBAT_TRANSPORT_BLOCK_WIDTH")
    if configured is None or not configured.strip():
        if executor == "spatial":
            return tracer_count
        if workers is None:
            return 8
        use_avx512 = _cpu_has_avx512() if avx512 is None else bool(avx512)
        return _select_cpu_block_width(tracer_count, max(1, workers), avx512=use_avx512)
    try:
        width = int(configured)
    except ValueError as exc:
        raise ValueError("WOMBAT_TRANSPORT_BLOCK_WIDTH must be a positive integer") from exc
    if width < 1:
        raise ValueError("WOMBAT_TRANSPORT_BLOCK_WIDTH must be a positive integer")
    return width


def _initial_dry_air_mass(config: RunConfig, forcing, grid) -> np.ndarray:
    delp = dry_pressure_thickness_from_surface_hpa(
        forcing.dry_surface_pressure_start_hpa,
        grid.hyai_hpa,
        grid.hybi,
    )
    return dry_air_mass_from_pressure(delp, grid.area_m2)


def has_invalid_emissions(emissions: TracerField | SurfaceEmissions) -> bool:
    """Return true when an emissions field contains fill values as data."""

    data = emissions.data if isinstance(emissions, SurfaceEmissions) else emissions.to_canonical()
    return bool(np.any(~np.isfinite(data)) or np.any(np.abs(data) > 1.0e20))


def emitted_mass_by_tracer_for_step(emissions: TracerField | SurfaceEmissions, dt_s: float) -> np.ndarray:
    area = emissions.coords["AREA"]
    data = emissions.data if isinstance(emissions, SurfaceEmissions) else emissions.to_canonical()
    if data.ndim == 3:
        area_3d = area[:, :, np.newaxis]
        return np.sum(data * float(dt_s) * area_3d, axis=(0, 1))
    area_5d = area[np.newaxis, np.newaxis, :, :, np.newaxis]
    return np.sum(data * float(dt_s) * area_5d, axis=(0, 1, 2, 3))


def _validate_timestep_schedule(transport_dt_s: float, emissions_dt_s: float) -> None:
    transport = int(round(float(transport_dt_s)))
    emissions = int(round(float(emissions_dt_s)))
    if transport <= 0 or emissions <= 0:
        raise ValueError("transport and emissions timesteps must be positive")
    if not np.isclose(transport_dt_s, transport) or not np.isclose(emissions_dt_s, emissions):
        raise ValueError("transport and emissions timesteps must be whole seconds")
    if emissions % transport != 0:
        raise ValueError("emissions_timestep_s must be an integer multiple of transport_timestep_s")


def _is_time_for_emissions(elapsed_s: int, transport_dt_s: float, emissions_dt_s: float) -> bool:
    transport = int(round(float(transport_dt_s)))
    emissions = int(round(float(emissions_dt_s)))
    _validate_timestep_schedule(float(transport), float(emissions))
    multiplier = emissions // transport
    center = max(multiplier // 2, 1)
    return elapsed_s % emissions == (center - 1) * transport


def _prepare_cuda_host_step(
    forcing_provider: TransportForcingProvider,
    emissions_operator: EmissionsOperator,
    *,
    current: datetime,
    start: datetime,
    transport_dt_s: float,
    emissions_dt_s: float,
) -> _CudaHostStep:
    """Load one future CUDA step while the preceding device work is queued."""

    forcing_selection = forcing_provider.chunks_for_step(
        current,
        dt_s=transport_dt_s,
    )
    elapsed_s = int(round((current - start).total_seconds()))
    emission_midpoint = None
    emissions = None
    if _is_time_for_emissions(
        elapsed_s,
        transport_dt_s,
        emissions_dt_s,
    ):
        emission_midpoint, emissions = _evaluate_surface_emissions(
            emissions_operator,
            current=current,
            emissions_dt_s=emissions_dt_s,
        )
        logger.debug(
            "prefetching_cuda_emissions time=%s midpoint=%s",
            current.isoformat(),
            emission_midpoint.isoformat(),
        )
    return _CudaHostStep(
        timestamp=current,
        forcing_selection=forcing_selection,
        emissions=emissions,
        emission_midpoint=emission_midpoint,
    )


def _cuda_batch_requires_completion(
    *,
    current_step: _CudaHostStep,
    next_step: _CudaHostStep | None,
    active_emissions: SurfaceEmissions | None,
    step_end: datetime,
    output_manager: HistoryOutputManager | None,
    obsoperator_manager: ObsOperatorManager | None,
) -> bool:
    """Keep queued steps within buffers whose host contents remain stable."""

    if next_step is None:
        return True
    if (
        output_manager is not None
        and output_manager.requires_host_completion(step_end)
    ):
        return True
    if (
        obsoperator_manager is not None
        and obsoperator_manager.requires_cuda_flush_before(step_end)
    ):
        return True
    if (
        next_step.emission_midpoint is not None
        and next_step.emissions is not active_emissions
    ):
        return True
    current_forcing = current_step.forcing_selection
    next_forcing = next_step.forcing_selection
    return any(
        current is not following
        for current, following in (
            (current_forcing.a1_block, next_forcing.a1_block),
            (current_forcing.a3_block, next_forcing.a3_block),
            (current_forcing.i3_block, next_forcing.i3_block),
        )
    )


def _evaluate_surface_emissions(
    emissions_operator: EmissionsOperator,
    *,
    current: datetime,
    emissions_dt_s: float,
) -> tuple[datetime, SurfaceEmissions]:
    emission_midpoint = current + timedelta(
        seconds=emissions_dt_s / 2.0
    )
    logger.debug(
        "evaluating_emissions time=%s midpoint=%s",
        current.isoformat(),
        emission_midpoint.isoformat(),
    )
    emissions = emissions_operator.evaluate_surface_flux(emission_midpoint)
    if has_invalid_emissions(emissions):
        raise ValueError(
            "configured emissions contain invalid values at "
            f"{emission_midpoint:%Y-%m-%d %H:%M}"
        )
    return emission_midpoint, emissions


def _load_simulation_forcing(
    forcing_provider: TransportForcingProvider,
    current: datetime,
    *,
    transport_dt_s: float,
):
    return forcing_provider.forcing_for_step(current, dt_s=transport_dt_s)
