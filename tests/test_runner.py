from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
import gzip
import json
from types import SimpleNamespace
import subprocess
import sys

import netCDF4
import numpy as np
import pytest
from yaml12 import write_yaml

import wombat_transport.runner as runner_module
from wombat_transport.compare import compare_to_time_slice, tracer_mass_kg
from wombat_transport.emissions import SurfaceEmissions
from wombat_transport.fields import TracerField
from wombat_transport.grid import load_transport_grid
from wombat_transport.io import FIXED_GRID, initialize_tracers, load_hemco_emissions, load_species_conc, load_restart
from wombat_transport.run_config import load_run_config, logging_level, meteorology_chunk_multiple, meteorology_root
from wombat_transport.runner import (
    RUN_METADATA_NAME,
    _CudaHostStep,
    _cuda_batch_requires_completion,
    _is_time_for_emissions,
    _cuda_block_width,
    _load_emissions_operator,
    _load_simulation_forcing,
    _prepare_cuda_host_step,
    _transport_block_width,
    _transport_executor,
    _validate_timestep_schedule,
    has_invalid_emissions,
    run_tracer_simulation,
)
from wombat_transport.species import load_species_database
from tests.data_paths import (
    BASE_CONFIG,
    RESIDUAL_CONFIG,
    requires_residual_data,
    requires_restart,
    requires_transport_data,
)


@requires_restart
def test_configured_residual_emissions_config_covers_expected_species():
    config = load_run_config(RESIDUAL_CONFIG)
    assert config.emissions == "emissions.yml"
    operator = _residual_emissions_operator(config)

    assert len(operator.config.scales) == 32
    assert len(operator.config.fields) == 23
    assert "r0002p001s001" not in operator.emitted_species
    assert operator.emitted_species[0] == "r0002p001s002"
    assert operator.emitted_species[-1] == "r0002p001s024"


@requires_residual_data
def test_inline_emissions_mapping_is_accepted_in_run_config():
    config = load_run_config(RESIDUAL_CONFIG)
    inline = {
        "unit_conversion": "none",
        "missing_species": "zero",
        "scales": {},
        "fields": [
            {
                "name": "field_a",
                "species": "r0002p001s001",
                "path_template": "../../../../../external_data/fluxes/SOM_FFN_vBAMS2024v2_residual.nc",
                "variable": "residual",
                "frequency": "monthly",
                "dimensions": "xy",
            }
        ],
    }
    config = replace(config, emissions=inline)

    operator = _residual_emissions_operator(config)
    emissions = operator.evaluate(datetime(2014, 9, 1, 0, 30))

    assert emissions.names[0] == "r0002p001s001"
    assert emissions.shape[-1] == 24


def test_geos_chem_emissions_schedule_uses_centered_emissions_timestep():
    assert _is_time_for_emissions(0, 600.0, 1200.0)
    assert not _is_time_for_emissions(600, 600.0, 1200.0)
    assert _is_time_for_emissions(1200, 600.0, 1200.0)

    assert not _is_time_for_emissions(0, 600.0, 3600.0)
    assert not _is_time_for_emissions(600, 600.0, 3600.0)
    assert _is_time_for_emissions(1200, 600.0, 3600.0)


def test_emissions_timestep_must_be_transport_multiple():
    with pytest.raises(ValueError, match="integer multiple"):
        _validate_timestep_schedule(600.0, 1000.0)


def test_tracer_simulation_closes_registered_resources_after_failure(monkeypatch):
    closed: list[str] = []

    def fail_after_registering(config, *, max_steps, resources):
        resources.callback(closed.append, "closed")
        raise RuntimeError("transport failed")

    monkeypatch.setattr("wombat_transport.runner._run_tracer_simulation", fail_after_registering)

    with pytest.raises(RuntimeError, match="transport failed"):
        run_tracer_simulation(SimpleNamespace())  # type: ignore[arg-type]

    assert closed == ["closed"]


@requires_restart
def test_transport_failure_closes_output_and_obsoperator_managers(monkeypatch, tmp_path):
    monkeypatch.setenv("WOMBAT_NUMBA", "0")
    events: list[object] = []

    class FakeOutputManager:
        def prepare_step(self, timestamp, state):
            return None

        def close(self):
            events.append("output")

    class FakeObsOperatorManager:
        def close(self, *, boundary_time):
            events.append(("obsoperator", boundary_time))

    output_manager = FakeOutputManager()
    obsoperator_manager = FakeObsOperatorManager()
    monkeypatch.setattr(
        runner_module,
        "HistoryOutputManager",
        SimpleNamespace(from_run_config=lambda *args, **kwargs: output_manager),
    )
    monkeypatch.setattr(
        runner_module,
        "ObsOperatorManager",
        SimpleNamespace(from_run_config=lambda *args, **kwargs: obsoperator_manager),
    )
    monkeypatch.setattr(
        runner_module,
        "_load_simulation_forcing",
        lambda *args, **kwargs: SimpleNamespace(
            dry_surface_pressure_start_hpa=np.full(
                (1, FIXED_GRID["lat"], FIXED_GRID["lon"]), 1000.0
            )
        ),
    )

    def fail_transport(*args, **kwargs):
        raise RuntimeError("transport failed")

    monkeypatch.setattr(runner_module, "run_transport_one_step", fail_transport)
    config = _isolated_config(load_run_config(BASE_CONFIG), tmp_path, outputs={})

    with pytest.raises(RuntimeError, match="transport failed"):
        run_tracer_simulation(config, max_steps=1)

    assert events == [
        ("obsoperator", datetime(2014, 9, 1)),
        "output",
    ]


def test_transport_executor_and_block_width_environment(monkeypatch):
    monkeypatch.delenv("WOMBAT_TRANSPORT_EXECUTOR", raising=False)
    monkeypatch.delenv("WOMBAT_TRANSPORT_BLOCK_WIDTH", raising=False)
    assert _transport_executor() == "spatial"
    assert _transport_block_width("spatial", 24) == 24
    assert _transport_block_width("blocks", 24) == 8
    assert _transport_block_width("blocks", 24, workers=8, avx512=False) == 8
    assert _transport_block_width("blocks", 128, workers=8, avx512=False) == 16
    assert _transport_block_width("blocks", 128, workers=16, avx512=True) == 8
    assert _transport_block_width("blocks", 512, workers=8, avx512=False) == 16
    assert _transport_block_width("blocks", 512, workers=16, avx512=True) == 32
    assert _transport_block_width("blocks", 512, workers=32, avx512=True) == 16
    assert _transport_block_width("blocks", 512, workers=48, avx512=True) == 12
    assert _transport_block_width("blocks", 768, workers=48, avx512=True) == 16
    assert _transport_block_width("blocks", 1536, workers=24, avx512=True) == 32
    assert _transport_block_width("blocks", 1536, workers=48, avx512=True) == 32
    assert _transport_block_width("blocks", 1536, workers=48, avx512=False) == 16
    assert _cuda_block_width(24) == 24
    assert _cuda_block_width(128) == 32

    monkeypatch.setenv("WOMBAT_TRANSPORT_EXECUTOR", "blocks")
    monkeypatch.setenv("WOMBAT_TRANSPORT_BLOCK_WIDTH", "16")
    assert _transport_executor() == "blocks"
    assert _transport_block_width("blocks", 24) == 16
    assert _cuda_block_width(24) == 16

    monkeypatch.setenv("WOMBAT_TRANSPORT_EXECUTOR", "threads")
    with pytest.raises(ValueError, match="WOMBAT_TRANSPORT_EXECUTOR"):
        _transport_executor()
    monkeypatch.setenv("WOMBAT_TRANSPORT_BLOCK_WIDTH", "0")
    with pytest.raises(ValueError, match="WOMBAT_TRANSPORT_BLOCK_WIDTH"):
        _transport_block_width("spatial", 24)



def test_run_config_logging_level_defaults_and_validates():
    config = load_run_config(RESIDUAL_CONFIG)

    assert logging_level(config) == "info"
    assert logging_level(replace(config, logging={})) == "warning"
    assert logging_level(replace(config, logging={"level": "DEBUG"})) == "debug"
    with pytest.raises(ValueError, match="logging.level"):
        logging_level(replace(config, logging={"level": "trace"}))


def test_run_config_meteorology_chunk_multiple_defaults_and_validates():
    config = load_run_config(RESIDUAL_CONFIG)

    assert meteorology_chunk_multiple(config) == 1
    assert meteorology_chunk_multiple(replace(config, meteorology={"root": "met", "chunk_multiple": 2})) == 2
    with pytest.raises(ValueError, match="meteorology.chunk_multiple"):
        meteorology_chunk_multiple(replace(config, meteorology={"root": "met", "chunk_multiple": 0}))
    with pytest.raises(ValueError, match="meteorology.chunk_multiple"):
        meteorology_chunk_multiple(replace(config, meteorology={"root": "met", "chunk_multiple": "many"}))


def test_simulation_forcing_uses_provider_timestamps():
    calls = []

    class FakeProvider:
        def forcing_for_step(self, current, *, dt_s):
            forcing = object()
            calls.append((current, dt_s, forcing))
            return forcing

    provider = FakeProvider()
    start = datetime(2014, 9, 1)

    first = _load_simulation_forcing(provider, start, transport_dt_s=600.0)
    same = _load_simulation_forcing(provider, start + timedelta(minutes=10), transport_dt_s=600.0)
    next_met = _load_simulation_forcing(provider, start + timedelta(hours=3), transport_dt_s=600.0)

    assert first is calls[0][2]
    assert same is calls[1][2]
    assert next_met is calls[2][2]
    assert [call[0] for call in calls] == [
        start,
        start + timedelta(minutes=10),
        start + timedelta(hours=3),
    ]


def test_cuda_host_step_prefetches_forcing_and_scheduled_emissions():
    events = []
    selection = object()
    surface = SurfaceEmissions(
        names=("A",),
        data=np.ones((1, 1, 1), dtype=np.float64),
        units=("kg/m2/s",),
        coords={"AREA": np.ones((1, 1))},
    )

    class FakeProvider:
        def chunks_for_step(self, current, *, dt_s):
            events.append(("forcing", current, dt_s))
            return selection

    class FakeEmissions:
        def evaluate_surface_flux(self, valid_time):
            events.append(("emissions", valid_time))
            return surface

    prefetched = _prepare_cuda_host_step(
        FakeProvider(),  # type: ignore[arg-type]
        FakeEmissions(),  # type: ignore[arg-type]
        current=datetime(2014, 9, 1),
        start=datetime(2014, 9, 1),
        transport_dt_s=600.0,
        emissions_dt_s=1200.0,
    )

    assert prefetched.forcing_selection is selection
    assert prefetched.emissions is surface
    assert prefetched.emission_midpoint == datetime(2014, 9, 1, 0, 10)
    assert events == [
        ("forcing", datetime(2014, 9, 1), 600.0),
        ("emissions", datetime(2014, 9, 1, 0, 10)),
    ]


def test_cuda_batch_completion_tracks_resident_input_and_output_events():
    blocks = SimpleNamespace(a1_block=object(), a3_block=object(), i3_block=object())
    current = _CudaHostStep(
        timestamp=datetime(2014, 9, 1),
        forcing_selection=blocks,
        emissions=None,
        emission_midpoint=None,
    )
    following = _CudaHostStep(
        timestamp=datetime(2014, 9, 1, 0, 10),
        forcing_selection=SimpleNamespace(
            a1_block=blocks.a1_block,
            a3_block=blocks.a3_block,
            i3_block=blocks.i3_block,
        ),
        emissions=None,
        emission_midpoint=None,
    )
    no_output = SimpleNamespace(requires_host_completion=lambda timestamp: False)
    no_obs_event = SimpleNamespace(requires_cuda_flush_before=lambda timestamp: False)

    assert not _cuda_batch_requires_completion(
        current_step=current,
        next_step=following,
        active_emissions=None,
        step_end=following.timestamp,
        output_manager=no_output,
        obsoperator_manager=no_obs_event,
    )
    assert _cuda_batch_requires_completion(
        current_step=current,
        next_step=replace(
            following,
            forcing_selection=SimpleNamespace(
                a1_block=object(),
                a3_block=blocks.a3_block,
                i3_block=blocks.i3_block,
            ),
        ),
        active_emissions=None,
        step_end=following.timestamp,
        output_manager=no_output,
        obsoperator_manager=no_obs_event,
    )
    emissions = object()
    assert not _cuda_batch_requires_completion(
        current_step=current,
        next_step=replace(
            following,
            emissions=emissions,  # type: ignore[arg-type]
            emission_midpoint=following.timestamp,
        ),
        active_emissions=emissions,  # type: ignore[arg-type]
        step_end=following.timestamp,
        output_manager=no_output,
        obsoperator_manager=no_obs_event,
    )
    assert _cuda_batch_requires_completion(
        current_step=current,
        next_step=replace(
            following,
            emissions=object(),  # type: ignore[arg-type]
            emission_midpoint=following.timestamp,
        ),
        active_emissions=emissions,  # type: ignore[arg-type]
        step_end=following.timestamp,
        output_manager=no_output,
        obsoperator_manager=no_obs_event,
    )
    assert _cuda_batch_requires_completion(
        current_step=current,
        next_step=following,
        active_emissions=None,
        step_end=following.timestamp,
        output_manager=SimpleNamespace(
            requires_host_completion=lambda timestamp: True
        ),
        obsoperator_manager=no_obs_event,
    )
    assert _cuda_batch_requires_completion(
        current_step=current,
        next_step=None,
        active_emissions=None,
        step_end=following.timestamp,
        output_manager=None,
        obsoperator_manager=None,
    )


@requires_residual_data
def test_tracer_simulation_uses_configured_residual_emissions_source(tmp_path):
    config = _isolated_config(load_run_config(RESIDUAL_CONFIG), tmp_path, outputs={})

    result = run_tracer_simulation(config, max_steps=1)

    assert result.transport_steps == 1
    assert result.emissions_steps == 1
    assert len(result.emissions_processed) == 1
    assert result.emissions_processed[0].timestamp == datetime(2014, 9, 1, 0, 10)
    assert np.isfinite(result.total_emitted_mass)
    assert result.emitted_mass_by_tracer[0] == 0.0
    assert result.emitted_mass_by_tracer[1] != 0.0
    assert result.emitted_mass_by_tracer[12] != 0.0


@requires_restart
def test_tracer_simulation_holds_active_emissions_for_transport_substeps(monkeypatch, tmp_path):
    monkeypatch.setenv("WOMBAT_NUMBA", "0")
    config = _isolated_config(load_run_config(RESIDUAL_CONFIG), tmp_path, outputs={})
    initial = initialize_tracers(config.initial_restart, config.species_database, template_path=config.grid_template)
    active_emissions_seen = []
    state_inputs = []
    validation_flags = []

    def fake_load_forcing(*args, **kwargs):
        return SimpleNamespace(
            dry_surface_pressure_start_hpa=np.full((1, FIXED_GRID["lat"], FIXED_GRID["lon"]), 1000.0),
            dry_surface_pressure_hpa=np.full((1, FIXED_GRID["lat"], FIXED_GRID["lon"]), 1000.0),
        )

    def fake_run_transport_one_step(
        tracer_field,
        forcing,
        grid,
        *,
        dt_s,
        active_emissions=None,
        surface_flux_to_vmr_factor=None,
        dry_air_mass_kg=None,
        tpcore_static_terms=None,
        validate_tpcore_branches=True,
        consume_input=False,
    ):
        state_inputs.append(tracer_field.block_data.copy())
        active_emissions_seen.append(active_emissions)
        validation_flags.append(validate_tpcore_branches)
        assert consume_input
        assert surface_flux_to_vmr_factor is not None
        assert tpcore_static_terms is not None
        return SimpleNamespace(
            state=tracer_field,
            dry_air_mass_kg=dry_air_mass_kg,
            delp_dry_hpa=np.zeros(tracer_field.shape[:-1]),
        )

    monkeypatch.setattr("wombat_transport.runner._load_simulation_forcing", fake_load_forcing)
    monkeypatch.setattr(
        "wombat_transport.runner.run_transport_one_step", fake_run_transport_one_step
    )

    result = run_tracer_simulation(config, max_steps=2)

    assert result.emissions_steps == 1
    assert len(active_emissions_seen) == 2
    assert validation_flags == [True, False]
    assert active_emissions_seen[0] is not None
    assert active_emissions_seen[0] is active_emissions_seen[1]
    expected = initial.data[:, np.newaxis, ...]
    np.testing.assert_array_equal(state_inputs[0], expected)
    np.testing.assert_array_equal(state_inputs[1], expected)


@requires_residual_data
def test_tracer_simulation_writes_configured_history_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("WOMBAT_TRANSPORT_BLOCK_WIDTH", "8")
    config = load_run_config(RESIDUAL_CONFIG)
    outputs = {
        "expid": str(tmp_path / "OutputDir" / "GEOSChem"),
        "collections": {
            "Restart": {
                "filename": str(tmp_path / "Restarts" / "GEOSChem.Restart.%y4%m2%d2_%h2%n2z.nc4"),
                "frequency": "00000000 001000",
                "duration": "00000000 001000",
                "mode": "instantaneous",
                "fields": ["SpeciesRst_?ALL?", "Met_DELPDRY", "Met_PS1WET", "Met_PS1DRY", "Met_SPHU1", "Met_TMPU1"],
            },
            "SpeciesConcThreeHourly": {
                "template": "%y4%m2%d2_%h2%n2z.nc4",
                "frequency": "00000000 030000",
                "duration": "00000001 000000",
                "mode": "time-averaged",
                "fields": ["SpeciesConcVV_?ADV?"],
            },
        },
    }

    result = run_tracer_simulation(_isolated_config(config, tmp_path, outputs=outputs), max_steps=1)
    assert result.state.block_count == 3

    species_conc = tmp_path / "OutputDir" / "GEOSChem.SpeciesConcThreeHourly.20140901_0000z.nc4"
    restart = tmp_path / "Restarts" / "GEOSChem.Restart.20140901_0010z.nc4"
    assert species_conc.exists()
    assert restart.exists()
    assert load_species_conc(species_conc).shape[-1] == 24
    assert load_restart(restart, load_species_database(config.species_database)).shape[-1] == 24
    with netCDF4.Dataset(restart) as dataset:
        assert "Met_DELPDRY" in dataset.variables
        assert "Met_PS1WET" in dataset.variables


@requires_residual_data
def test_tracer_simulation_samples_obsoperator_after_first_transport_step(tmp_path, monkeypatch):
    monkeypatch.setenv("WOMBAT_TRANSPORT_BLOCK_WIDTH", "8")
    config = load_run_config(RESIDUAL_CONFIG)
    first_name = initialize_tracers(
        config.initial_restart,
        config.species_database,
        template_path=config.grid_template,
    ).names[0]
    input_path = tmp_path / "obsoperator-20140901.yml.gz"
    with gzip.open(input_path, "wt", encoding="utf-8") as handle:
        write_yaml(
            {
                "entries": [
                    {
                        "id": "first-step",
                        "fields": f"SpeciesConcVV_{first_name}",
                        "time_operator": {"type": "point", "unit": "time_index", "time": 0},
                        "horizontal_operator": {
                            "type": "point",
                            "unit": "grid_index",
                            "longitude": 1,
                            "latitude": 1,
                        },
                        "vertical_operator": {"type": "point", "unit": "pressure_level", "value": 1},
                    },
                    {
                        "id": "unfinished",
                        "fields": f"SpeciesConcVV_{first_name}",
                        "time_operator": {
                            "type": "range",
                            "unit": "time_index",
                            "start": 0,
                            "end": 1,
                        },
                        "horizontal_operator": {
                            "type": "point",
                            "unit": "grid_index",
                            "longitude": 1,
                            "latitude": 1,
                        },
                        "vertical_operator": {"type": "point", "unit": "pressure_level", "value": 1},
                    },
                ]
            },
            handle,
        )
    output_template = tmp_path / "GEOSChem.ObsOperator.YYYYMMDD_hhmmz.nc4"
    restart_template = tmp_path / "Wombat.ObsOperator.Restart.YYYYMMDD_hhmmss.nc4"
    outputs = {
        "obsoperator": {
            "activate": True,
            "input_file": str(tmp_path / "obsoperator-YYYYMMDD.yml.gz"),
            "output_file": str(output_template),
            "restart_file": str(restart_template),
            "restart_missing": "ignore",
        }
    }

    result = run_tracer_simulation(_isolated_config(config, tmp_path, outputs=outputs), max_steps=1)
    assert result.state.block_count == 3

    output_path = tmp_path / "GEOSChem.ObsOperator.20140901_0000z.nc4"
    restart_path = tmp_path / "Wombat.ObsOperator.Restart.20140901_001000.nc4"
    assert restart_path.is_file()
    with netCDF4.Dataset(output_path) as dataset:
        np.testing.assert_allclose(
            dataset.variables["sample"][:],
            np.array([result.state.tracer(0)[0, -1, 0, 0]], dtype=np.float32),
        )
    with netCDF4.Dataset(restart_path) as dataset:
        assert _decode_char_rows(dataset.variables["id"][:]) == ["unfinished"]
        assert dataset.restart_time_us == 1409530200000000


def test_invalid_hemco_fill_values_are_detected():
    invalid = "tests/fixtures/io_readers_2x25_v1/hemco_invalid.nc4"
    valid = "tests/fixtures/io_readers_2x25_v1/hemco.nc4"

    assert has_invalid_emissions(load_hemco_emissions(invalid))
    assert not has_invalid_emissions(load_hemco_emissions(valid))


@requires_restart
def test_mass_metrics_are_zero_for_identical_base_field():
    config = load_run_config(BASE_CONFIG)
    species = load_species_database(config.species_database)
    field = initialize_tracers(config.initial_restart, config.species_database)
    with netCDF4.Dataset(config.grid_template) as dataset:
        delp = np.asarray(dataset.variables["Met_DELPDRY"][:])
        area = np.asarray(dataset.variables["AREA"][:])

    metrics = compare_to_time_slice(
        field,
        field,
        species=species,
        delp_dry_hpa=delp,
        area_m2=area,
    )

    assert metrics.mass_error_kg is not None
    assert metrics.max_abs_column_error_kg is not None
    np.testing.assert_array_equal(metrics.mass_error_kg, np.zeros(1))
    np.testing.assert_array_equal(metrics.max_abs_column_error_kg, np.zeros(1))


@requires_restart
def test_mass_metrics_match_controlled_uniform_perturbation():
    config = load_run_config(BASE_CONFIG)
    species = load_species_database(config.species_database)
    reference = initialize_tracers(config.initial_restart, config.species_database)
    perturbation = 1.0e-9
    candidate = TracerField(
        names=reference.names,
        data=reference.data + perturbation,
        units=reference.units,
        coords=reference.coords,
    )
    with netCDF4.Dataset(config.grid_template) as dataset:
        delp = np.asarray(dataset.variables["Met_DELPDRY"][:])
        area = np.asarray(dataset.variables["AREA"][:])

    metrics = compare_to_time_slice(
        candidate,
        reference,
        species=species,
        delp_dry_hpa=delp,
        area_m2=area,
    )
    expected_mass_error = tracer_mass_kg(candidate.data - reference.data, species, delp, area)

    assert metrics.mass_error_kg is not None
    assert metrics.max_abs_column_error_kg is not None
    np.testing.assert_allclose(metrics.mass_error_kg, expected_mass_error)
    np.testing.assert_allclose(metrics.max_abs_error[0], perturbation)
    assert metrics.max_abs_column_error_kg[0] > 0.0


@requires_residual_data
def test_run_cli_default_configured_coupled_run_smoke(tmp_path):
    config_path = _write_temp_residual_run_config(tmp_path, log_level="info")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "wombat_transport.run",
            config_path,
            "--max-steps",
            "1",
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert "mode: run" in completed.stdout
    assert "transport_operators: tpcore,vdiff,convection" in completed.stdout
    assert "transport_steps: 1" in completed.stdout
    assert "emissions_steps: 1" in completed.stdout
    assert "emissions_dt_s: 1.20000000e+03" in completed.stdout
    assert "total_emitted_mass_kg:" in completed.stdout


@requires_residual_data
def test_run_cli_logs_info_messages_to_stderr(tmp_path):
    config_path = _write_temp_residual_run_config(tmp_path, log_level="info")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "wombat_transport.run",
            config_path,
            "--max-steps",
            "1",
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert "mode: run" in completed.stdout
    assert "INFO wombat_transport.runner simulation_start" in completed.stderr
    assert "INFO wombat_transport.runner transport_timestep step=1" in completed.stderr
    assert "DEBUG wombat_transport.runner" not in completed.stderr


@requires_residual_data
def test_run_cli_debug_logging_includes_runner_substeps(tmp_path):
    config_path = _write_temp_residual_run_config(tmp_path, log_level="debug")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "wombat_transport.run",
            config_path,
            "--max-steps",
            "1",
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert "mode: run" in completed.stdout
    assert "DEBUG wombat_transport.runner loading_forcing step=1" in completed.stderr
    assert "DEBUG wombat_transport.runner evaluating_emissions step=1" in completed.stderr
    assert "DEBUG wombat_transport.runner running_transport step=1" in completed.stderr
    assert "DEBUG wombat_transport.runner output_manager enabled=False" in completed.stderr
    metadata = json.loads((tmp_path / RUN_METADATA_NAME).read_text(encoding="utf-8"))
    assert metadata["kind"] == "wombat-run"
    assert metadata["run_name"] == "logging_smoke"
    assert "written_at_utc" in metadata
    assert {"available", "commit", "dirty", "tracked_dirty", "untracked_present"} <= set(metadata["git"])


@requires_restart
def test_run_cli_base_init_only_smoke():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "wombat_transport.run",
            BASE_CONFIG,
            "--mode",
            "init-only",
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert "mode: init-only" in completed.stdout
    assert "state_shape: (1, 47, 91, 144, 1)" in completed.stdout


@requires_transport_data
def test_run_cli_base_transport_one_step_smoke():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "wombat_transport.run",
            BASE_CONFIG,
            "--mode",
            "transport-one-step",
            "--max-steps",
            "1",
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert "mode: transport-one-step" in completed.stdout
    assert "transport_operators: tpcore,vdiff,convection" in completed.stdout
    assert "transport_steps: 1" in completed.stdout


@requires_transport_data
def test_run_cli_base_transport_window_smoke():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "wombat_transport.run",
            BASE_CONFIG,
            "--mode",
            "transport-window",
            "--max-steps",
            "2",
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert "mode: transport-window" in completed.stdout
    assert "transport_operators: tpcore,vdiff,convection" in completed.stdout
    assert "transport_steps: 2" in completed.stdout


@requires_restart
def test_run_cli_writes_restart_like_output(tmp_path):
    output_path = tmp_path / "wombat_restart.nc4"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "wombat_transport.run",
            BASE_CONFIG,
            "--mode",
            "init-only",
            "--write-output",
            str(output_path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert f"wrote_output: {output_path}" in completed.stdout
    loaded = load_restart(
        output_path,
        load_species_database("validation_runs/cases/realistic_restart_noemis_2x25/wombat/main/species_database.yml"),
    )
    assert loaded.names == ("CO2",)
    assert loaded.shape == (1, FIXED_GRID["lev"], FIXED_GRID["lat"], FIXED_GRID["lon"], 1)


def _residual_emissions_operator(config):
    species = load_species_database(config.species_database)
    grid = load_transport_grid(config.grid_template)
    return _load_emissions_operator(config, species, grid)


def _decode_char_rows(values):
    return [row.tobytes().split(b"\x00", 1)[0].decode("utf-8") for row in values]


def _write_temp_residual_run_config(tmp_path, *, log_level: str):
    config = load_run_config(RESIDUAL_CONFIG)
    raw = {
        "name": "logging_smoke",
        "source_run_dir": str(config.source_run_dir),
        "species_database": str(config.species_database),
        "initial_restart": None,
        "grid_template": str(config.grid_template),
        "output_dir": str(tmp_path / "OutputDir"),
        "simulation": config.simulation,
        "meteorology": {"root": str(config.root / config.meteorology["root"])},
        "emissions": str(config.root / config.emissions),
        "logging": {"level": log_level},
        "outputs": {},
        "diagnostics": {},
        "comparison": {},
    }
    path = tmp_path / "run.yml"
    write_yaml(raw, path)
    return path


def _isolated_config(config, tmp_path, *, outputs):
    emissions = config.emissions
    if isinstance(emissions, str):
        emissions = str((config.root / emissions).resolve())
    meteorology = dict(config.meteorology)
    meteorology["root"] = str(meteorology_root(config))
    return replace(
        config,
        root=tmp_path,
        source_run_dir=tmp_path,
        output_dir=tmp_path / "OutputDir",
        meteorology=meteorology,
        emissions=emissions,
        outputs=outputs,
    )
