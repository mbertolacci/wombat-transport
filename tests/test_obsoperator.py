from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
import gzip
import os
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest
from yaml12 import read_yaml, write_yaml

import wombat_transport.obsoperator as obsoperator_module
import wombat_transport.obsoperator.input as obsoperator_input
import wombat_transport.obsoperator.sampling as obsoperator_sampling
import wombat_transport.obsoperator.writer as obsoperator_writer
from wombat_transport.fields import TracerField
from wombat_transport.grid import TransportGrid, geos_chem_horizontal_centers
from wombat_transport.obsoperator import (
    ObsOperatorConfig,
    ObsOperatorManager,
    expand_obsoperator_template,
    parse_obsoperator_config,
)
from wombat_transport.obsoperator.state import (
    CompletedObsBatch,
    FIELD_PREFIX,
    MAX_FIELD_NAME_LENGTH,
    MAX_ID_LENGTH,
    ObsPlan,
    compact_obs_plan,
    completed_batch,
    merge_obs_plans,
)
from wombat_transport.output import OutputCompressionConfig, OutputSnapshot


START = datetime(2014, 9, 1)


def test_obsoperator_config_and_date_template():
    assert not parse_obsoperator_config({}).activate
    config = parse_obsoperator_config(
        {
            "obsoperator": {
                "activate": True,
                "verbose": True,
                "input_file": "obs-YYYYMMDD.yml.gz",
                "output_file": "out-YYYYMMDD_hhmmss.nc4",
                "restart_file": "restart-YYYYMMDD_hhmmss.nc4",
            }
        }
    )
    assert config.activate
    assert config.verbose
    assert config.compression.algorithm == "zlib"
    assert expand_obsoperator_template(config.output_file or "", datetime(2014, 9, 2, 3, 4, 5)) == (
        "out-20140902_030405.nc4"
    )
    assert expand_obsoperator_template(
        "/mmfs1/data/emissions/summer/YYYY/MM/GEOSChem.ObsOperator.YYYYMMDD_hhmmz.nc4",
        datetime(2014, 9, 2, 3, 4, 5),
    ) == "/mmfs1/data/emissions/summer/2014/09/GEOSChem.ObsOperator.20140902_0304z.nc4"

    with pytest.raises(KeyError, match="input_file"):
        parse_obsoperator_config(
            {"obsoperator": {"activate": True, "output_file": "out.nc4", "restart_file": "restart.nc4"}}
        )
    with pytest.raises(KeyError, match="restart_file"):
        parse_obsoperator_config(
            {"obsoperator": {"activate": True, "input_file": "obs.yml", "output_file": "out.nc4"}}
        )
    with pytest.raises(TypeError, match="must be a mapping"):
        parse_obsoperator_config({"obsoperator": "on"})
    with pytest.raises(ValueError, match="no longer supported"):
        parse_obsoperator_config({"obsoperator": {"input_mode": "threaded"}})
    with pytest.raises(ValueError, match="no longer supported"):
        parse_obsoperator_config({"obsoperator": {"writer": "threaded"}})

    blosc = parse_obsoperator_config(
        {
            "obsoperator": {
                "compression": {
                    "algorithm": "blosc_zstd",
                    "level": 1,
                    "shuffle": True,
                }
            }
        }
    )
    assert blosc.compression.algorithm == "blosc_zstd"
    assert blosc.compression.level == 1
    assert blosc.compression.shuffle


def test_reference_manager_executes_one_array_kernel_for_all_entries_at_a_step(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WOMBAT_NUMBA", "0")
    _write_yaml(
        tmp_path / "obs-20140901.yml",
        {"entries": [_entry_raw(entry_id="first"), _entry_raw(entry_id="second")]},
    )
    original = obsoperator_sampling._sample_prepared_entries_kernel
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(obsoperator_sampling, "_sample_prepared_entries_kernel", counted)
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.close(boundary_time=START + timedelta(minutes=10))

    assert calls == 1


def test_cuda_manager_defers_accumulator_sync_until_completion(
    tmp_path: Path,
):
    _write_yaml(
        tmp_path / "obs-20140901.yml",
        {"entries": [_entry_raw(entry_id="deferred")]},
    )
    events: list[str] = []

    class FakeCudaSampler:
        def __init__(self):
            self.plan = None

        def sample(self, plan, *, step_time_us, snapshot):
            self.plan = plan
            events.append("launch")

        def sync_to_host(self, plan):
            if self.plan is None:
                return
            assert plan is self.plan
            plan.accumulator.fill(3.0)
            events.append("sync")

        def invalidate(self):
            events.append("invalidate")

    manager = _manager(tmp_path)
    manager._cuda_sampler = FakeCudaSampler()

    manager.launch_cuda_sample(
        step_start=START,
        time_index=0,
        snapshot=_snapshot(),
    )
    manager.launch_cuda_sample(
        step_start=START + timedelta(minutes=10),
        time_index=1,
        snapshot=_snapshot(),
    )

    assert events == ["invalidate", "launch", "launch"]
    assert not manager.requires_cuda_flush_before(
        START + timedelta(minutes=20)
    )
    assert (
        manager._pending_cuda_samples[0].output_path
        != manager._pending_cuda_samples[1].output_path
    )
    assert manager._position_us == _time_us(START)
    assert manager._plan.first_unexpired == 0
    assert not list(tmp_path.glob("out-*.nc4"))

    manager.detach_cuda_samples()

    assert events == ["invalidate", "launch", "launch", "sync"]
    assert manager._position_us == _time_us(START + timedelta(minutes=20))
    assert manager._plan.first_unexpired == 1
    assert not list(tmp_path.glob("out-*.nc4"))

    manager.write_detached_cuda_outputs()
    manager.close(boundary_time=START + timedelta(minutes=20))
    output_files = list(tmp_path.glob("out-*.nc4"))
    assert len(output_files) == 1
    with netCDF4.Dataset(output_files[0]) as dataset:
        np.testing.assert_array_equal(
            dataset.variables["sample"][:],
            np.array([3.0], dtype=np.float32),
        )


def test_numba_manager_matches_python_array_sampler_for_float64_accumulators(tmp_path: Path, monkeypatch):
    entries = []
    operators = [
        (
            {"type": "point", "unit": "grid_index", "longitude": 1, "latitude": 1},
            {"type": "point", "unit": "pressure_level", "value": 2},
        ),
        (
            {
                "type": "box",
                "unit": "grid_index",
                "longitude_start": 1,
                "longitude_end": 2,
                "latitude_start": 1,
                "latitude_end": 2,
                "weights": "equal",
            },
            {"type": "range", "unit": "altitude", "start": 0.0, "end": 1000.0, "weights": "normalized"},
        ),
        (
            {
                "type": "box",
                "unit": "grid_index",
                "longitude_start": 1,
                "longitude_end": 2,
                "latitude_start": 1,
                "latitude_end": 3,
                "weights": "normalized_area",
            },
            {
                "type": "range",
                "unit": "pressure",
                "start": 100.0,
                "end": 900.0,
                "weights": "normalized_pressure",
            },
        ),
        (
            {"type": "point", "unit": "degrees", "longitude": 0.0, "latitude": 0.0},
            {"type": "exact", "unit": "pressure", "values": [900.0, 500.0], "weights": [0.25, 0.75]},
        ),
    ]
    for index, (horizontal, vertical) in enumerate(operators):
        entry = _entry_raw(
            entry_id=f"operator-{index}",
            fields=["SpeciesConcVV_A", "SpeciesConcVV_B"],
            time={"type": "range", "unit": "time_index", "start": 0, "end": 1, "weights": "equal"},
        )
        entry["horizontal_operator"] = horizontal
        entry["vertical_operator"] = vertical
        entries.append(entry)

    results = {}
    for mode in ("0", "1"):
        run_dir = tmp_path / mode
        run_dir.mkdir()
        _write_yaml(run_dir / "obs-20140901.yml", {"entries": entries})
        monkeypatch.setenv("WOMBAT_NUMBA", mode)
        manager = _manager(run_dir)
        manager.sample(step_start=START, time_index=0, snapshot=_snapshot(horizontal_gradient=True))
        results[mode] = _manager_accumulators(manager)
        manager.close(boundary_time=START + timedelta(minutes=10))

    assert results["1"].keys() == results["0"].keys()
    for entry_id in results["0"]:
        np.testing.assert_array_equal(results["1"][entry_id], results["0"][entry_id])


def test_plain_and_gzip_yaml_parse_identically_and_deduplicate_fields(tmp_path: Path):
    raw = {
        "entries": [
            _entry_raw(
                entry_id="sample",
                fields=["SpeciesConcVV_A", "SpeciesConcVV_?ALL?", "SpeciesConcVV_A"],
            )
        ]
    }
    plain = tmp_path / "obs.yml"
    compressed = tmp_path / "obs.yml.gz"
    write_yaml(raw, plain)
    with gzip.open(compressed, "wt", encoding="utf-8") as handle:
        write_yaml(raw, handle)

    plain_state = _load(plain)
    gzip_state = _load(compressed)

    assert plain_state.entry_field_names(0) == ("SpeciesConcVV_A", "SpeciesConcVV_B")
    np.testing.assert_array_equal(_entry_field_indices(plain_state, 0), np.array([0, 1]))
    np.testing.assert_array_equal(_entry_field_indices(gzip_state, 0), _entry_field_indices(plain_state, 0))
    np.testing.assert_array_equal(
        gzip_state.time_operator_bounds_us, plain_state.time_operator_bounds_us
    )


def test_array_loader_builds_compact_sorted_operator_tables(tmp_path: Path):
    raw = {
        "entries": [
            _entry_raw(
                entry_id="range",
                fields=["SpeciesConcVV_B", "SpeciesConcVV_?ALL?"],
                time={"type": "range", "unit": "time_index", "start": 0, "end": 2},
            ),
            _entry_raw(
                entry_id="exact",
                fields="SpeciesConcVV_A",
                time={"type": "point", "unit": "time_index", "time": 1},
            ),
        ]
    }
    raw["entries"][0]["horizontal_operator"] = {
        "type": "box",
        "unit": "grid_index",
        "longitude_start": 1,
        "longitude_end": 2,
        "latitude_start": 1,
        "latitude_end": 3,
        "weights": "normalized_area",
    }
    raw["entries"][1]["vertical_operator"] = {
        "type": "exact",
        "unit": "pressure_level",
        "values": [1, 3],
        "weights": [0.25, 0.75],
    }
    path = _write_yaml(tmp_path / "obs.yml", raw)
    state = _load(path)

    assert state.ids == ("exact", "range")
    assert state.entry_field_names(0) == ("SpeciesConcVV_A",)
    assert state.entry_field_names(1) == ("SpeciesConcVV_B", "SpeciesConcVV_A")
    np.testing.assert_array_equal(state.entry_field_start, [0, 1])
    np.testing.assert_array_equal(state.entry_field_count, [1, 2])
    np.testing.assert_array_equal(state.field_tracer, [0, 1, 0])
    np.testing.assert_array_equal(state.time_operator_start, [0, 1])
    np.testing.assert_array_equal(state.time_operator_count, [1, 1])
    np.testing.assert_array_equal(state.vertical_operator_count, [2, 1])
    assert state.time_operator_bounds_us.shape == (2, 2)


def test_loader_parses_repeated_operator_specs_once(tmp_path: Path, monkeypatch):
    parser_names = (
        "_parse_fields",
        "_parse_time_operator",
        "_parse_horizontal_operator",
        "_parse_vertical_operators",
    )
    calls = dict.fromkeys(parser_names, 0)
    for name in parser_names:
        original = getattr(obsoperator_input, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(obsoperator_input, name, counted)

    path = _write_yaml(
        tmp_path / "obs.yml",
        {"entries": [_entry_raw(entry_id=f"entry-{index}") for index in range(100)]},
    )
    _load(path)

    assert calls == dict.fromkeys(parser_names, 1)


def test_disjoint_and_overlapping_time_components_share_one_accumulator(tmp_path: Path):
    disjoint = _entry_raw(entry_id="disjoint")
    disjoint["time_operator"] = [
        {"type": "point", "unit": "time_index", "time": 0},
        {"type": "point", "unit": "time_index", "time": 2},
    ]
    overlap = _entry_raw(entry_id="overlap")
    overlap["time_operator"] = [
        {"type": "range", "unit": "time_index", "start": 0, "end": 1, "weights": "equal"},
        {"type": "range", "unit": "time_index", "start": 1, "end": 2, "weights": "equal"},
    ]
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [disjoint, overlap]})
    plan = _load(tmp_path / "obs-20140901.yml")
    np.testing.assert_array_equal(plan.time_operator_count, [2, 2])
    assert plan.accumulator.size == 2

    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot(scale=1.0))
    manager.sample(
        step_start=START + timedelta(minutes=10),
        time_index=1,
        snapshot=_snapshot(scale=2.0),
    )
    manager.sample(
        step_start=START + timedelta(minutes=20),
        time_index=2,
        snapshot=_snapshot(scale=3.0),
    )
    manager.close(boundary_time=START + timedelta(minutes=30))
    with netCDF4.Dataset(tmp_path / "out-20140901_0020.nc4") as dataset:
        samples = dict((entry_id, sample) for entry_id, _, sample in _obsoperator_output_samples(dataset))
    assert samples == {"disjoint": 4.0, "overlap": 8.0}


def test_block_range_sampler_matches_separate_one_block_calls(tmp_path: Path):
    entry = _entry_raw(fields=["SpeciesConcVV_A", "SpeciesConcVV_B"])
    entry["horizontal_operator"] = {
        "type": "box",
        "unit": "grid_index",
        "longitude_start": 1,
        "longitude_end": 2,
        "latitude_start": 1,
        "latitude_end": 2,
        "weights": "normalized_area",
    }
    entry["vertical_operator"] = {
        "type": "exact",
        "unit": "pressure_level",
        "values": [1, 3],
        "weights": [0.25, 0.75],
    }
    path = _write_yaml(tmp_path / "obs.yml", {"entries": [entry]})
    all_blocks = _load(path)
    separate_blocks = _load(path)
    original = _snapshot(horizontal_gradient=True)
    snapshot = replace(original, state=original.state.reblock(1))

    _sample_plan_range(all_blocks, snapshot, _grid(), 0, 2, np.empty(2))
    _sample_plan_range(separate_blocks, snapshot, _grid(), 0, 1, np.empty(1))
    _sample_plan_range(separate_blocks, snapshot, _grid(), 1, 2, np.empty(1))

    np.testing.assert_array_equal(separate_blocks.accumulator, all_blocks.accumulator)


def test_plan_merge_is_stable_and_compaction_rewrites_offsets(tmp_path: Path):
    left = _load(
        _write_yaml(
            tmp_path / "left.yml",
            {
                "entries": [
                    _entry_raw(entry_id="left-0", time={"type": "point", "unit": "time_index", "time": 0}),
                    _entry_raw(entry_id="left-2", time={"type": "point", "unit": "time_index", "time": 2}),
                ]
            },
        )
    )
    right = _load(
        _write_yaml(
            tmp_path / "right.yml",
            {
                "entries": [
                    _entry_raw(entry_id="right-1", time={"type": "point", "unit": "time_index", "time": 1}),
                    _entry_raw(entry_id="right-2", time={"type": "point", "unit": "time_index", "time": 2}),
                ]
            },
        )
    )
    merged = merge_obs_plans(left, right)
    assert merged.ids == ("left-0", "right-1", "left-2", "right-2")
    merged.accumulator[:] = np.arange(1.0, 5.0)
    batch = completed_batch(merged, 2)
    assert batch.ids == ("left-0", "right-1")
    np.testing.assert_array_equal(batch.samples, [1.0, 2.0])
    compacted = compact_obs_plan(merged, _time_us(START + timedelta(minutes=20)))
    assert compacted.ids == ("left-2", "right-2")
    np.testing.assert_array_equal(compacted.entry_field_start, [0, 1])
    np.testing.assert_array_equal(compacted.field_to_accumulator, [0, 1])
    np.testing.assert_array_equal(compacted.accumulator, [3.0, 4.0])

    with pytest.raises(ValueError, match="duplicate active"):
        merge_obs_plans(compacted, compacted)


def test_manager_advances_completion_cursor_without_revalidating(
    tmp_path: Path, monkeypatch
):
    _write_yaml(
        tmp_path / "obs-20140901.yml",
        {
            "entries": [
                _entry_raw(
                    entry_id=f"entry-{index}",
                    time={"type": "point", "unit": "time_index", "time": index},
                )
                for index in range(2)
            ]
        },
    )
    original_validate = ObsPlan.validate
    validation_calls = 0

    def counted_validate(plan):
        nonlocal validation_calls
        validation_calls += 1
        original_validate(plan)

    monkeypatch.setattr(ObsPlan, "validate", counted_validate)
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    boundary_validation_calls = validation_calls
    assert manager._plan.entry_count == 2
    assert manager._plan.first_unexpired == 1
    manager.sample(
        step_start=START + timedelta(minutes=10),
        time_index=1,
        snapshot=_snapshot(),
    )

    assert boundary_validation_calls == 2
    assert validation_calls == boundary_validation_calls
    assert manager._plan.entry_count == 2
    assert manager._plan.first_unexpired == 2
    manager.close(boundary_time=START + timedelta(minutes=20))

    with netCDF4.Dataset(tmp_path / "out-20140901_0000.nc4") as dataset:
        assert _decode_rows(dataset.variables["id"][:]) == ["entry-0"]
    with netCDF4.Dataset(tmp_path / "out-20140901_0010.nc4") as dataset:
        assert _decode_rows(dataset.variables["id"][:]) == ["entry-1"]


def test_time_date_ranges_are_half_open_model_periods(tmp_path: Path):
    raw = _entry_raw()
    raw["time_operator"] = {
        "type": "range",
        "unit": "time",
        "start": [20140901, 5],
        "end": [20140901, 20],
        "weights": "normalized",
    }
    path = _write_yaml(tmp_path / "obs.yml", {"entries": [raw]})
    state = _load(path)

    np.testing.assert_array_equal(_entry_time_indices(state, 0), np.array([0, 1]))
    np.testing.assert_allclose(_entry_time_weights(state, 0), np.full(2, 1.0 / 2.0))


def test_time_date_exact_boundaries_map_to_period_ending_there(tmp_path: Path):
    entries = [
        _entry_raw(
            entry_id="hour",
            time={
                "type": "range",
                "unit": "time",
                "start": [20140901, 0],
                "end": [20140901, 100],
            },
        ),
        _entry_raw(
            entry_id="point",
            time={"type": "point", "unit": "time", "time": [20140901, 110]},
        ),
        _entry_raw(
            entry_id="degenerate-range",
            time={
                "type": "range",
                "unit": "time",
                "start": [20140901, 120],
                "end": [20140901, 120],
            },
        ),
    ]
    state = _load(_write_yaml(tmp_path / "obs.yml", {"entries": entries}))

    np.testing.assert_array_equal(_entry_time_indices(state, 0), np.arange(6))
    np.testing.assert_allclose(_entry_time_weights(state, 0), np.full(6, 1.0 / 6.0))
    np.testing.assert_array_equal(_entry_time_indices(state, 1), np.array([6]))
    np.testing.assert_array_equal(_entry_time_indices(state, 2), np.array([7]))


def test_yaml_clock_with_leading_zero_is_read_as_decimal(tmp_path: Path):
    path = tmp_path / "obs.yml"
    path.write_text(
        """entries:
  - id: leading-zero
    fields: SpeciesConcVV_A
    time_operator:
      type: point
      unit: time
      time: [20140901, 0052]
    horizontal_operator:
      type: point
      unit: grid_index
      longitude: 1
      latitude: 1
    vertical_operator:
      type: point
      unit: pressure_level
      value: 1
""",
        encoding="utf-8",
    )

    state = _load(path)

    np.testing.assert_array_equal(_entry_time_indices(state, 0), np.array([5]))


@pytest.mark.parametrize(
    ("vertical", "expected"),
    [
        ({"type": "point", "unit": "pressure_level", "value": 1}, 1.0),
        ({"type": "range", "unit": "pressure_level", "start": 1, "end": 3, "weights": "normalized"}, 2.0),
        ({"type": "range", "unit": "pressure_level", "start": 1, "end": 3, "weights": "equal"}, 6.0),
        (
            {"type": "range", "unit": "pressure_level", "start": 1, "end": 3, "weights": "normalized_pressure"},
            (300.0 + 800.0 + 897.0) / 999.0,
        ),
        (
            {"type": "range", "unit": "pressure_level", "start": 1, "end": 3, "weights": "pressure"},
            300.0 + 800.0 + 897.0,
        ),
        ({"type": "point", "unit": "pressure", "value": 500.0}, 2.0),
        ({"type": "point", "unit": "altitude", "value": 0.0}, 1.0),
        ({"type": "exact", "unit": "pressure_level", "values": [1, 3], "weights": [0.25, 0.75]}, 2.5),
    ],
)
def test_vertical_operator_modes(tmp_path: Path, vertical: dict, expected: float):
    raw = _entry_raw()
    raw["vertical_operator"] = vertical
    path = _write_yaml(tmp_path / "obs.yml", {"entries": [raw]})
    state = _load(path)
    sampled = _sample_state(state, _snapshot(), _grid())[0, :1]

    np.testing.assert_allclose(sampled, np.array([expected]))


def test_sampler_maps_global_tracer_indices_into_blocks(tmp_path: Path):
    path = _write_yaml(
        tmp_path / "obs.yml",
        {"entries": [_entry_raw(fields=["SpeciesConcVV_A", "SpeciesConcVV_B"])]},
    )
    state = _load(path)
    canonical = _snapshot()
    blocked = OutputSnapshot(
        timestamp=canonical.timestamp,
        state=canonical.state.reblock(1),
        delp_dry_hpa=canonical.delp_dry_hpa,
        forcing=canonical.forcing,
    )

    expected = _sample_state(state, canonical, _grid())
    actual = _sample_state(state, blocked, _grid())

    np.testing.assert_array_equal(actual, expected)


def test_horizontal_box_weight_modes_and_longitude_wrap(tmp_path: Path):
    raw = _entry_raw()
    raw["horizontal_operator"] = {
        "type": "box",
        "unit": "grid_index",
        "longitude_start": 1,
        "longitude_end": 2,
        "latitude_start": 1,
        "latitude_end": 2,
        "weights": "normalized",
    }
    path = _write_yaml(tmp_path / "obs.yml", {"entries": [raw]})
    state = _load(path)
    sampled = _sample_state(state, _snapshot(horizontal_gradient=True), _grid())[0, :1]
    np.testing.assert_allclose(sampled, np.array([(1.0 + 11.0 + 2.0 + 12.0) / 4.0]))

    raw["horizontal_operator"] = {
        "type": "point",
        "unit": "degrees",
        "longitude": 180.0,
        "latitude": -90.0,
    }
    _write_yaml(path, {"entries": [raw]})
    wrapped = _load(path)
    np.testing.assert_array_equal(wrapped.horizontal_operator_bounds[0], [[0, 1], [0, 1]])


@pytest.mark.parametrize(("latitude", "expected_index"), [(-90.0, 0), (-89.0, 1), (89.0, 90), (90.0, 90)])
def test_geos_polar_degree_boundaries(tmp_path: Path, latitude: float, expected_index: int):
    lat = np.concatenate(([-89.5], np.arange(-88.0, 90.0, 2.0), [89.5]))
    lon = np.arange(-180.0, 180.0, 2.5)
    grid = TransportGrid(
        lat_deg=lat,
        lon_deg=lon,
        lev=np.array([1.0, 2.0, 3.0]),
        area_m2=np.ones((lat.size, lon.size)),
        hyai_hpa=np.array([1000.0, 700.0, 300.0, 1.0]),
        hybi=np.zeros(4),
        template_path=Path("unused.nc4"),
    )
    raw = _entry_raw()
    raw["horizontal_operator"] = {
        "type": "point",
        "unit": "degrees",
        "longitude": -180.0,
        "latitude": latitude,
    }
    path = _write_yaml(tmp_path / "obs.yml", {"entries": [raw]})

    state = obsoperator_input._load_obsoperator_array_state(
        path,
        tracer_names=("A", "B"),
        grid=grid,
        simulation_start=START,
        transport_dt_s=600.0,
    )

    np.testing.assert_array_equal(
        state.horizontal_operator_bounds[0], [[expected_index, expected_index + 1], [0, 1]]
    )


@pytest.mark.parametrize(
    ("latitude", "expected_index"),
    [(-90.0, 0), (-89.0, 0), (-88.0, 1), (86.0, 44), (88.0, 45), (90.0, 45)],
)
def test_geos_4x5_polar_degree_boundaries(tmp_path: Path, latitude: float, expected_index: int):
    lat, lon = geos_chem_horizontal_centers("4x5")
    grid = TransportGrid(
        lat_deg=lat,
        lon_deg=lon,
        lev=np.array([1.0, 2.0, 3.0]),
        area_m2=np.ones((lat.size, lon.size)),
        hyai_hpa=np.array([1000.0, 700.0, 300.0, 1.0]),
        hybi=np.zeros(4),
        template_path=Path("unused.nc4"),
    )
    raw = _entry_raw()
    raw["horizontal_operator"] = {
        "type": "point",
        "unit": "degrees",
        "longitude": 180.0,
        "latitude": latitude,
    }
    path = _write_yaml(tmp_path / "obs.yml", {"entries": [raw]})

    state = obsoperator_input._load_obsoperator_array_state(
        path,
        tracer_names=("A", "B"),
        grid=grid,
        simulation_start=START,
        transport_dt_s=600.0,
    )

    np.testing.assert_array_equal(
        state.horizontal_operator_bounds[0], [[expected_index, expected_index + 1], [0, 1]]
    )


def test_parser_rejects_obsolete_species_and_invalid_values(tmp_path: Path):
    obsolete = _entry_raw()
    obsolete.pop("fields")
    obsolete["species"] = "A"
    path = _write_yaml(tmp_path / "obs.yml", {"entries": [obsolete]})
    with pytest.raises(ValueError, match="species is obsolete"):
        _load(path)

    invalid = _entry_raw(fields="SpeciesConcVV_MISSING")
    _write_yaml(path, {"entries": [invalid]})
    with pytest.raises(ValueError, match="unknown tracer"):
        _load(path)

    invalid = _entry_raw()
    invalid["vertical_operator"] = {
        "type": "exact",
        "unit": "pressure_level",
        "values": [1, 2],
        "weights": [1.0],
    }
    _write_yaml(path, {"entries": [invalid]})
    with pytest.raises(ValueError, match="same length"):
        _load(path)


@pytest.mark.parametrize(
    "vertical",
    [
        {"type": "exact", "unit": "altitude", "values": [np.nan], "weights": [1.0]},
        {"type": "exact", "unit": "altitude", "values": [10.0], "weights": [np.inf]},
        {"type": "range", "unit": "altitude", "start": np.nan, "end": 10.0},
        {"type": "range", "unit": "pressure", "start": 10.0, "end": np.inf},
    ],
)
def test_fresh_input_rejects_nonfinite_vertical_state(tmp_path: Path, vertical: dict):
    entry = _entry_raw()
    entry["vertical_operator"] = vertical
    path = _write_yaml(tmp_path / "obs.yml", {"entries": [entry]})

    with pytest.raises(ValueError, match="vertical"):
        _load(path)


def test_input_string_limits_use_serialized_utf8_bytes(tmp_path: Path):
    accepted_id = "é" * 127 + "a"
    accepted_tracer = "é" * ((MAX_FIELD_NAME_LENGTH - len(FIELD_PREFIX)) // 2)
    accepted_field = f"{FIELD_PREFIX}{accepted_tracer}"
    path = _write_yaml(
        tmp_path / "obs.yml",
        {"entries": [_entry_raw(entry_id=accepted_id, fields=accepted_field)]},
    )
    state = obsoperator_input._load_obsoperator_array_state(
        path,
        tracer_names=(accepted_tracer,),
        grid=_grid(),
        simulation_start=START,
        transport_dt_s=600.0,
    )
    assert state.ids == (accepted_id,)

    too_wide = _entry_raw(entry_id="é" * 128)
    _write_yaml(path, {"entries": [too_wide]})
    with pytest.raises(ValueError, match="255 bytes"):
        _load(path)

    _write_yaml(path, {"entries": [_entry_raw(entry_id="embedded\x00nul")]})
    with pytest.raises(ValueError, match="NUL"):
        _load(path)

    too_wide_field = f"{accepted_field}é"
    _write_yaml(path, {"entries": [_entry_raw(fields=too_wide_field)]})
    with pytest.raises(ValueError, match="64 bytes"):
        obsoperator_input._load_obsoperator_array_state(
            path,
            tracer_names=(f"{accepted_tracer}é",),
            grid=_grid(),
            simulation_start=START,
            transport_dt_s=600.0,
        )


def test_manager_writes_fortran_compatible_netcdf_and_first_step_sample(tmp_path: Path):
    raw = {
        "entries": [
            _entry_raw(entry_id="first", fields=["SpeciesConcVV_A", "SpeciesConcVV_B"]),
            _entry_raw(
                entry_id="average",
                time={"type": "range", "unit": "time_index", "start": 0, "end": 1},
            ),
        ]
    }
    _write_yaml(tmp_path / "obs-20140901.yml", raw)
    manager = _manager(tmp_path)

    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    second = _snapshot(scale=3.0)
    manager.sample(step_start=START + timedelta(minutes=10), time_index=1, snapshot=second)
    manager.close(boundary_time=START + timedelta(minutes=20))

    output = tmp_path / "out-20140901_0000.nc4"
    with netCDF4.Dataset(output) as dataset:
        assert set(dataset.dimensions) == {"entries", "id_chars", "fields", "field_chars", "samples"}
        assert dataset.dimensions["entries"].isunlimited()
        assert dataset.dimensions["fields"].isunlimited()
        assert dataset.dimensions["samples"].isunlimited()
        assert len(dataset.dimensions["id_chars"]) == MAX_ID_LENGTH
        assert len(dataset.dimensions["field_chars"]) == MAX_FIELD_NAME_LENGTH
        assert dataset.variables["id"].dimensions == ("entries", "id_chars")
        assert dataset.variables["field"].dimensions == ("fields", "field_chars")
        assert dataset.variables["sample"].dtype == np.dtype("float32")
        assert dataset.variables["id_index"].dtype == np.dtype("int32")
        assert dataset.variables["sample"].filters()["zlib"]
        assert dataset.variables["sample"].filters()["complevel"] == 1
        assert dataset.variables["id"].chunking() == [256, MAX_ID_LENGTH]
        assert dataset.variables["field"].chunking() == [64, MAX_FIELD_NAME_LENGTH]
        assert dataset.variables["id_index"].chunking() == [16_384]
        assert dataset.variables["field_index"].chunking() == [16_384]
        assert dataset.variables["sample"].chunking() == [16_384]
        assert dataset.variables["sample"].description == "sample of the id and field"
        assert _decode_rows(dataset.variables["id"][:]) == ["first"]
        assert _decode_rows(dataset.variables["field"][:]) == ["SpeciesConcVV_A", "SpeciesConcVV_B"]
        np.testing.assert_array_equal(dataset.variables["id_index"][:], np.array([1, 1]))
        np.testing.assert_array_equal(dataset.variables["field_index"][:], np.array([1, 2]))
        np.testing.assert_allclose(dataset.variables["sample"][:], np.array([1.0, 10.0], dtype=np.float32))

    with netCDF4.Dataset(tmp_path / "out-20140901_0010.nc4") as dataset:
        assert _decode_rows(dataset.variables["id"][:]) == ["average"]
        assert _decode_rows(dataset.variables["field"][:]) == ["SpeciesConcVV_A"]
        np.testing.assert_array_equal(dataset.variables["id_index"][:], np.array([1]))
        np.testing.assert_array_equal(dataset.variables["field_index"][:], np.array([1]))
        np.testing.assert_allclose(dataset.variables["sample"][:], np.array([2.0], dtype=np.float32))


def test_science_writer_stages_bounded_batches_and_flushes_remainder_on_close(
    tmp_path: Path,
    monkeypatch,
):
    monkeypatch.setattr(obsoperator_writer, "SCIENCE_STAGE_ENTRIES", 2)
    output = tmp_path / "staged.nc4"
    writer = obsoperator_writer._ObsOperatorNetCDFWriter(output)
    path = _write_yaml(
        tmp_path / "obs.yml",
        {
            "entries": [
                _entry_raw(entry_id="one", fields=["SpeciesConcVV_A", "SpeciesConcVV_B"]),
                _entry_raw(entry_id="two", fields="SpeciesConcVV_B"),
                _entry_raw(entry_id="three", fields=["SpeciesConcVV_C", "SpeciesConcVV_A"]),
            ]
        },
    )
    state = obsoperator_input._load_obsoperator_array_state(
        path,
        tracer_names=("A", "B", "C"),
        grid=_grid(),
        simulation_start=START,
        transport_dt_s=600.0,
    )
    state.accumulator[:] = [1.0, 2.0, 3.0, 4.0, 5.0]

    writer.write_completed(_completed_batch_for_entry(state, 0))
    assert not output.exists()
    writer.write_completed(_completed_batch_for_entry(state, 1))
    assert output.exists()
    writer.write_completed(_completed_batch_for_entry(state, 2))
    writer.close()

    with netCDF4.Dataset(output) as dataset:
        assert _decode_rows(dataset.variables["id"][:]) == ["one", "two", "three"]
        assert _decode_rows(dataset.variables["field"][:]) == [
            "SpeciesConcVV_A",
            "SpeciesConcVV_B",
            "SpeciesConcVV_C",
        ]
        np.testing.assert_array_equal(dataset.variables["id_index"][:], [1, 1, 2, 3, 3])
        np.testing.assert_array_equal(dataset.variables["field_index"][:], [1, 2, 2, 3, 1])
        np.testing.assert_array_equal(dataset.variables["sample"][:], [1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.mark.skipif(
    not getattr(netCDF4, "__has_blosc_support__", False),
    reason="netCDF4 Blosc filter plugin is unavailable",
)
def test_science_writer_supports_blosc_zstd(tmp_path: Path):
    output = tmp_path / "blosc-obspack.nc4"
    writer = obsoperator_writer._ObsOperatorNetCDFWriter(
        output,
        compression=OutputCompressionConfig(
            algorithm="blosc_zstd",
            level=1,
            shuffle=True,
        ),
    )
    writer.write_completed(
        CompletedObsBatch(
            ids=("sample",),
            field_names=("SpeciesConcVV_A",),
            entry_field_start=np.array([0], dtype=np.int64),
            entry_field_count=np.array([1], dtype=np.int64),
            samples=np.array([2.5], dtype=np.float64),
        )
    )
    writer.close()

    with netCDF4.Dataset(output) as dataset:
        assert dataset.variables["sample"].filters()["blosc"] == {
            "compressor": "blosc_zstd",
            "shuffle": 1,
        }
        np.testing.assert_array_equal(
            dataset.variables["sample"][:],
            np.array([2.5], dtype=np.float32),
        )


def test_science_writer_keeps_pending_registry_state_after_failed_flush(tmp_path: Path):
    class FakeVariable:
        def __init__(self, *, fail_once: bool = False) -> None:
            self.fail_once = fail_once
            self.writes = 0

        def __setitem__(self, key, value) -> None:
            self.writes += 1
            if self.fail_once:
                self.fail_once = False
                raise OSError("simulated NetCDF write failure")

    output = tmp_path / "transactional.nc4"
    writer = obsoperator_writer._ObsOperatorNetCDFWriter(output)
    path = _write_yaml(
        tmp_path / "obs.yml",
        {"entries": [_entry_raw(entry_id="one", fields="SpeciesConcVV_A")]},
    )
    state = _load(path)
    state.accumulator[:] = 3.0
    writer.write_completed(_completed_batch_for_entry(state, 0))
    variables = {
        "field": FakeVariable(),
        "id": FakeVariable(),
        "id_index": FakeVariable(),
        "field_index": FakeVariable(),
        "sample": FakeVariable(fail_once=True),
    }
    writer._dataset = SimpleNamespace(variables=variables)

    with pytest.raises(OSError, match="simulated"):
        writer.flush()

    assert writer._field_indices == {}
    assert writer._field_names == []
    assert writer._entry_index == 0
    assert writer._sample_index == 0
    assert writer._pending_entry_count == 1
    assert writer._pending_samples == 1

    writer.flush()

    assert writer._field_indices == {"SpeciesConcVV_A": 1}
    assert writer._field_names == ["SpeciesConcVV_A"]
    assert writer._entry_index == 1
    assert writer._sample_index == 1
    assert writer._pending_batches == []


def test_manager_rotates_cross_day_entries_to_new_output(tmp_path: Path):
    first_day = _entry_raw(
        entry_id="cross-day",
        time={"type": "range", "unit": "time_index", "start": 0, "end": 1},
    )
    second_day = _entry_raw(
        entry_id="second-day",
        time={"type": "point", "unit": "time_index", "time": 1},
    )
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [first_day]})
    _write_yaml(tmp_path / "obs-20140902.yml", {"entries": [second_day]})
    manager = _manager(tmp_path, dt_s=86400.0)

    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.sample(step_start=START + timedelta(days=1), time_index=1, snapshot=_snapshot(scale=3.0))
    manager.close(boundary_time=START + timedelta(days=2))

    assert not (tmp_path / "out-20140901_0000.nc4").exists()
    with netCDF4.Dataset(tmp_path / "out-20140902_0000.nc4") as dataset:
        assert _decode_rows(dataset.variables["id"][:]) == ["cross-day", "second-day"]
        np.testing.assert_allclose(dataset.variables["sample"][:], np.array([2.0, 3.0], dtype=np.float32))


def test_manager_compacts_completion_cursor_before_daily_merge(tmp_path: Path):
    _write_yaml(
        tmp_path / "obs-20140901.yml",
        {
            "entries": [
                _entry_raw(
                    entry_id="completed-first-day",
                    time={"type": "point", "unit": "time_index", "time": 0},
                ),
                _entry_raw(
                    entry_id="carried",
                    time={"type": "range", "unit": "time_index", "start": 0, "end": 1},
                ),
            ]
        },
    )
    _write_yaml(
        tmp_path / "obs-20140902.yml",
        {
            "entries": [
                _entry_raw(
                    entry_id="second-day",
                    time={"type": "point", "unit": "time_index", "time": 1},
                )
            ]
        },
    )
    manager = _manager(tmp_path, dt_s=86400.0)

    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    assert manager._plan.first_unexpired == 1
    manager.sample(
        step_start=START + timedelta(days=1),
        time_index=1,
        snapshot=_snapshot(scale=3.0),
    )
    manager.close(boundary_time=START + timedelta(days=2))

    with netCDF4.Dataset(tmp_path / "out-20140901_0000.nc4") as dataset:
        assert _decode_rows(dataset.variables["id"][:]) == ["completed-first-day"]
    with netCDF4.Dataset(tmp_path / "out-20140902_0000.nc4") as dataset:
        assert _decode_rows(dataset.variables["id"][:]) == ["carried", "second-day"]


def test_manager_defers_output_selection_while_daily_input_is_unchanged(
    tmp_path: Path,
):
    manager = _manager(tmp_path)
    first = START
    second = START + timedelta(minutes=10)

    manager._initialize_for_date(first)
    first_input = manager._previous_input_path
    manager._initialize_for_date(second)

    assert manager._previous_input_path == first_input
    assert manager._current_output_path is None
    manager.close(boundary_time=second)


def test_manager_daily_plan_install_is_atomic_and_retryable(tmp_path: Path):
    active_path = _write_yaml(
        tmp_path / "active.yml",
        {
            "entries": [
                _entry_raw(
                    entry_id="active",
                    time={"type": "range", "unit": "time_index", "start": 0, "end": 2},
                )
            ]
        },
    )
    manager = _manager(tmp_path)
    active_plan = _load(active_path)
    active_plan.accumulator[:] = 3.0
    manager._plan = active_plan

    daily_path = tmp_path / "obs-20140901.yml"
    _write_yaml(daily_path, {"entries": [_entry_raw(fields="SpeciesConcVV_MISSING")]})
    with pytest.raises(ValueError, match="unknown tracer"):
        manager._initialize_for_date(START)

    assert manager._plan is active_plan
    assert manager._previous_input_path is None
    np.testing.assert_array_equal(manager._plan.accumulator, [3.0])

    _write_yaml(
        daily_path,
        {
            "entries": [
                _entry_raw(
                    entry_id="incoming",
                    time={"type": "point", "unit": "time_index", "time": 1},
                )
            ]
        },
    )
    manager._initialize_for_date(START)

    assert manager._plan.ids == ("incoming", "active")
    assert manager._previous_input_path == daily_path
    np.testing.assert_array_equal(manager._plan.accumulator, [0.0, 3.0])
    manager.close(boundary_time=START)


def test_manager_skips_missing_day_and_restarts_incomplete_entry_without_partial_output(tmp_path: Path):
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.close(boundary_time=START + timedelta(minutes=10))
    assert not list(tmp_path.glob("out-*.nc4"))

    incomplete = _entry_raw(
        entry_id="partial",
        time={"type": "range", "unit": "time_index", "start": 0, "end": 5, "weights": "equal"},
    )
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [incomplete]})
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.close(boundary_time=START + timedelta(minutes=10))
    assert not list(tmp_path.glob("out-*.nc4"))
    assert (tmp_path / "restart-20140901_001000.nc4").is_file()


@pytest.mark.parametrize(("weighting", "expected"), [("normalized", 2.0), ("equal", 6.0)])
def test_restart_continues_accumulator_without_partial_output_or_final_division(
    tmp_path: Path,
    weighting: str,
    expected: float,
):
    entry = _entry_raw(
        entry_id="continued",
        fields=["SpeciesConcVV_A", "SpeciesConcVV_B"],
        time={"type": "range", "unit": "time_index", "start": 0, "end": 2, "weights": weighting},
    )
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})

    first = _manager(tmp_path)
    first.sample(step_start=START, time_index=0, snapshot=_snapshot(scale=1.0))
    first.close(boundary_time=START + timedelta(minutes=10))
    (tmp_path / "obs-20140901.yml").unlink()
    assert not list(tmp_path.glob("out-*.nc4"))

    first_restart = tmp_path / "restart-20140901_001000.nc4"
    with netCDF4.Dataset(first_restart) as dataset:
        expected_first = 1.0 / 3.0 if weighting == "normalized" else 1.0
        np.testing.assert_array_equal(
            dataset.variables["accumulator"][:],
            np.array([expected_first, 10.0 * expected_first], dtype=np.float64),
        )
        np.testing.assert_array_equal(
            dataset.variables["time_operator_bounds_us"][:],
            np.array([[_time_us(START + timedelta(minutes=10)), _time_us(START + timedelta(minutes=30))]]),
        )

    second = _manager(tmp_path, start=START + timedelta(minutes=10))
    second.sample(step_start=START + timedelta(minutes=10), time_index=0, snapshot=_snapshot(scale=2.0))
    second.close(boundary_time=START + timedelta(minutes=20))
    assert not list(tmp_path.glob("out-*.nc4"))

    third = _manager(tmp_path, start=START + timedelta(minutes=20))
    third.sample(step_start=START + timedelta(minutes=20), time_index=0, snapshot=_snapshot(scale=3.0))
    temporal_weights = [1.0 / 3.0] * 3 if weighting == "normalized" else [1.0] * 3
    expected_float64 = np.zeros(2, dtype=np.float64)
    for scale, weight in zip((1.0, 2.0, 3.0), temporal_weights, strict=True):
        expected_float64 += weight * np.array([scale, 10.0 * scale], dtype=np.float64)
    assert third._writer is not None
    np.testing.assert_array_equal(third._writer._pending_batches[0].samples, expected_float64)
    third.close(boundary_time=START + timedelta(minutes=30))

    with netCDF4.Dataset(tmp_path / "out-20140901_0020.nc4") as dataset:
        assert _decode_rows(dataset.variables["id"][:]) == ["continued"]
        np.testing.assert_allclose(
            dataset.variables["sample"][:],
            np.array([expected, 10.0 * expected], dtype=np.float32),
        )
    with netCDF4.Dataset(tmp_path / "restart-20140901_003000.nc4") as dataset:
        assert len(dataset.dimensions["entries"]) == 0


def test_per_entry_operator_classes_and_compatibility_functions_are_removed():
    for name in (
        "ObsOperatorEntry",
        "TimeOperator",
        "HorizontalOperator",
        "VerticalOperator",
        "load_obsoperator_entries",
        "sample_obsoperator_entry",
    ):
        assert not hasattr(obsoperator_module, name)


def test_restart_schema_preserves_exact_operator_before_first_sample(tmp_path: Path):
    entry = _entry_raw(
        entry_id="exact",
        fields="SpeciesConcVV_B",
        time={"type": "point", "unit": "time_index", "time": 1},
    )
    entry["horizontal_operator"] = {
        "type": "box",
        "unit": "grid_index",
        "longitude_start": 1,
        "longitude_end": 2,
        "latitude_start": 1,
        "latitude_end": 3,
        "weights": "normalized_area",
    }
    entry["vertical_operator"] = {
        "type": "exact",
        "unit": "pressure_level",
        "values": [1, 3],
        "weights": [0.25, 0.75],
    }
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.close(boundary_time=START + timedelta(minutes=10))

    path = tmp_path / "restart-20140901_001000.nc4"
    with netCDF4.Dataset(path) as dataset:
        assert dataset.format == "Wombat ObsOperator restart"
        assert dataset.format_version == 3
        assert dataset.restart_time_us == _time_us(START + timedelta(minutes=10))
        assert dataset.transport_timestep_seconds == 600.0
        assert len(dataset.grid_signature) == 64
        assert set(dataset.dimensions) == {
            "entries", "fields", "accumulators", "time_operators", "horizontal_operators",
            "vertical_operators", "id_chars", "field_chars", "bound", "horizontal_dimension",
        }
        assert dataset.variables["accumulator"].dtype == np.dtype("float64")
        assert dataset.variables["time_operator_bounds_us"].dtype == np.dtype("int64")
        assert dataset.variables["time_operator_weight"].dtype == np.dtype("float64")
        assert dataset.variables["accumulator"].filters()["zlib"]
        assert _decode_rows(dataset.variables["id"][:]) == ["exact"]
        assert _decode_rows(dataset.variables["field_name"][:]) == ["SpeciesConcVV_B"]
        np.testing.assert_array_equal(
            dataset.variables["horizontal_operator_bounds"][:], np.array([[[0, 3], [0, 2]]])
        )
        np.testing.assert_array_equal(dataset.variables["vertical_operator_bounds"][:], [[1.0, 1.0], [3.0, 3.0]])
        np.testing.assert_array_equal(dataset.variables["vertical_weight"][:], np.array([0.25, 0.75]))


def test_restart_v2_is_explicitly_rejected(tmp_path: Path):
    entry = _entry_raw(
        time={"type": "range", "unit": "time_index", "start": 0, "end": 1}
    )
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.close(boundary_time=START + timedelta(minutes=10))
    restart = tmp_path / "restart-20140901_001000.nc4"
    with netCDF4.Dataset(restart, "r+") as dataset:
        dataset.format_version = np.int32(2)

    with pytest.raises(ValueError, match="version 3 is required"):
        _manager(tmp_path, start=START + timedelta(minutes=10), restart_file=restart.name)


@pytest.mark.parametrize(
    "vertical",
    [
        {"type": "point", "unit": "pressure_level", "value": 1},
        {"type": "range", "unit": "pressure_level", "start": 1, "end": 3, "weights": "equal"},
        {"type": "range", "unit": "pressure_level", "start": 1, "end": 3, "weights": "normalized"},
        {"type": "range", "unit": "pressure", "start": 100.0, "end": 900.0, "weights": "pressure"},
        {
            "type": "range",
            "unit": "pressure",
            "start": 100.0,
            "end": 900.0,
            "weights": "normalized_pressure",
        },
        {"type": "range", "unit": "altitude", "start": 0.0, "end": 1000.0, "weights": "normalized"},
        {"type": "exact", "unit": "pressure", "values": [900.0, 500.0], "weights": [0.25, 0.75]},
        {"type": "exact", "unit": "altitude", "values": [0.0, 1000.0], "weights": [0.5, 0.5]},
    ],
)
def test_restart_round_trip_preserves_vertical_operator_modes(tmp_path: Path, vertical: dict):
    entry = _entry_raw(time={"type": "point", "unit": "time_index", "time": 1})
    entry["vertical_operator"] = vertical
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    expected = _sample_state(_load(tmp_path / "obs-20140901.yml"), _snapshot(), _grid())[0, :1]

    first = _manager(tmp_path)
    first.sample(step_start=START, time_index=0, snapshot=_snapshot())
    first.close(boundary_time=START + timedelta(minutes=10))
    (tmp_path / "obs-20140901.yml").unlink()
    second = _manager(tmp_path, start=START + timedelta(minutes=10))
    second.sample(step_start=START + timedelta(minutes=10), time_index=0, snapshot=_snapshot())
    second.close(boundary_time=START + timedelta(minutes=20))

    with netCDF4.Dataset(tmp_path / "out-20140901_0010.nc4") as dataset:
        np.testing.assert_allclose(dataset.variables["sample"][:], expected.astype(np.float32))


@pytest.mark.parametrize("weighting", ["area", "normalized_area", "normalized", "equal"])
def test_restart_round_trip_preserves_horizontal_weighting_modes(tmp_path: Path, weighting: str):
    entry = _entry_raw(time={"type": "point", "unit": "time_index", "time": 1})
    entry["horizontal_operator"] = {
        "type": "box",
        "unit": "grid_index",
        "longitude_start": 1,
        "longitude_end": 2,
        "latitude_start": 1,
        "latitude_end": 2,
        "weights": weighting,
    }
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    expected = _sample_state(
        _load(tmp_path / "obs-20140901.yml"),
        _snapshot(horizontal_gradient=True),
        _grid(),
    )[0, :1]

    first = _manager(tmp_path)
    first.sample(step_start=START, time_index=0, snapshot=_snapshot())
    first.close(boundary_time=START + timedelta(minutes=10))
    (tmp_path / "obs-20140901.yml").unlink()
    second = _manager(tmp_path, start=START + timedelta(minutes=10))
    second.sample(
        step_start=START + timedelta(minutes=10),
        time_index=0,
        snapshot=_snapshot(horizontal_gradient=True),
    )
    second.close(boundary_time=START + timedelta(minutes=20))

    with netCDF4.Dataset(tmp_path / "out-20140901_0010.nc4") as dataset:
        np.testing.assert_allclose(dataset.variables["sample"][:], expected.astype(np.float32))


def test_restart_resumes_cross_midnight_entry_in_completion_day_output(tmp_path: Path):
    entry = _entry_raw(
        entry_id="cross-midnight",
        time={"type": "range", "unit": "time_index", "start": 0, "end": 1},
    )
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    first = _manager(tmp_path, dt_s=86400.0)
    first.sample(step_start=START, time_index=0, snapshot=_snapshot())
    first.close(boundary_time=START + timedelta(days=1))
    assert not list(tmp_path.glob("out-*.nc4"))

    second = _manager(tmp_path, start=START + timedelta(days=1), dt_s=86400.0)
    second.sample(step_start=START + timedelta(days=1), time_index=0, snapshot=_snapshot(scale=3.0))
    second.close(boundary_time=START + timedelta(days=2))
    with netCDF4.Dataset(tmp_path / "out-20140902_0000.nc4") as dataset:
        np.testing.assert_allclose(dataset.variables["sample"][:], np.array([2.0], dtype=np.float32))


def test_restart_rejects_duplicate_id_from_daily_input(tmp_path: Path):
    entry = _entry_raw(
        entry_id="continued",
        time={"type": "range", "unit": "time_index", "start": 0, "end": 1},
    )
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    first = _manager(tmp_path)
    first.sample(step_start=START, time_index=0, snapshot=_snapshot())
    first.close(boundary_time=START + timedelta(minutes=10))
    second = _manager(tmp_path, start=START + timedelta(minutes=10))
    with pytest.raises(ValueError, match="duplicate active ObsOperator id 'continued'"):
        second.sample(step_start=START + timedelta(minutes=10), time_index=0, snapshot=_snapshot())


def test_restart_rejects_incompatible_boundary_timestep_grid_and_fields(tmp_path: Path):
    entry = _entry_raw(
        entry_id="continued",
        time={"type": "range", "unit": "time_index", "start": 0, "end": 2},
    )
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.close(boundary_time=START + timedelta(minutes=10))
    restart = "restart-20140901_001000.nc4"

    with pytest.raises(ValueError, match="timestep changed"):
        _manager(tmp_path, start=START + timedelta(minutes=10), dt_s=300.0, restart_file=restart)
    changed_grid = _grid()
    changed_grid.area_m2[0, 0] += 1.0
    with pytest.raises(ValueError, match="grid changed"):
        _manager(tmp_path, start=START + timedelta(minutes=10), grid=changed_grid, restart_file=restart)
    with pytest.raises(ValueError, match="does not match simulation start"):
        _manager(tmp_path, start=START + timedelta(minutes=20), restart_file=restart)
    with pytest.raises(ValueError, match="missing field"):
        _manager(
            tmp_path,
            start=START + timedelta(minutes=10),
            tracer_names=("B",),
            restart_file=restart,
        )


def test_restart_maps_fields_by_name_across_tracer_reordering_and_additions(tmp_path: Path):
    entry = _entry_raw(
        entry_id="continued",
        fields=["SpeciesConcVV_A", "SpeciesConcVV_B"],
        time={"type": "range", "unit": "time_index", "start": 0, "end": 1},
    )
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.close(boundary_time=START + timedelta(minutes=10))

    restored = _manager(
        tmp_path,
        start=START + timedelta(minutes=10),
        tracer_names=("B", "EXTRA", "A"),
        restart_file="restart-20140901_001000.nc4",
    )
    np.testing.assert_array_equal(_entry_field_indices(restored._plan, 0), np.array([2, 0]))


def test_restart_missing_policy_and_corrupt_offsets(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="restart missing"):
        _manager(tmp_path, restart_missing="error")

    entry = _entry_raw(
        time={"type": "range", "unit": "time_index", "start": 0, "end": 1},
    )
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.close(boundary_time=START + timedelta(minutes=10))
    restart_path = tmp_path / "restart-20140901_001000.nc4"
    with netCDF4.Dataset(restart_path, "r+") as dataset:
        dataset.variables["entry_field_start"][0] = 1
    with pytest.raises(ValueError, match="invalid contiguous field offsets"):
        _manager(
            tmp_path,
            start=START + timedelta(minutes=10),
            restart_file=restart_path.name,
        )


@pytest.mark.parametrize("variable", ["vertical_operator_bounds", "vertical_weight"])
def test_restart_and_fresh_input_share_nonfinite_vertical_validation(
    tmp_path: Path,
    variable: str,
):
    entry = _entry_raw(
        time={"type": "range", "unit": "time_index", "start": 0, "end": 1},
    )
    entry["vertical_operator"] = {
        "type": "exact",
        "unit": "altitude",
        "values": [10.0],
        "weights": [1.0],
    }
    _write_yaml(tmp_path / "obs-20140901.yml", {"entries": [entry]})
    manager = _manager(tmp_path)
    manager.sample(step_start=START, time_index=0, snapshot=_snapshot())
    manager.close(boundary_time=START + timedelta(minutes=10))
    restart_path = tmp_path / "restart-20140901_001000.nc4"
    with netCDF4.Dataset(restart_path, "r+") as dataset:
        dataset.variables[variable][0] = np.nan

    with pytest.raises(ValueError, match="vertical"):
        _manager(
            tmp_path,
            start=START + timedelta(minutes=10),
            restart_file=restart_path.name,
        )


def test_local_geos_chem_obsoperator_output_parity_if_available():
    gc_path = os.environ.get("WOMBAT_GC_OBSOPERATOR_OUTPUT")
    wombat_path = os.environ.get("WOMBAT_OBSOPERATOR_OUTPUT")
    if not gc_path or not wombat_path or not Path(gc_path).is_file() or not Path(wombat_path).is_file():
        pytest.skip(
            "set WOMBAT_GC_OBSOPERATOR_OUTPUT and WOMBAT_OBSOPERATOR_OUTPUT to matching local NetCDF outputs"
        )

    with netCDF4.Dataset(gc_path) as expected, netCDF4.Dataset(wombat_path) as actual:
        assert list(actual.dimensions) == list(expected.dimensions)
        assert list(actual.variables) == list(expected.variables)
        for name in expected.variables:
            expected_variable = expected.variables[name]
            actual_variable = actual.variables[name]
            assert actual_variable.dimensions == expected_variable.dimensions
            assert actual_variable.dtype == expected_variable.dtype
            assert actual_variable.filters() == expected_variable.filters()
            assert actual_variable.ncattrs() == expected_variable.ncattrs()
            for attribute in expected_variable.ncattrs():
                assert getattr(actual_variable, attribute) == getattr(expected_variable, attribute)
        expected_samples = sorted(_obsoperator_output_samples(expected))
        actual_samples = sorted(_obsoperator_output_samples(actual))
        expected_keys = [row[:2] for row in expected_samples]
        actual_keys = [row[:2] for row in actual_samples]
        assert actual_keys == expected_keys
        expected_values = np.asarray([row[2] for row in expected_samples])
        actual_values = np.asarray([row[2] for row in actual_samples])
        close = np.isclose(actual_values, expected_values, rtol=1.0e-6, atol=1.0e-12)
        if not np.all(close):
            absolute_error = np.abs(actual_values - expected_values)
            worst = np.argsort(absolute_error)[-5:][::-1]
            details = "; ".join(
                f"{expected_keys[index]!r}: GC={expected_values[index]:.9g}, "
                f"Wombat={actual_values[index]:.9g}, abs={absolute_error[index]:.3g}"
                for index in worst
            )
            pytest.fail(
                f"{np.count_nonzero(~close)}/{len(expected_keys)} canonical ObsOperator samples differ; "
                f"max abs error={np.max(absolute_error):.3g}; worst: {details}"
            )


def test_obsoperator_output_samples_preserve_duplicate_rows():
    id_chars = np.zeros((1, 3), dtype="S1")
    id_chars[0] = np.frombuffer(b"dup", dtype="S1")
    field_chars = np.zeros((1, 5), dtype="S1")
    field_chars[0] = np.frombuffer(b"field", dtype="S1")
    dataset = SimpleNamespace(
        variables={
            "id": id_chars,
            "field": field_chars,
            "id_index": np.array([1, 1], dtype=np.int32),
            "field_index": np.array([1, 1], dtype=np.int32),
            "sample": np.array([2.0, 3.0], dtype=np.float64),
        }
    )

    assert _obsoperator_output_samples(dataset) == [
        ("dup", "field", 2.0),
        ("dup", "field", 3.0),
    ]


def test_local_daily_input_contains_restartable_cross_day_entries_if_available(tmp_path: Path):
    input_dir = os.environ.get("WOMBAT_OBSOPERATOR_INPUT_DIR")
    if not input_dir:
        pytest.skip("set WOMBAT_OBSOPERATOR_INPUT_DIR to the directory containing real daily gzip inputs")
    path = Path(input_dir) / "obsoperator-20140901.yml.gz"
    if not path.is_file():
        pytest.skip(f"local ObsOperator input is unavailable: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        raw = read_yaml(handle)
    cross_day = [
        entry
        for entry in raw["entries"]
        if entry.get("time_operator", {}).get("type") == "range"
        and entry["time_operator"].get("end", [None])[0] == 20140902
    ]
    assert cross_day
    subset = _write_yaml(tmp_path / "cross-day.yml", {"entries": cross_day[:10]})
    state = obsoperator_input._load_obsoperator_array_state(
        subset,
        tracer_names=("CO2",),
        grid=_global_grid(),
        simulation_start=START,
        transport_dt_s=600.0,
    )
    assert state.entry_count
    assert all(
        state.time_operator_bounds_us[_entry_time_slice(state, entry_index)][-1, 1]
        > _time_us(START + timedelta(days=1))
        for entry_index in range(state.entry_count)
    )


def _manager(
    tmp_path: Path,
    *,
    start: datetime = START,
    dt_s: float = 600.0,
    tracer_names: tuple[str, ...] = ("A", "B"),
    grid: TransportGrid | None = None,
    restart_file: str = "restart-YYYYMMDD_hhmmss.nc4",
    restart_missing: str = "ignore",
) -> ObsOperatorManager:
    return ObsOperatorManager(
        root=tmp_path,
        config=ObsOperatorConfig(
            activate=True,
            input_file="obs-YYYYMMDD.yml",
            output_file="out-YYYYMMDD_hhmm.nc4",
            restart_file=restart_file,
            restart_missing=restart_missing,
        ),
        start=start,
        transport_dt_s=dt_s,
        tracer_names=tracer_names,
        grid=grid or _grid(),
    )


def _load(path: Path):
    return obsoperator_input._load_obsoperator_array_state(
        path,
        tracer_names=("A", "B"),
        grid=_grid(),
        simulation_start=START,
        transport_dt_s=600.0,
    )


def _entry_field_slice(state, entry_index: int) -> slice:
    start = int(state.entry_field_start[entry_index])
    return slice(start, start + int(state.entry_field_count[entry_index]))


def _entry_field_indices(state, entry_index: int) -> np.ndarray:
    return state.field_tracer[_entry_field_slice(state, entry_index)]


def _entry_time_slice(state, entry_index: int) -> slice:
    start = int(state.time_operator_start[entry_index])
    return slice(start, start + int(state.time_operator_count[entry_index]))


def _entry_time_indices(state, entry_index: int) -> np.ndarray:
    bounds = state.time_operator_bounds_us[_entry_time_slice(state, entry_index)]
    values = []
    for start, end in bounds:
        values.extend(range((start - _time_us(START)) // (600 * 1_000_000), (end - _time_us(START)) // (600 * 1_000_000)))
    return np.asarray(values, dtype=np.int64)


def _entry_time_weights(state, entry_index: int) -> np.ndarray:
    bounds = state.time_operator_bounds_us[_entry_time_slice(state, entry_index)]
    weights = state.time_operator_weight[_entry_time_slice(state, entry_index)]
    result = []
    for (start, end), weight in zip(bounds, weights, strict=True):
        result.extend([weight] * ((end - start) // (600 * 1_000_000)))
    return np.asarray(result, dtype=np.float64)


def _manager_accumulators(manager: ObsOperatorManager) -> dict[str, np.ndarray]:
    state = manager._plan
    return {
        state.ids[entry_index]: state.accumulator[
            state.field_to_accumulator[_entry_field_slice(state, entry_index)]
        ].copy()
        for entry_index in range(state.entry_count)
    }


def _completed_batch_for_entry(state, entry_index: int) -> CompletedObsBatch:
    field_slice = _entry_field_slice(state, entry_index)
    count = int(state.entry_field_count[entry_index])
    return CompletedObsBatch(
        ids=(state.ids[entry_index],),
        field_names=state.field_names[field_slice],
        entry_field_start=np.array([0], dtype=np.int64),
        entry_field_count=np.array([count], dtype=np.int32),
        samples=state.accumulator[state.field_to_accumulator[field_slice]].copy(),
    )


def _sample_plan_range(
    plan,
    snapshot: OutputSnapshot,
    grid: TransportGrid,
    start_block: int,
    end_block: int,
    scratch: np.ndarray,
) -> None:
    state_bottom = np.asarray(
        snapshot.state.block_data[0, :, ::-1, :, :, :], dtype=np.float64
    )
    obsoperator_sampling._sample_obs_plan_block_range_kernel(
        state_bottom,
        snapshot.state.block_width,
        start_block,
        end_block,
        int(plan.time_operator_bounds_us[0, 0]),
        np.asarray(snapshot.forcing.wet_surface_pressure_hpa[0], dtype=np.float64),
        np.asarray(snapshot.forcing.specific_humidity_kg_kg[0], dtype=np.float64),
        np.asarray(snapshot.forcing.temperature_k[0], dtype=np.float64),
        grid.area_m2,
        grid.hyai_hpa,
        grid.hybi,
        0,
        plan.entry_field_start,
        plan.entry_field_count,
        plan.field_tracer,
        plan.field_to_accumulator,
        plan.time_operator_start,
        plan.time_operator_count,
        plan.time_operator_bounds_us,
        plan.time_operator_weight,
        plan.horizontal_operator_start,
        plan.horizontal_operator_count,
        plan.horizontal_operator_bounds,
        plan.horizontal_weight_type,
        plan.horizontal_weight,
        plan.horizontal_normalization,
        plan.vertical_operator_start,
        plan.vertical_operator_count,
        plan.vertical_operator_type,
        plan.vertical_operator_unit,
        plan.vertical_operator_bounds,
        plan.vertical_weight_type,
        plan.vertical_weight,
        scratch,
        plan.accumulator,
    )


def _sample_state(state, snapshot: OutputSnapshot, grid: TransportGrid) -> np.ndarray:
    max_fields = int(np.max(state.entry_field_count, initial=0))
    samples = np.zeros((state.entry_count, max_fields), dtype=np.float64)
    state_bottom = np.asarray(
        snapshot.state.block_data[0, :, ::-1, :, :, :], dtype=np.float64
    )
    accumulator = np.zeros_like(state.accumulator)
    bounds = np.empty_like(state.time_operator_bounds_us)
    bounds[:, 0] = 0
    bounds[:, 1] = np.iinfo(np.int64).max
    weights = np.ones_like(state.time_operator_weight)
    scratch = np.empty(state_bottom.shape[0] * snapshot.state.block_width)
    obsoperator_sampling._sample_obs_plan_block_range_kernel(
            state_bottom, snapshot.state.block_width, 0, state_bottom.shape[0], 0,
            np.asarray(snapshot.forcing.wet_surface_pressure_hpa[0], dtype=np.float64),
            np.asarray(snapshot.forcing.specific_humidity_kg_kg[0], dtype=np.float64),
            np.asarray(snapshot.forcing.temperature_k[0], dtype=np.float64), grid.area_m2,
            grid.hyai_hpa, grid.hybi, 0, state.entry_field_start, state.entry_field_count,
            state.field_tracer, state.field_to_accumulator, state.time_operator_start,
            state.time_operator_count, bounds, weights, state.horizontal_operator_start,
            state.horizontal_operator_count, state.horizontal_operator_bounds,
            state.horizontal_weight_type, state.horizontal_weight, state.horizontal_normalization,
            state.vertical_operator_start,
            state.vertical_operator_count, state.vertical_operator_type, state.vertical_operator_unit,
            state.vertical_operator_bounds, state.vertical_weight_type, state.vertical_weight, scratch, accumulator,
        )
    for entry_index in range(state.entry_count):
        field_slice = _entry_field_slice(state, entry_index)
        count = int(state.entry_field_count[entry_index])
        samples[entry_index, :count] = accumulator[state.field_to_accumulator[field_slice]]
    return samples


def _grid() -> TransportGrid:
    lat = np.array([-45.0, 0.0, 45.0])
    lon = np.array([-180.0, -90.0, 0.0, 90.0])
    area = np.arange(1, lat.size * lon.size + 1, dtype=np.float64).reshape(lat.size, lon.size)
    return TransportGrid(
        lat_deg=lat,
        lon_deg=lon,
        lev=np.array([1.0, 2.0, 3.0]),
        area_m2=area,
        hyai_hpa=np.array([1000.0, 700.0, 300.0, 1.0]),
        hybi=np.zeros(4),
        template_path=Path("unused.nc4"),
    )


def _global_grid() -> TransportGrid:
    lat = np.concatenate(([-89.5], np.arange(-88.0, 90.0, 2.0), [89.5]))
    lon = np.arange(-180.0, 180.0, 2.5)
    return TransportGrid(
        lat_deg=lat,
        lon_deg=lon,
        lev=np.arange(1.0, 48.0),
        area_m2=np.ones((lat.size, lon.size)),
        hyai_hpa=np.linspace(1000.0, 0.0, 48),
        hybi=np.zeros(48),
        template_path=Path("unused.nc4"),
    )


def _snapshot(*, scale: float = 1.0, horizontal_gradient: bool = False) -> OutputSnapshot:
    grid = _grid()
    nlev, nlat, nlon = grid.shape
    bottom = np.zeros((nlev, nlat, nlon, 2), dtype=np.float64)
    for level in range(nlev):
        bottom[level, :, :, 0] = float(level + 1)
        bottom[level, :, :, 1] = float(10 * (level + 1))
    if horizontal_gradient:
        for lat_index in range(nlat):
            for lon_index in range(nlon):
                bottom[:, lat_index, lon_index, 0] += 10.0 * lon_index + lat_index
    bottom *= scale
    state = TracerField(
        names=("A", "B"),
        data=bottom[::-1][np.newaxis, ...],
        units=("mol mol-1 dry", "mol mol-1 dry"),
        coords={},
    )
    forcing = SimpleNamespace(
        wet_surface_pressure_hpa=np.full((1, nlat, nlon), 1000.0),
        specific_humidity_kg_kg=np.zeros((1, nlev, nlat, nlon)),
        temperature_k=np.full((1, nlev, nlat, nlon), 280.0),
    )
    return OutputSnapshot(
        timestamp=START + timedelta(minutes=10),
        state=state,
        delp_dry_hpa=np.ones((1, nlev, nlat, nlon)),
        forcing=forcing,  # type: ignore[arg-type]
    )


def _entry_raw(
    *,
    entry_id: str = "sample",
    fields="SpeciesConcVV_A",
    time: dict | None = None,
) -> dict:
    return {
        "id": entry_id,
        "fields": fields,
        "time_operator": time or {"type": "point", "unit": "time_index", "time": 0},
        "horizontal_operator": {
            "type": "point",
            "unit": "grid_index",
            "longitude": 1,
            "latitude": 1,
        },
        "vertical_operator": {"type": "point", "unit": "pressure_level", "value": 1},
    }


def _write_yaml(path: Path, raw: dict) -> Path:
    write_yaml(raw, path)
    return path


def _decode_rows(values: np.ndarray) -> list[str]:
    result = []
    for row in values:
        result.append(row.tobytes().split(b"\x00", 1)[0].decode("utf-8"))
    return result


def _filled_chars(values: np.ndarray) -> np.ndarray:
    if np.ma.isMaskedArray(values):
        return values.filled(b"\x00")
    return np.asarray(values)


def _obsoperator_output_samples(dataset: netCDF4.Dataset) -> list[tuple[str, str, float]]:
    ids = _decode_rows(_filled_chars(dataset.variables["id"][:]))
    fields = _decode_rows(_filled_chars(dataset.variables["field"][:]))
    id_index = np.asarray(dataset.variables["id_index"][:], dtype=np.int64) - 1
    field_index = np.asarray(dataset.variables["field_index"][:], dtype=np.int64) - 1
    samples = np.asarray(dataset.variables["sample"][:], dtype=np.float64)
    return [
        (ids[int(id_value)], fields[int(field_value)], float(sample))
        for id_value, field_value, sample in zip(id_index, field_index, samples, strict=True)
    ]


def _time_us(value: datetime) -> int:
    delta = value - datetime(1970, 1, 1)
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
