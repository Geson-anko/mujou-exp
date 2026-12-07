"""Tests for ``exp.saccade.schema``, ``exp.saccade.compose``, and ``exp.saccade.conf``."""

import sys
import sysconfig
from pathlib import Path

import pytest
from hydra import initialize_config_module
from hydra.errors import ConfigCompositionException

from exp.lib.fleet.jobs import compose_configs, make_job
from exp.saccade.compose import CONFIG_MODULE, compose, from_dict, to_dict

REPO = Path(__file__).resolve().parents[2]


class TestPresetsAndValidation:
    @pytest.mark.parametrize(
        (
            "preset",
            "expected_name",
            "expected_static",
            "expected_learner",
            "expected_dur",
        ),
        [
            ("s1", "saccade/s1", 32, "bp", 32000.0),
            ("s2", "saccade/s2", 1, "bp", 48000.0),
            ("s3", "saccade/s3", 1, "pc-alm", 48000.0),
            ("div2k_s1", "saccade/div2k_s1", 32, "bp", 38400.0),
            ("div2k_pc", "saccade/div2k_pc", 32, "pc-alm", 38400.0),
            ("tiny", "saccade/tiny", 1, "bp", 1.6),
        ],
    )
    def test_experiment_presets_compose_with_fleet_fields(
        self,
        preset: str,
        expected_name: str,
        expected_static: int,
        expected_learner: str,
        expected_dur: float,
    ) -> None:
        c = compose([f"+experiment={preset}"])
        assert c.name == expected_name
        assert c.program == "saccade"
        assert c.seed == 0
        assert c.device == "cpu"
        assert c.phase == "explore"
        assert isinstance(c.tags, list)
        assert c.data.static_steps == expected_static
        assert c.model.learner == expected_learner
        assert c.measure.duration == expected_dur
        if preset in ("s3", "div2k_pc"):
            assert c.model.compile_model is False
        elif preset in ("s1", "s2", "div2k_s1"):
            assert c.model.compile_model is True
        if preset in ("div2k_s1", "div2k_pc"):
            assert c.data.source == "div2k"
            assert c.data.src_width == 1280
            assert c.data.src_height == 720
            assert c.data.retention_radius == 32.0
            assert c.data.cutoff_radius == 720.0
            assert c.model.backbone == "spatial_slot"
            assert c.model.d_belief == 1024
            assert c.model.wm_mem_grid == 4
            assert c.model.wm_d_slot == 64
            assert c.measure.posthoc_final is True
            assert c.measure.posthoc_steps == 3000
            assert c.measure.posthoc_train_clips == 800
            assert c.measure.posthoc_eval_clips == 100

    def test_phase_confirm_enables_eval_test(self) -> None:
        c = compose(["+experiment=s1", "phase=confirm"])
        assert c.phase == "confirm"
        assert c.ctl.eval_test is True

    def test_use_trace_validation(self) -> None:
        c = compose(
            [
                "+experiment=tiny",
                "model.use_trace=true",
                "data.chunk_size=1",
                "measure.duration=0.4",
                "measure.ckpt_every=0.4",
            ]
        )
        assert c.model.use_trace is True
        with pytest.raises(ValueError, match="chunk_size=1"):
            compose(["+experiment=tiny", "model.use_trace=true", "data.chunk_size=4"])
        with pytest.raises(ValueError, match="mingru"):
            compose(
                [
                    "+experiment=tiny",
                    "model.use_trace=true",
                    "model.backbone=window_vit",
                    "data.chunk_size=1",
                ]
            )
        with pytest.raises(ValueError, match="compile_model"):
            compose(
                [
                    "+experiment=s2",
                    "model.use_trace=true",
                    "data.chunk_size=1",
                    "model.compile_model=true",
                ]
            )

    def test_pc_alm_learn_interval_validation(self) -> None:
        with pytest.raises(ValueError, match="learn_interval"):
            compose(["+experiment=s3", "time.learn_interval=0.008"])

    def test_duration_must_be_multiple_of_chunk_dt(self) -> None:
        with pytest.raises(ValueError, match="whole number of chunks"):
            compose(
                ["+experiment=s2", "measure.ckpt_every=0.0", "measure.duration=1.7"]
            )

    def test_invalid_choices_and_unknown_key(self) -> None:
        with pytest.raises(ValueError, match="data.policy"):
            compose(["+experiment=tiny", "data.policy=invalid"])
        with pytest.raises(ValueError, match="device"):
            compose(["+experiment=tiny", "device=gpu:0"])
        with pytest.raises(ConfigCompositionException):
            compose(["+experiment=tiny", "model.nonexistent=1"])

    def test_spatial_slot_and_posthoc_validation(self) -> None:
        c = compose(
            [
                "+experiment=div2k_s1",
                "model.wm_mem_grid=2",
                "model.wm_d_slot=128",
                "model.d_belief=512",
            ]
        )
        assert c.model.d_belief == 512

        with pytest.raises(ValueError, match="d_belief"):
            compose(["+experiment=div2k_s1", "model.d_belief=512"])
        with pytest.raises(ValueError, match="wm_slot_sigma"):
            compose(["+experiment=div2k_s1", "model.wm_slot_sigma=0.0"])
        with pytest.raises(ValueError, match="mingru"):
            compose(
                [
                    "+experiment=div2k_pc",
                    "model.use_trace=true",
                    "data.chunk_size=1",
                    "measure.ckpt_every=0.0",
                ]
            )
        with pytest.raises(ValueError, match="posthoc_val_frac"):
            compose(["+experiment=div2k_s1", "measure.posthoc_val_frac=1.0"])
        with pytest.raises(ValueError, match="posthoc_train_clips"):
            compose(["+experiment=div2k_s1", "measure.posthoc_train_clips=0"])


class TestRoundTripAndFleetCompatibility:
    def test_to_dict_from_dict_roundtrip_and_provenance_shape(self) -> None:
        c = compose(["+experiment=s2", "data.policy=roomba", "seed=3"])
        d = to_dict(c)
        assert from_dict(d) == c
        assert d["data"]["tours"]["data_version"] == "saccade-480p"
        assert d["data"]["tours"]["held_out"] == "Zurich"

    def test_from_dict_validates_schema(self) -> None:
        d = to_dict(compose(["+experiment=s1"]))
        d["model"]["learner"] = "unknown"
        with pytest.raises(ValueError, match="model.learner"):
            from_dict(d)

    def test_fleet_compose_configs_and_make_job(self) -> None:
        configs = compose_configs(
            Path(sys.executable),
            REPO,
            [
                ["+experiment=s1"],
                ["+experiment=s2"],
                ["+experiment=s3"],
                ["+experiment=div2k_s1"],
                ["+experiment=div2k_pc"],
            ],
            entry="exp.saccade.main",
        )
        assert len(configs) == 5
        assert [cfg["name"] for cfg in configs] == [
            "saccade/s1",
            "saccade/s2",
            "saccade/s3",
            "saccade/div2k_s1",
            "saccade/div2k_pc",
        ]
        job = make_job(
            batch="dry-test",
            config=configs[0],
            overrides=["+experiment=s1"],
            code={"snap": "0" * 40},
            res={"class": "4090", "ram_gb": 2.0, "gpu_mem_gb": 2.0},
            entry="exp.saccade.main",
        )
        assert job["program"] == "saccade"
        assert job["entry"] == "exp.saccade.main"

    def test_repeated_compose_after_left_open_hydra(self) -> None:
        initialize_config_module(config_module=CONFIG_MODULE, version_base="1.3")
        assert compose(["+experiment=s1"]).name == "saccade/s1"
        assert compose(["+experiment=s2"]).name == "saccade/s2"

    def test_vision_run_schema_does_not_collide_with_saccade_compose(self) -> None:
        import exp.vision.schema  # noqa: F401  (overwrites "run_schema" in ConfigStore)

        c = compose(["+experiment=s2", "data.policy=r2"])
        assert c.name == "saccade/s2"
        assert c.data.policy == "r2"
        assert c.data.source == "tours"


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="not a free-threaded build"
)
def test_gil_stays_disabled_after_compose() -> None:
    compose(["+experiment=s3", "data.policy=fixation_saccade"])
    assert not sys._is_gil_enabled()
