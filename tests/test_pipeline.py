"""CPU-only tests for Urdu prep, LFM3 modeling contract, run_stage.sh, and orchestrator."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import torch
from torch import nn

import lfm3_lab.data.prepare_urdu as prep_mod
import lfm3_lab.modeling as modeling_mod
import lfm3_lab.ops.remote_stage as remote_stage_mod
from lfm3_lab.data.audio import AudioValidationError
from lfm3_lab.data.prepare_urdu import (
    assert_relative_audio_paths,
    build_cv_split_rows,
    build_fleurs_test_rows,
    build_librispeech_test_clean_rows,
    deduplicate_cross_split_rows,
    materialize_missing_audio_for_manifests,
    write_or_verify_eval_lock,
)
from lfm3_lab.data.qa import audit_manifest_files, write_manifest_jsonl
from lfm3_lab.eval.metrics import DualASRScores
from lfm3_lab.eval.runner import BatchParityResult, ManifestEvalOutput, verify_batched_eval_parity
from lfm3_lab.modeling import (
    LFM3_MODEL_ID,
    build_asr_conversation,
    build_asr_generation_kwargs,
    freeze_audio_components,
    load_lfm3_model_and_processor,
)
from lfm3_lab.ops.barge_runner import (
    BargeBudgetConfig,
    BargeSupervisor,
    CommandResult,
)
from lfm3_lab.ops.eval_lock import InvariantViolationError, verify_eval_lock
from lfm3_lab.ops.orchestrator import (
    DEFAULT_GPU_SPEC,
    build_arg_parser,
    build_remote_exec_command,
    pack_stage3_checkpoint_bundle,
    pack_stage_bundle,
    run_autonomous_pipeline,
    verify_manifests_portable,
)
from lfm3_lab.ops.remote_stage import (
    ADAPTER_WEIGHTS_FILENAME,
    STAGE3_ADAPTER_DIRNAME,
    save_lora_adapter_atomic,
    scale_lora_adapter_state,
)
from lfm3_lab.ops.state_machine import StageResult
from lfm3_lab.schemas import DecodingConfig, EvalReport, ManifestRow, TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_STAGE_SCRIPT = REPO_ROOT / "barge" / "run_stage.sh"


def _wav_bytes(freq_hz: float, *, duration_s: float = 1.0, sample_rate: int = 24_000) -> bytes:
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    wave = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sample_rate, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def _add_clips(archive: tarfile.TarFile, clips: dict[str, bytes]) -> None:
    for name, data in clips.items():
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))


def _write_tar_with_clips(tar_path: Path, clips: dict[str, bytes], *, gz: bool = False) -> Path:
    if gz:
        with tarfile.open(tar_path, "w:gz") as archive:
            _add_clips(archive, clips)
    else:
        with tarfile.open(tar_path, "w") as archive:
            _add_clips(archive, clips)
    return tar_path


def test_prepare_urdu_builders_dedup_qa_and_eval_lock(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts" / "urdu"
    audio_root = artifacts_dir / "audio"
    manifests_dir = artifacts_dir / "manifests"

    # Synthetic CV Urdu test/dev/train where speaker spk_leak leaks from test into train
    cv_test_tsv = tmp_path / "cv_test.tsv"
    cv_test_tsv.write_text(
        "client_id\tpath\tsentence\nspk_leak\tclip_test.wav\tميرا نام أسد ھے۔\n",
        encoding="utf-8",
    )
    cv_test_tar = _write_tar_with_clips(
        tmp_path / "cv_test.tar", {"clip_test.wav": _wav_bytes(330.0)}
    )

    cv_dev_tsv = tmp_path / "cv_dev.tsv"
    cv_dev_tsv.write_text(
        "client_id\tpath\tsentence\nspk_dev\tclip_dev.wav\tگھر میں کھانا تیار ہے۔\n",
        encoding="utf-8",
    )
    cv_dev_tar = _write_tar_with_clips(tmp_path / "cv_dev.tar", {"clip_dev.wav": _wav_bytes(440.0)})

    cv_train_tsv = tmp_path / "cv_train.tsv"
    cv_train_tsv.write_text(
        "client_id\tpath\tsentence\n"
        "spk_leak\tclip_leak.wav\tپاکستان زندہ باد۔\n"
        "spk_train\tclip_train.wav\tپاکستان زندہ باد۔\n",
        encoding="utf-8",
    )
    cv_train_tar = _write_tar_with_clips(
        tmp_path / "cv_train.tar",
        {
            "clip_leak.wav": _wav_bytes(520.0),
            "clip_train.wav": _wav_bytes(600.0),
        },
    )

    fleurs_tsv = tmp_path / "fleurs_test.tsv"
    fleurs_tsv.write_text(
        "9001\tfl_1.wav\tیہ ایک تجربہ ہے۔\tیہ ایک تجربہ ہے\tph\t16000\tMALE\n",
        encoding="utf-8",
    )
    fleurs_tar = _write_tar_with_clips(
        tmp_path / "fleurs_test.tar.gz", {"test/fl_1.wav": _wav_bytes(700.0)}, gz=True
    )

    ls_parquet = tmp_path / "ls_test_clean.parquet"
    ls_table = pa.table(
        {
            "id": ["100-200-0001"],
            "speaker_id": [100],
            "text": ["HELLO WORLD FROM LIBRISPEECH!"],
            "audio": [{"bytes": _wav_bytes(800.0), "path": "100-200-0001.wav"}],
        }
    )
    pq.write_table(ls_table, ls_parquet)

    cv_test_rows, _ = build_cv_split_rows(
        cv_test_tsv,
        [cv_test_tar],
        split="test",
        audio_out_dir=audio_root / "cv_ur" / "test",
        repo_root=REPO_ROOT,
    )
    cv_dev_rows, _ = build_cv_split_rows(
        cv_dev_tsv,
        [cv_dev_tar],
        split="dev",
        audio_out_dir=audio_root / "cv_ur" / "dev",
        repo_root=REPO_ROOT,
    )
    cv_train_rows, _ = build_cv_split_rows(
        cv_train_tsv,
        [cv_train_tar],
        split="train",
        audio_out_dir=audio_root / "cv_ur" / "train",
        repo_root=REPO_ROOT,
    )
    fleurs_rows, _ = build_fleurs_test_rows(
        fleurs_tsv,
        fleurs_tar,
        audio_out_dir=audio_root / "fleurs_ur_pk" / "test",
        repo_root=REPO_ROOT,
    )
    ls_rows, _ = build_librispeech_test_clean_rows(
        ls_parquet,
        audio_out_dir=audio_root / "librispeech" / "test_clean",
        repo_root=REPO_ROOT,
    )

    deduped, drops = deduplicate_cross_split_rows(
        [
            ("fleurs_ur_pk_test", fleurs_rows),
            ("cv_ur_test", cv_test_rows),
            ("cv_ur_dev", cv_dev_rows),
            ("cv_ur_train", cv_train_rows),
        ]
    )
    # The leaking speaker in train must be dropped while keeping the clean speaker
    assert drops["cv_ur_train"] == 1
    assert len(deduped["cv_ur_train"]) == 1
    assert deduped["cv_ur_train"][0].speaker_group == "cv_ur:spk_train"

    m_train = manifests_dir / "cv_ur_train.jsonl"
    m_dev = manifests_dir / "cv_ur_dev.jsonl"
    m_test = manifests_dir / "cv_ur_test.jsonl"
    m_fleurs = manifests_dir / "fleurs_ur_pk_test.jsonl"
    m_ls = manifests_dir / "librispeech_test_clean.jsonl"

    write_manifest_jsonl(deduped["cv_ur_train"], m_train)
    write_manifest_jsonl(deduped["cv_ur_dev"], m_dev)
    write_manifest_jsonl(deduped["cv_ur_test"], m_test)
    write_manifest_jsonl(deduped["fleurs_ur_pk_test"], m_fleurs)
    write_manifest_jsonl(ls_rows, m_ls)

    summary = audit_manifest_files([m_train, m_dev, m_test, m_fleurs])
    assert summary.total_rows == 4
    ls_summary = audit_manifest_files([m_ls])
    assert ls_summary.total_rows == 1

    lock_path = artifacts_dir / "eval_lock.json"
    lock = write_or_verify_eval_lock(
        repo_root=REPO_ROOT,
        dev_test_manifests=[m_dev, m_test, m_fleurs, m_ls],
        lock_path=lock_path,
    )
    assert verify_eval_lock(repo_root=REPO_ROOT, lock_path=lock_path) == lock


def test_lfm3_modeling_contract_trust_remote_code_greedy_and_freeze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class FakeModelCls:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> str:
            calls.append(("model", args, kwargs))
            return "fake-model"

    class FakeProcessorCls:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> str:
            calls.append(("processor", args, kwargs))
            return "fake-processor"

    monkeypatch.setattr(modeling_mod, "AutoModelForMultimodalLM", FakeModelCls)
    monkeypatch.setattr(modeling_mod, "AutoProcessor", FakeProcessorCls)

    model, proc = load_lfm3_model_and_processor(device="cpu")
    assert model == "fake-model" and proc == "fake-processor"
    assert calls[0][0] == "model"
    assert calls[0][1][0] == LFM3_MODEL_ID
    assert calls[0][2]["trust_remote_code"] is True
    assert calls[0][2]["use_kernels"] is False
    assert calls[1][0] == "processor"
    assert calls[1][1][0] == LFM3_MODEL_ID
    assert calls[1][2]["trust_remote_code"] is True

    gen_kwargs = build_asr_generation_kwargs(DecodingConfig(prompt="Perform ASR in Urdu."))
    assert gen_kwargs["suppress_mixed"] is True
    assert gen_kwargs["suppress_audio_out"] is True
    assert gen_kwargs["do_sample"] is False
    assert gen_kwargs["temperature"] == 0.0

    conv = build_asr_conversation(
        np.zeros(16_000, dtype=np.float32),
        prompt="Perform ASR in Urdu.",
    )
    assert conv[0] == {"role": "system", "content": "Perform ASR in Urdu."}
    assert conv[1]["role"] == "user"
    assert conv[1]["content"][0]["type"] == "audio"

    class DummyMultimodal(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.audio_encoder = nn.Linear(4, 4)
            self.audio_codec = nn.Linear(4, 4)
            self.language_model = nn.Linear(4, 4)

    dummy = DummyMultimodal()
    frozen_count = freeze_audio_components(dummy, TrainConfig())
    assert frozen_count == 4
    assert all(not p.requires_grad for p in dummy.audio_encoder.parameters())
    assert all(not p.requires_grad for p in dummy.audio_codec.parameters())
    assert all(p.requires_grad for p in dummy.language_model.parameters())


def test_run_stage_script_rejects_missing_or_invalid_stage() -> None:
    res_missing = subprocess.run(
        ["bash", str(RUN_STAGE_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing.returncode != 0
    assert "Stage required" in res_missing.stderr

    res_bad = subprocess.run(
        ["bash", str(RUN_STAGE_SCRIPT), "not_a_stage"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode != 0
    assert "Unknown stage" in res_bad.stderr

    # Guard against container jinja2 3.1.5 and missing gcc for Triton/Liger kernels
    script_text = RUN_STAGE_SCRIPT.read_text(encoding="utf-8")
    assert "jinja2>=3.1.6" in script_text
    assert "gcc" in script_text


def _make_fake_repo_with_eval_files(root: Path) -> Path:
    norm_dest = root / "src" / "lfm3_lab" / "data" / "normalize.py"
    metrics_dest = root / "src" / "lfm3_lab" / "eval" / "metrics.py"
    norm_dest.parent.mkdir(parents=True, exist_ok=True)
    metrics_dest.parent.mkdir(parents=True, exist_ok=True)
    norm_dest.write_text((REPO_ROOT / "src/lfm3_lab/data/normalize.py").read_text("utf-8"), "utf-8")
    metrics_dest.write_text(
        (REPO_ROOT / "src/lfm3_lab/eval/metrics.py").read_text("utf-8"), "utf-8"
    )
    (root / "pyproject.toml").write_text((REPO_ROOT / "pyproject.toml").read_text("utf-8"), "utf-8")
    run_stage_dest = root / "barge" / "run_stage.sh"
    run_stage_dest.parent.mkdir(parents=True, exist_ok=True)
    run_stage_dest.write_text((REPO_ROOT / "barge/run_stage.sh").read_text("utf-8"), "utf-8")
    return root


def test_orchestrator_dry_run_and_red_gate_and_teardown_on_exception(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_repo = _make_fake_repo_with_eval_files(tmp_path / "repo")
    artifacts_dir = fake_repo / "artifacts" / "urdu"
    manifests_dir = artifacts_dir / "manifests"

    # Build minimal valid locked manifests with portable relative audio_path inside fake_repo
    fleurs_tsv = tmp_path / "fl.tsv"
    fleurs_tsv.write_text("1\tfl.wav\tسلام دنیا\tسلام دنیا\tph\t16000\tMALE\n", encoding="utf-8")
    fleurs_tar = _write_tar_with_clips(
        tmp_path / "fl.tar.gz", {"test/fl.wav": _wav_bytes(440.0)}, gz=True
    )
    rows, _ = build_fleurs_test_rows(
        fleurs_tsv,
        fleurs_tar,
        audio_out_dir=artifacts_dir / "audio" / "fleurs",
        repo_root=fake_repo,
    )
    m_fleurs = manifests_dir / "fleurs_ur_pk_test.jsonl"
    write_manifest_jsonl(rows, m_fleurs)
    lock_path = artifacts_dir / "eval_lock.json"
    write_or_verify_eval_lock(
        repo_root=fake_repo,
        dev_test_manifests=[m_fleurs],
        lock_path=lock_path,
    )

    # 1) --dry-run succeeds without executing barge, uses configurable --gpu, and untars before exec
    def forbid_barge(_cmd: Sequence[str]) -> CommandResult:
        raise AssertionError("barge CLI must never be executed in --dry-run mode")

    exit_code = run_autonomous_pipeline(
        track="urdu",
        rate_cap=0.55,
        total_cap=15.0,
        repo_root=fake_repo,
        artifacts_dir=artifacts_dir,
        run_id="dry-test",
        gpu="rtx4090",
        dry_run=True,
        executor=forbid_barge,
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "barge up" in stdout
    assert "--gpu rtx4090" in stdout
    assert "--dry-run" in stdout
    assert "barge put" in stdout
    assert "barge exec" in stdout
    assert "tar -xzf /w/lfm-stage.tgz -C /w && bash /w/barge/run_stage.sh baseline" in stdout
    assert (
        "tar -xzf /w/lfm-stage.tgz -C /w && tar -xzf /w/stage3-checkpoint.tgz -C /w && "
        "bash /w/barge/run_stage.sh merge_eval"
    ) in stdout
    assert "barge wait" in stdout
    assert "--down" in stdout

    # 2) Live run halts cleanly when a stage returns a red gate
    def exec_red_gate(cmd: Sequence[str]) -> CommandResult:
        if cmd[:2] == ["barge", "ls"]:
            return CommandResult(0, json.dumps({"boxes": []}), "")
        if cmd[:2] == ["barge", "canary"]:
            return CommandResult(0, json.dumps({"outcome": "ok"}), "")
        if cmd[:2] == ["barge", "wait"]:
            get_arg = cmd[cmd.index("--get") + 1]
            local_out = Path(get_arg.split(":", 1)[1])
            local_out.mkdir(parents=True, exist_ok=True)
            stage_key = cmd[3]
            gate_ok = stage_key == "stage_1_baseline"
            res_obj = StageResult(
                stage="STAGE_1_BASELINE" if gate_ok else "STAGE_2_SMOKE",
                status="passed" if gate_ok else "halted_clean_red",
                started_at=datetime.now(UTC).isoformat(),
                finished_at=datetime.now(UTC).isoformat(),
                gate_passed=gate_ok,
                metrics={"wer": 0.45},
                artifacts={},
                diagnosis=None if gate_ok else "Pilot WER gain < 5%",
            )
            (local_out / "stage_result.json").write_text(
                res_obj.model_dump_json(), encoding="utf-8"
            )
            return CommandResult(0, json.dumps({"outcome": "ok", "receipt": {"cost_usd": 0.5}}), "")
        return CommandResult(0, json.dumps({"outcome": "ok"}), "")

    red_code = run_autonomous_pipeline(
        track="urdu",
        rate_cap=1.10,
        total_cap=15.0,
        repo_root=fake_repo,
        artifacts_dir=artifacts_dir,
        run_id="red-test",
        dry_run=False,
        executor=exec_red_gate,
    )
    assert red_code == 2

    # 3) Unexpected exception mid-stage ALWAYS triggers barge down teardown
    down_boxes: list[str] = []

    def exec_interrupt(cmd: Sequence[str]) -> CommandResult:
        if cmd[:2] == ["barge", "ls"]:
            return CommandResult(0, json.dumps({"boxes": []}), "")
        if cmd[:2] == ["barge", "canary"]:
            return CommandResult(0, json.dumps({"outcome": "ok"}), "")
        if cmd[:2] == ["barge", "down"]:
            down_boxes.append(cmd[2])
            return CommandResult(0, json.dumps({"outcome": "ok"}), "")
        if cmd[:2] == ["barge", "exec"]:
            raise RuntimeError("Simulated local crash mid-stage")
        return CommandResult(0, json.dumps({"outcome": "ok"}), "")

    sup = BargeSupervisor(
        budget=BargeBudgetConfig(max_usd_hr=1.0, hard_24h_cap_usd=10.0),
        ledger_path=tmp_path / "int_ledger.jsonl",
        executor=exec_interrupt,
    )
    with pytest.raises(RuntimeError, match="Simulated local crash"):
        sup.run_stage(
            stage="STAGE_1_BASELINE",
            box_prefix="crash-box",
            tarball_path=tmp_path / "dummy.tgz",
            remote_command=build_remote_exec_command("baseline"),
            hours=1.0,
            stage_budget_usd=1.0,
            local_out_dir=tmp_path / "crash_out",
        )
    assert down_boxes == ["crash-box-a1"]

    # 4) Tampering with locked manifest causes orchestrator to crash immediately
    m_fleurs.write_text("", encoding="utf-8")
    with pytest.raises(InvariantViolationError, match="manifest"):
        run_autonomous_pipeline(
            track="urdu",
            rate_cap=1.10,
            total_cap=15.0,
            repo_root=fake_repo,
            artifacts_dir=artifacts_dir,
            run_id="tamper-test",
            dry_run=True,
            executor=forbid_barge,
        )


def test_preflight_invariants_untar_relative_audio_hydration_and_stage3_to_stage4_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (1) Untar before exec invariant
    cmd_base = build_remote_exec_command("baseline")
    assert cmd_base == "tar -xzf /w/lfm-stage.tgz -C /w && bash /w/barge/run_stage.sh baseline"
    cmd_merge = build_remote_exec_command(
        "merge_eval", extra_bundle_names=["stage3-checkpoint.tgz"]
    )
    assert cmd_merge == (
        "tar -xzf /w/lfm-stage.tgz -C /w && "
        "tar -xzf /w/stage3-checkpoint.tgz -C /w && "
        "bash /w/barge/run_stage.sh merge_eval"
    )

    # (2) Relative audio path rejection & remote hydration with SHA-256 verification
    bad_row = ManifestRow(
        id="abs_1",
        audio_path="/Users/asadr/Desktop/leak.wav",
        audio_sha256="a" * 64,
        duration_s=1.0,
        split="test",
        source="fleurs_ur_pk",
        license="CC-BY-4.0",
        language="ur",
        speaker_group="spk1",
        raw_text="سلام",
        canonical_text="سلام",
        normalizer_version="ur_v1",
    )
    with pytest.raises(ValueError, match="non-relative audio_path"):
        assert_relative_audio_paths([bad_row])

    fake_repo = _make_fake_repo_with_eval_files(tmp_path / "repo")
    artifacts_dir = fake_repo / "artifacts" / "urdu"
    fleurs_tsv = tmp_path / "fl.tsv"
    fleurs_tsv.write_text("1\tfl_h.wav\tسلام دنیا\tسلام دنیا\tph\t16000\tMALE\n", encoding="utf-8")
    fleurs_tar = _write_tar_with_clips(
        tmp_path / "fl.tar.gz", {"test/fl_h.wav": _wav_bytes(440.0)}, gz=True
    )
    rows, _ = build_fleurs_test_rows(
        fleurs_tsv,
        fleurs_tar,
        audio_out_dir=artifacts_dir / "audio" / "fleurs_ur_pk" / "test",
        repo_root=fake_repo,
    )
    m_fleurs = artifacts_dir / "manifests" / "fleurs_ur_pk_test.jsonl"
    write_manifest_jsonl(rows, m_fleurs)
    write_or_verify_eval_lock(
        repo_root=fake_repo,
        dev_test_manifests=[m_fleurs],
        lock_path=artifacts_dir / "eval_lock.json",
    )
    assert verify_manifests_portable(artifacts_dir) == 1

    # Stage bundle must NEVER contain WAV audio files
    stage_tgz = tmp_path / "lfm-stage.tgz"
    pack_stage_bundle(repo_root=fake_repo, artifacts_dir=artifacts_dir, bundle_path=stage_tgz)
    with tarfile.open(stage_tgz, "r:gz") as tf:
        assert not any(name.endswith(".wav") for name in tf.getnames())

    # Simulate remote /w box where audio WAV is missing -> hydrate from HF tar + verify SHA-256
    remote_wav = fake_repo / rows[0].audio_path
    remote_wav.unlink()
    assert not remote_wav.exists()

    monkeypatch.setattr(prep_mod, "hf_hub_download", lambda *_a, **_kw: str(fleurs_tar))
    hydrated_count = materialize_missing_audio_for_manifests([m_fleurs], repo_root=fake_repo)
    assert hydrated_count == 1
    assert remote_wav.is_file()

    # Corrupted remote tar must fail SHA-256 verification
    remote_wav.unlink()
    bad_tar = _write_tar_with_clips(
        tmp_path / "fl_bad.tar.gz", {"test/fl_h.wav": _wav_bytes(999.0)}, gz=True
    )
    monkeypatch.setattr(prep_mod, "hf_hub_download", lambda *_a, **_kw: str(bad_tar))
    with pytest.raises(AudioValidationError, match="audio_sha256 mismatch"):
        materialize_missing_audio_for_manifests([m_fleurs], repo_root=fake_repo)

    # (3) Stage 3 -> Stage 4 LoRA adapter handoff + exact linear LoRA merge math
    class FakeLoRAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Parameter(torch.eye(2), requires_grad=False)
            self.lora_A = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            self.lora_B = nn.Parameter(torch.tensor([[2.0, 0.0], [0.0, 4.0]]))

    fake_model = FakeLoRAModel()
    adapter_dir = tmp_path / STAGE3_ADAPTER_DIRNAME
    save_lora_adapter_atomic(fake_model, adapter_dir, step=100, loss=0.25, config=TrainConfig())
    ckpt_tgz = tmp_path / "stage3-checkpoint.tgz"
    pack_stage3_checkpoint_bundle(
        adapter_dir=adapter_dir,
        artifacts_rel_prefix="artifacts/urdu",
        bundle_path=ckpt_tgz,
    )
    with tarfile.open(ckpt_tgz, "r:gz") as tf:
        assert (
            f"artifacts/urdu/{STAGE3_ADAPTER_DIRNAME}/{ADAPTER_WEIGHTS_FILENAME}" in tf.getnames()
        )

    loaded_adapter: dict[str, torch.Tensor] = torch.load(
        adapter_dir / ADAPTER_WEIGHTS_FILENAME, map_location="cpu", weights_only=True
    )
    assert "base" not in loaded_adapter
    scaled = scale_lora_adapter_state(loaded_adapter, alpha=0.75)
    w0 = fake_model.base.detach()
    w_ft = w0 + fake_model.lora_B.detach() @ fake_model.lora_A.detach()
    w_merged_via_lora = w0 + scaled["lora_B"] @ scaled["lora_A"]
    w_merged_exact = 0.25 * w0 + 0.75 * w_ft
    assert torch.allclose(w_merged_via_lora, w_merged_exact)

    # Verify live orchestrator uploads stage3-checkpoint.tgz to Stage 4 and untars before merge_eval
    recorded_cmds: list[list[str]] = []

    def exec_stage1_to_4(cmd: Sequence[str]) -> CommandResult:
        recorded_cmds.append(list(cmd))
        if cmd[:2] == ["barge", "ls"]:
            return CommandResult(0, json.dumps({"boxes": []}), "")
        if cmd[:2] == ["barge", "canary"]:
            return CommandResult(0, json.dumps({"outcome": "ok"}), "")
        if cmd[:2] == ["barge", "wait"]:
            get_arg = cmd[cmd.index("--get") + 1]
            local_out = Path(get_arg.split(":", 1)[1])
            local_out.mkdir(parents=True, exist_ok=True)
            job = cmd[3]
            stage_map: dict[str, Any] = {
                "stage_1_baseline": "STAGE_1_BASELINE",
                "stage_2_smoke": "STAGE_2_SMOKE",
                "stage_3_full_train": "STAGE_3_FULL_TRAIN",
                "stage_4_merge_and_retention": "STAGE_4_MERGE_AND_RETENTION",
            }
            if job == "stage_1_baseline":
                (local_out / "baseline_metrics.json").write_text("{}", encoding="utf-8")
            if job == "stage_3_full_train":
                save_lora_adapter_atomic(
                    fake_model,
                    local_out / STAGE3_ADAPTER_DIRNAME,
                    step=100,
                    loss=0.25,
                    config=TrainConfig(),
                )
            gate_ok = job != "stage_4_merge_and_retention"
            res_obj = StageResult(
                stage=stage_map[job],
                status="passed" if gate_ok else "halted_clean_red",
                started_at=datetime.now(UTC).isoformat(),
                finished_at=datetime.now(UTC).isoformat(),
                gate_passed=gate_ok,
                metrics={},
                artifacts={},
                diagnosis=None if gate_ok else "stop before stage 5 report",
            )
            (local_out / "stage_result.json").write_text(
                res_obj.model_dump_json(), encoding="utf-8"
            )
            return CommandResult(0, json.dumps({"outcome": "ok", "receipt": {"cost_usd": 0.5}}), "")
        return CommandResult(0, json.dumps({"outcome": "ok"}), "")

    # Restore valid audio file and run Stage 1 -> Stage 4 handoff verification
    monkeypatch.setattr(prep_mod, "hf_hub_download", lambda *_a, **_kw: str(fleurs_tar))
    materialize_missing_audio_for_manifests([m_fleurs], repo_root=fake_repo)
    rc = run_autonomous_pipeline(
        track="urdu",
        rate_cap=0.60,
        total_cap=15.0,
        repo_root=fake_repo,
        artifacts_dir=artifacts_dir,
        run_id="handoff-test",
        gpu="a100:40Gi",
        dry_run=False,
        executor=exec_stage1_to_4,
    )
    assert rc == 2  # halted intentionally at Stage 4 mock result
    stage4_puts = [c for c in recorded_cmds if c[:2] == ["barge", "put"] and "merge-eval" in c[2]]
    assert any(c[3].endswith("lfm-stage.tgz") for c in stage4_puts)
    assert any(c[3].endswith("stage3-checkpoint.tgz") for c in stage4_puts)
    stage4_exec = [c for c in recorded_cmds if c[:2] == ["barge", "exec"] and "merge-eval" in c[2]]
    assert len(stage4_exec) == 1
    assert (
        "tar -xzf /w/stage3-checkpoint.tgz -C /w && bash /w/barge/run_stage.sh merge_eval"
        in (stage4_exec[0][5])
    )

    # (4) --gpu CLI default and override, plus scoped preflight & --mem/--disk
    parser = build_arg_parser()
    parsed_default = parser.parse_args(
        ["--track", "urdu", "--rate-cap", "0.60", "--total-cap", "10"]
    )
    assert parsed_default.gpu == DEFAULT_GPU_SPEC == "a100:40Gi"
    parsed_custom = parser.parse_args(
        [
            "--track",
            "urdu",
            "--rate-cap",
            "0.85",
            "--total-cap",
            "15",
            "--gpu",
            "rtx4090",
            "--mem",
            "32Gi",
            "--disk",
            "40Gi",
            "--persist",
            "40Gi",
            "--scope-preflight-to-run",
        ]
    )
    assert parsed_custom.gpu == "rtx4090"
    assert parsed_custom.mem == "32Gi"
    assert parsed_custom.disk == "40Gi"
    assert parsed_custom.persist == "40Gi"
    assert parsed_custom.scope_preflight_to_run is True

    def exec_mixed_boxes(cmd: Sequence[str]) -> CommandResult:
        if cmd[:2] == ["barge", "ls"]:
            return CommandResult(
                0,
                json.dumps(
                    {
                        "boxes": [
                            {"name": "lfm-ur_pk", "phase": "ready"},
                            {"name": "cb-e4b", "phase": "create_unknown"},
                        ]
                    }
                ),
                "",
            )
        return CommandResult(0, json.dumps({"outcome": "ok"}), "")

    scoped_sup = BargeSupervisor(
        budget=BargeBudgetConfig(
            gpu="rtx4090",
            mem="32Gi",
            disk="40Gi",
            box_scope_prefix="urdu-track1-",
            max_usd_hr=0.85,
            hard_24h_cap_usd=15.0,
        ),
        ledger_path=tmp_path / "scoped_ledger.jsonl",
        executor=exec_mixed_boxes,
    )
    scoped_sup.preflight_check(planned_stage_budget_usd=1.0)


def test_batched_eval_parity_pass_and_drift_detection(tmp_path: Path) -> None:
    fake_repo = _make_fake_repo_with_eval_files(tmp_path / "repo")
    artifacts_dir = fake_repo / "artifacts" / "urdu"
    tsv_lines = [
        f"{i}\tclip_{i}.wav\tسلام دنیا {i}\tسلام دنیا {i}\tph\t16000\tMALE" for i in range(8)
    ]
    fl_tsv = tmp_path / "fl8.tsv"
    fl_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    fl_tar = _write_tar_with_clips(
        tmp_path / "fl8.tar.gz",
        {
            f"test/clip_{i}.wav": _wav_bytes(300.0 + i * 35.0, duration_s=0.8 + i * 0.1)
            for i in range(8)
        },
        gz=True,
    )
    rows, _ = build_fleurs_test_rows(
        fl_tsv,
        fl_tar,
        audio_out_dir=artifacts_dir / "audio" / "fleurs_ur_pk" / "test",
        repo_root=fake_repo,
    )
    manifest = artifacts_dir / "manifests" / "fleurs_ur_pk_test.jsonl"
    write_manifest_jsonl(rows, manifest)

    class DummyModel:
        def eval(self) -> None:
            pass

    def fake_single(_m: Any, _p: Any, audio: np.ndarray, **_kw: Any) -> str:
        return f"len={len(audio)}"

    def fake_batch_ok(_m: Any, _p: Any, audios: Sequence[np.ndarray], **_kw: Any) -> list[str]:
        return [f"len={len(a)}" for a in audios]

    def fake_batch_drift(_m: Any, _p: Any, audios: Sequence[np.ndarray], **_kw: Any) -> list[str]:
        out = [f"len={len(a)}" for a in audios]
        out[0] = "drifted_output"
        return out

    ok = verify_batched_eval_parity(
        model=DummyModel(),
        processor=None,
        manifest_path=manifest,
        repo_root=fake_repo,
        decoding_config=DecodingConfig(prompt="Perform ASR in Urdu."),
        device="cpu",
        batch_size=8,
        n_clips=8,
        transcribe_single_fn=fake_single,
        transcribe_batch_fn=fake_batch_ok,
    )
    assert ok.passed is True
    assert ok.checked_clips == 8
    assert ok.exact_matches == 8

    drift = verify_batched_eval_parity(
        model=DummyModel(),
        processor=None,
        manifest_path=manifest,
        repo_root=fake_repo,
        decoding_config=DecodingConfig(prompt="Perform ASR in Urdu."),
        device="cpu",
        batch_size=8,
        n_clips=8,
        transcribe_single_fn=fake_single,
        transcribe_batch_fn=fake_batch_drift,
    )
    assert drift.passed is False
    assert drift.exact_matches == 7
    assert len(drift.mismatches) == 1


def test_stage4_reuses_cached_fleurs_and_librispeech_evals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_repo = _make_fake_repo_with_eval_files(tmp_path / "repo")
    artifacts_dir = fake_repo / "artifacts" / "urdu"
    manifests_dir = artifacts_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "fleurs_ur_pk_test.jsonl",
        "librispeech_test_clean.jsonl",
        "cv_ur_dev.jsonl",
        "cv_ur_test.jsonl",
    ):
        (manifests_dir / name).write_text("", encoding="utf-8")

    baseline_metrics_path = artifacts_dir / "baseline_metrics.json"
    baseline_metrics_path.write_text(
        json.dumps({"librispeech_test_clean": {"wer": 0.03}}),
        encoding="utf-8",
    )

    class TinyLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_A = nn.Parameter(torch.ones(2, 2))
            self.lora_B = nn.Parameter(torch.ones(2, 2))

    model = TinyLoRA()
    ckpt_dir = tmp_path / STAGE3_ADAPTER_DIRNAME
    save_lora_adapter_atomic(model, ckpt_dir, step=100, loss=0.5, config=TrainConfig())

    monkeypatch.setattr(
        remote_stage_mod, "default_device_and_dtype", lambda: ("cpu", torch.float32)
    )
    monkeypatch.setattr(
        remote_stage_mod,
        "load_lfm3_model_and_processor",
        lambda **_kw: (model, None),
    )
    monkeypatch.setattr(remote_stage_mod, "apply_lora_and_freeze_audio", lambda m, _c: m)
    monkeypatch.setattr(
        remote_stage_mod,
        "verify_batched_eval_parity",
        lambda **_kw: BatchParityResult(
            batch_size=8, checked_clips=8, exact_matches=8, passed=True, mismatches=[]
        ),
    )

    evaluated_manifests: list[str] = []

    def fake_eval(**kwargs: Any) -> ManifestEvalOutput:
        m_path: Path = kwargs["manifest_path"]
        evaluated_manifests.append(m_path.name)
        wer = 0.032 if "librispeech" in m_path.name else 0.35
        rep = EvalReport(
            manifest_sha256="a" * 64,
            normalizer_version=kwargs["normalizer_version"],
            utterance_count=2,
            word_count=10,
            wer=wer,
            cer=wer / 2.0,
            ci_95_low=wer * 0.9,
            ci_95_high=wer * 1.1,
            decoding_config=kwargs["decoding_config"],
        )
        scores = DualASRScores(
            raw_wer=wer,
            raw_cer=wer / 2.0,
            norm_wer=wer,
            norm_cer=wer / 2.0,
            utterance_count=2,
            word_count=10,
            ci_95_low=wer * 0.9,
            ci_95_high=wer * 1.1,
        )
        return ManifestEvalOutput(
            report=rep,
            scores=scores,
            predictions_by_id={"u1": "ok"},
            raw_samples=[{"id": "u1", "speaker_group": "s1", "raw_ref": "ok", "raw_hyp": "ok"}],
        )

    monkeypatch.setattr(remote_stage_mod, "evaluate_manifest_with_model", fake_eval)

    out_dir = tmp_path / "stage4_out"
    res = remote_stage_mod.run_merge_eval_stage(
        repo_root=fake_repo,
        artifacts_dir=artifacts_dir,
        out_dir=out_dir,
        heartbeat_path=out_dir / "heartbeat.json",
        baseline_metrics_path=baseline_metrics_path,
        checkpoint_dir=ckpt_dir,
    )
    assert res.gate_passed is True
    # Each of the 4 manifests is evaluated EXACTLY once (fleurs + librispeech reused from cache!)
    assert evaluated_manifests == [
        "fleurs_ur_pk_test.jsonl",
        "librispeech_test_clean.jsonl",
        "cv_ur_dev.jsonl",
        "cv_ur_test.jsonl",
    ]
    assert (out_dir / "final_fleurs_ur_pk_test_report.json").is_file()
    assert (out_dir / "final_librispeech_test_clean_report.json").is_file()


def test_stage4_verified_per_split_resume_and_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 4 reuses verified on-disk split outputs, rejects tampered hashes, and bundles them."""
    import torch
    from torch import nn

    from lfm3_lab.data.audio import sha256_file
    from lfm3_lab.data.qa import load_manifest_jsonl
    from lfm3_lab.eval.metrics import evaluate_asr
    from lfm3_lab.eval.runner import (
        BatchParityResult,
        ManifestEvalOutput,
        load_verified_eval_output,
        save_eval_outputs,
    )
    from lfm3_lab.ops import remote_stage as remote_stage_mod
    from lfm3_lab.ops.orchestrator import (
        STAGE4_RESUME_OUT_BUNDLE_FILENAME,
        pack_stage4_resume_out_bundle,
    )
    from lfm3_lab.ops.remote_stage import (
        ENGLISH_DECODING,
        STAGE3_ADAPTER_DIRNAME,
        URDU_DECODING,
        save_lora_adapter_atomic,
    )
    from lfm3_lab.schemas import ManifestRow, NormalizerVersion, TrainConfig

    fake_repo = tmp_path / "repo"
    artifacts_dir = fake_repo / "artifacts" / "urdu"
    manifests_dir = artifacts_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    def _write_manifest(name: str, lang: str, nver: NormalizerVersion, text: str) -> Path:
        row = ManifestRow(
            id=f"{name}_0",
            audio_path=f"artifacts/urdu/audio/{name}_0.wav",
            audio_sha256="b" * 64,
            duration_s=2.0,
            split="test",
            source="test_src",
            license="cc0",
            language=lang,
            speaker_group=f"spk_{name}",
            raw_text=text,
            canonical_text=text,
            normalizer_version=nver,
        )
        m_path = manifests_dir / name
        write_manifest_jsonl([row], m_path)
        return m_path

    m_fleurs = _write_manifest("fleurs_ur_pk_test.jsonl", "ur", "ur_v1", "سلام دنیا")
    m_en = _write_manifest("librispeech_test_clean.jsonl", "en", "en_v1", "hello world")
    m_dev = _write_manifest("cv_ur_dev.jsonl", "ur", "ur_v1", "سلام پاکستان")
    m_test = _write_manifest("cv_ur_test.jsonl", "ur", "ur_v1", "اردو زبان")

    out_dir = tmp_path / "stage4_out"
    # Pre-populate verified on-disk outputs for fleurs + cv_ur_dev
    for key, m_path, pred_text in (
        ("fleurs_ur_pk_test", m_fleurs, "سلام دنیا"),
        ("cv_ur_dev", m_dev, "سلام پاکستان"),
    ):
        rows = load_manifest_jsonl(m_path)
        preds = {rows[0].id: pred_text}
        rep, scores = evaluate_asr(
            rows,
            preds,
            manifest_sha256=sha256_file(m_path),
            normalizer_version="ur_v1",
            decoding_config=URDU_DECODING,
            n_resamples=20,
        )
        save_eval_outputs(
            ManifestEvalOutput(
                report=rep,
                scores=scores,
                predictions_by_id=preds,
                raw_samples=[
                    {
                        "id": rows[0].id,
                        "speaker_group": rows[0].speaker_group,
                        "raw_ref": rows[0].raw_text,
                        "raw_hyp": pred_text,
                    }
                ],
            ),
            out_dir,
            prefix=f"final_{key}",
        )

    # Tampered manifest_sha256 must be rejected by load_verified_eval_output
    bad_dir = tmp_path / "tampered_out"
    bad_dir.mkdir()
    for p in out_dir.glob("final_fleurs_ur_pk_test_*"):
        text = p.read_text(encoding="utf-8")
        if p.name.endswith("_report.json"):
            text = text.replace(sha256_file(m_fleurs), "0" * 64)
        (bad_dir / p.name).write_text(text, encoding="utf-8")
    assert (
        load_verified_eval_output(
            out_dir=bad_dir,
            prefix="final_fleurs_ur_pk_test",
            manifest_path=m_fleurs,
            decoding_config=URDU_DECODING,
            normalizer_version="ur_v1",
        )
        is None
    )

    # pack_stage4_resume_out_bundle packages complete split triplets under out/
    resume_tgz = tmp_path / STAGE4_RESUME_OUT_BUNDLE_FILENAME
    packed = pack_stage4_resume_out_bundle(stage4_out_dir=out_dir, bundle_path=resume_tgz)
    assert packed == resume_tgz
    with tarfile.open(resume_tgz, "r:gz") as tf:
        names = set(tf.getnames())
    assert "out/final_fleurs_ur_pk_test_report.json" in names
    assert "out/final_cv_ur_dev_predictions.jsonl" in names

    # Running Stage 4 with pre-populated fleurs + cv_ur_dev ONLY evaluates librispeech + cv_ur_test
    baseline_metrics_path = artifacts_dir / "baseline_metrics.json"
    baseline_metrics_path.write_text(
        json.dumps({"librispeech_test_clean": {"wer": 0.03}}),
        encoding="utf-8",
    )

    class TinyLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_A = nn.Parameter(torch.ones(2, 2))
            self.lora_B = nn.Parameter(torch.ones(2, 2))

    model = TinyLoRA()
    ckpt_dir = tmp_path / STAGE3_ADAPTER_DIRNAME
    save_lora_adapter_atomic(model, ckpt_dir, step=100, loss=0.5, config=TrainConfig())

    monkeypatch.setattr(
        remote_stage_mod, "default_device_and_dtype", lambda: ("cpu", torch.float32)
    )
    monkeypatch.setattr(
        remote_stage_mod,
        "load_lfm3_model_and_processor",
        lambda **_kw: (model, None),
    )
    monkeypatch.setattr(remote_stage_mod, "apply_lora_and_freeze_audio", lambda m, _c: m)
    monkeypatch.setattr(
        remote_stage_mod,
        "verify_batched_eval_parity",
        lambda **_kw: BatchParityResult(
            batch_size=8, checked_clips=8, exact_matches=8, passed=True, mismatches=[]
        ),
    )

    evaluated: list[str] = []

    def fake_eval(**kwargs: Any) -> ManifestEvalOutput:
        m_path: Path = kwargs["manifest_path"]
        evaluated.append(m_path.name)
        rows = load_manifest_jsonl(m_path)
        preds = {rows[0].id: rows[0].canonical_text}
        dec = ENGLISH_DECODING if "librispeech" in m_path.name else URDU_DECODING
        rep, scores = evaluate_asr(
            rows,
            preds,
            manifest_sha256=sha256_file(m_path),
            normalizer_version=kwargs["normalizer_version"],
            decoding_config=dec,
            n_resamples=20,
        )
        return ManifestEvalOutput(
            report=rep,
            scores=scores,
            predictions_by_id=preds,
            raw_samples=[
                {
                    "id": rows[0].id,
                    "speaker_group": rows[0].speaker_group,
                    "raw_ref": rows[0].raw_text,
                    "raw_hyp": rows[0].canonical_text,
                }
            ],
        )

    monkeypatch.setattr(remote_stage_mod, "evaluate_manifest_with_model", fake_eval)

    res = remote_stage_mod.run_merge_eval_stage(
        repo_root=fake_repo,
        artifacts_dir=artifacts_dir,
        out_dir=out_dir,
        heartbeat_path=out_dir / "heartbeat.json",
        baseline_metrics_path=baseline_metrics_path,
        checkpoint_dir=ckpt_dir,
    )
    assert res.gate_passed is True
    assert evaluated == [m_en.name, m_test.name]
