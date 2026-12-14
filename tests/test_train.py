"""CPU-only invariant tests for LFM3 SFT collation, loss masking, and atomic training."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from lfm3_lab.data.normalize import normalize_pair
from lfm3_lab.data.qa import write_manifest_jsonl
from lfm3_lab.schemas import ManifestRow, TrainConfig
from lfm3_lab.train.collator import (
    IGNORE_INDEX,
    LFM3AudioTextSFTCollator,
    SFTExample,
)
from lfm3_lab.train.trainer import (
    DeterministicLazyBatchStream,
    HeartbeatPayload,
    PreparedBatch,
    SFTTrainer,
    TrainSplitLeakageError,
    find_latest_complete_checkpoint,
    linear_merge_state_dicts,
    load_train_manifest,
    verify_checkpoint_reload_parity,
)


class MockAudioChatProcessor:
    """Deterministic byte-level mock processor mimicking LFM3-Audio chat template outputs."""

    PAD_ID = 0
    AUDIO_TOKEN_ID = 256
    USER_START_ID = 257
    ASSIST_START_ID = 258
    EOT_ID = 259
    SYS_START_ID = 260

    @property
    def pad_token_id(self) -> int:
        return self.PAD_ID

    def encode_text(self, text: str) -> list[int]:
        return [b + 1 for b in text.encode("utf-8")]

    def decode_tokens(self, token_ids: list[int]) -> str:
        raw_bytes: list[int] = []
        parts: list[str] = []
        for tid in token_ids:
            if tid == self.EOT_ID:
                if raw_bytes:
                    parts.append(bytes(raw_bytes).decode("utf-8"))
                    raw_bytes.clear()
                parts.append("<|im_end|>")
            elif 1 <= tid <= 255:
                raw_bytes.append(tid - 1)
            else:
                raise AssertionError(f"Unexpected non-target token id in labels: {tid}")
        if raw_bytes:
            parts.append(bytes(raw_bytes).decode("utf-8"))
        return "".join(parts)

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        return_dict: bool = True,
        return_tensors: str = "pt",
    ) -> Mapping[str, Any]:
        del tokenize, return_dict, return_tensors
        ids: list[int] = []
        audio_frames = 4
        for msg in conversation:
            role = msg["role"]
            if role == "system":
                ids.append(self.SYS_START_ID)
            elif role == "user":
                ids.append(self.USER_START_ID)
            elif role == "assistant":
                ids.append(self.ASSIST_START_ID)
            for part in msg["content"]:
                if part["type"] == "audio":
                    audio_len = len(part["audio"])
                    audio_frames = max(2, audio_len // 4000)
                    ids.extend([self.AUDIO_TOKEN_ID] * audio_frames)
                elif part["type"] == "text":
                    ids.extend(self.encode_text(str(part["text"])))
            ids.append(self.EOT_ID)

        if add_generation_prompt:
            ids.append(self.ASSIST_START_ID)

        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "audio_features": torch.ones((1, audio_frames, 8), dtype=torch.float32),
            "audio_out_codes": torch.zeros((1, 4), dtype=torch.long),
            "audio_labels": torch.zeros((1, 4), dtype=torch.long),
        }


class TinyCausalLM(nn.Module):
    """Lightweight CPU causal LM used to test trainer wiring, overfit, and checkpoint parity."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 24) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.proj = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del attention_mask
        logits = self.proj(torch.tanh(self.embed(input_ids)))
        out: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            out["loss"] = loss
        return out


def test_collator_masks_prompt_audio_padding_and_drops_audio_outputs() -> None:
    processor = MockAudioChatProcessor()
    collator = LFM3AudioTextSFTCollator(
        processor,
        audio_token_ids=frozenset({processor.AUDIO_TOKEN_ID}),
    )

    examples = [
        SFTExample(
            id="ur_1",
            audio=np.ones(16_000, dtype=np.float32) * 0.1,
            sample_rate=16_000,
            duration_s=1.0,
            gold_text="میرا نام اسد ہے",
            task="urdu_asr",
        ),
        SFTExample(
            id="hi_en_1",
            audio=np.ones(24_000, dtype=np.float32) * 0.1,
            sample_rate=16_000,
            duration_s=1.5,
            gold_text="आज meeting पांच बजे है",
            task="hinglish_asr",
        ),
        SFTExample(
            id="tool_1",
            audio=np.ones(12_000, dtype=np.float32) * 0.1,
            sample_rate=16_000,
            duration_s=0.75,
            gold_text=(
                "<tool_call><name>set_alarm</name>"
                '<arguments>{"time": "07:00"}</arguments></tool_call>'
            ),
            task="tool_calling",
            tool_schema_xml="<tools><tool name='set_alarm'/></tools>",
        ),
    ]

    batch = collator(examples)
    assert "audio_out_codes" not in batch
    assert "audio_labels" not in batch
    assert "audio_features" in batch

    labels = batch["labels"]
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]

    # Every padded position must be masked to -100.
    assert torch.all(labels[attention_mask == 0] == IGNORE_INDEX)
    # Every audio placeholder token must be masked to -100.
    assert torch.all(labels[input_ids == processor.AUDIO_TOKEN_ID] == IGNORE_INDEX)

    # Every unmasked label sequence must decode strictly to gold_text + terminator.
    for idx, example in enumerate(examples):
        unmasked = labels[idx][labels[idx] != IGNORE_INDEX].tolist()
        decoded = processor.decode_tokens(unmasked)
        assert decoded == f"{example.gold_text}<|im_end|>"


def test_trainer_rejects_test_manifests_and_test_rows(tmp_path: Path) -> None:
    raw, canonical = normalize_pair("سلام دنیا", "ur_v1")
    test_row = ManifestRow(
        id="t1",
        audio_path="/audio/t1.wav",
        audio_sha256="c" * 64,
        duration_s=1.2,
        split="test",
        source="fleurs_ur_pk",
        license="CC-BY-4.0",
        language="ur",
        speaker_group="spk1",
        raw_text=raw,
        canonical_text=canonical,
        normalizer_version="ur_v1",
    )
    bad_name = tmp_path / "fleurs_test.jsonl"
    write_manifest_jsonl([test_row], bad_name)
    with pytest.raises(TrainSplitLeakageError, match="test manifest"):
        load_train_manifest(bad_name)

    sneaky_name = tmp_path / "train_mix.jsonl"
    write_manifest_jsonl([test_row], sneaky_name)
    with pytest.raises(TrainSplitLeakageError, match="test-split"):
        load_train_manifest(sneaky_name)


def test_trainer_overfit_atomic_resume_parity_and_merge(tmp_path: Path) -> None:
    torch.manual_seed(0)
    batch_tensors = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long),
        "attention_mask": torch.ones((2, 4), dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 3, 4], [-100, -100, 7, 8]], dtype=torch.long),
    }
    batches = [PreparedBatch(tensors=batch_tensors, audio_duration_s=4.0)]

    cfg = TrainConfig(lr=5e-2, micro_batch_size=2, grad_accum=1, save_steps=10, seed=42)
    out_dir = tmp_path / "run"

    # Run phase 1 for 20 steps, saving checkpoints atomically.
    model_a = TinyCausalLM()
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=cfg.lr)
    sched_a = torch.optim.lr_scheduler.StepLR(opt_a, step_size=10, gamma=0.9)
    trainer_a = SFTTrainer(
        config=cfg,
        model=model_a,
        optimizer=opt_a,
        scheduler=sched_a,
        output_dir=out_dir,
        heartbeat_interval_s=0.0,
    )
    metrics_a = trainer_a.train(batches, max_steps=20, overfit_n=1, resume=False)
    assert metrics_a.global_step == 20
    assert metrics_a.audio_min_per_gpu_min > 0.0
    assert metrics_a.peak_vram_gb >= 0.0

    # Verify heartbeat JSON written and schema-valid.
    hb = HeartbeatPayload.model_validate_json((out_dir / "heartbeat.json").read_text("utf-8"))
    assert hb.step == 20

    # Create a stray incomplete tmp directory and verify resume ignores it.
    (out_dir / ".checkpoint-000099.tmp.broken").mkdir()
    latest = find_latest_complete_checkpoint(out_dir)
    assert latest is not None
    assert latest.name == "checkpoint-000020"

    # Verify reload parity within 1e-4.
    diff = verify_checkpoint_reload_parity(
        model_a,
        TinyCausalLM,
        latest,
        {
            "input_ids": batch_tensors["input_ids"],
            "attention_mask": batch_tensors["attention_mask"],
        },
        atol=1e-4,
    )
    assert diff <= 1e-4

    # Resume phase 2 to step 60 and verify overfit reaches < 0.1 loss.
    model_b = TinyCausalLM()
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=cfg.lr)
    sched_b = torch.optim.lr_scheduler.StepLR(opt_b, step_size=10, gamma=0.9)
    trainer_b = SFTTrainer(
        config=cfg,
        model=model_b,
        optimizer=opt_b,
        scheduler=sched_b,
        output_dir=out_dir,
    )
    metrics_b = trainer_b.train(batches, max_steps=60, overfit_n=1, resume=True)
    assert metrics_b.resumed_from == str(latest)
    assert metrics_b.global_step == 60
    assert metrics_b.final_loss < 0.1

    # Verify linear weight merge formula.
    base_sd = {"w": torch.tensor([1.0, 2.0])}
    tuned_sd = {"w": torch.tensor([3.0, 6.0])}
    merged = linear_merge_state_dicts(base_sd, tuned_sd, alpha=0.75)
    assert torch.allclose(merged["w"], torch.tensor([2.5, 5.0]))


def test_deterministic_lazy_batch_stream_and_reproducible_resume(tmp_path: Path) -> None:
    rows = [
        ManifestRow(
            id=f"u_{i}",
            audio_path=f"artifacts/urdu/audio/u_{i}.wav",
            audio_sha256=f"{i + 1:064x}",
            duration_s=1.5,
            split="train",
            source="cv_ur",
            license="CC0-1.0",
            language="ur",
            speaker_group=f"spk_{i}",
            raw_text="سلام دنیا",
            canonical_text="سلام دنیا",
            normalizer_version="ur_v1",
        )
        for i in range(10)
    ]

    built_chunks: list[list[str]] = []

    def _builder(chunk: list[ManifestRow] | Any) -> PreparedBatch:
        ids = [r.id for r in chunk]
        built_chunks.append(ids)
        # Fixed dummy tensors sized to micro-batch
        t = torch.tensor([[1, 2, 3, 4]] * len(ids), dtype=torch.long)
        lbl = torch.tensor([[-100, -100, 3, 4]] * len(ids), dtype=torch.long)
        return PreparedBatch(
            tensors={"input_ids": t, "attention_mask": torch.ones_like(t), "labels": lbl},
            audio_duration_s=1.5 * len(ids),
        )

    stream_a = DeterministicLazyBatchStream(
        rows, micro_batch_size=2, seed=42, batch_builder=_builder, shuffle=True
    )
    stream_b = DeterministicLazyBatchStream(
        rows, micro_batch_size=2, seed=42, batch_builder=_builder, shuffle=True
    )

    # Zero eager builds on construction
    assert built_chunks == []
    assert stream_a.batches_per_epoch == 5

    # Epoch 0 and Epoch 1 must have different deterministic shuffles (seed + epoch)
    assert stream_a.epoch_order(0) != stream_a.epoch_order(1)
    assert stream_a.epoch_order(0) == stream_b.epoch_order(0)
    assert stream_a.epoch_order(1) == stream_b.epoch_order(1)

    # O(1) reproducible jump on resume: micro_step=7 (epoch 1, batch 2) decodes ONLY 1 batch
    slice_a = [r.id for r in stream_a.row_slice_for_micro_step(7)]
    slice_b = [r.id for r in stream_b.row_slice_for_micro_step(7)]
    assert slice_a == slice_b
    assert len(slice_a) == 2

    # Run trainer for 3 steps (grad_accum=2 -> 6 micro-batches), checkpoint at step 2 & 3,
    # then resume to step 5 and verify only needed micro-batches are lazily decoded + rotated.
    cfg = TrainConfig(lr=1e-2, micro_batch_size=2, grad_accum=2, save_steps=1, seed=42)
    out_dir = tmp_path / "lazy_run"
    model = TinyCausalLM()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    trainer = SFTTrainer(config=cfg, model=model, optimizer=opt, scheduler=None, output_dir=out_dir)
    trainer.train(stream_a, max_steps=3, resume=False)
    assert len(built_chunks) == 6  # Strictly 3 steps * 2 grad_accum = 6 micro-batches

    # Checkpoint rotation keeps at most 2 complete checkpoints on disk
    ckpt_dirs = sorted(p.name for p in out_dir.iterdir() if p.name.startswith("checkpoint-"))
    assert ckpt_dirs == ["checkpoint-000002", "checkpoint-000003"]

    # Resume from step 3 -> step 5 decodes ONLY micro-steps 6..9 (4 more micro-batches)
    resumed_chunks: list[list[str]] = []

    def _resume_builder(chunk: list[ManifestRow] | Any) -> PreparedBatch:
        resumed_chunks.append([r.id for r in chunk])
        return _builder(chunk)

    stream_resumed = DeterministicLazyBatchStream(
        rows, micro_batch_size=2, seed=42, batch_builder=_resume_builder, shuffle=True
    )
    model2 = TinyCausalLM()
    opt2 = torch.optim.AdamW(model2.parameters(), lr=cfg.lr)
    trainer2 = SFTTrainer(
        config=cfg, model=model2, optimizer=opt2, scheduler=None, output_dir=out_dir
    )
    res = trainer2.train(stream_resumed, max_steps=5, resume=True)
    assert res.global_step == 5
    assert len(resumed_chunks) == 4
    expected_resumed = [
        [r.id for r in stream_b.row_slice_for_micro_step(ms)] for ms in range(6, 10)
    ]
    assert resumed_chunks == expected_resumed


def test_apply_lora_strictly_excludes_audio_encoder_and_depth_decoder() -> None:
    """PEFT exclude_modules regex must attach ZERO LoRA adapters to audio_encoder/depth_decoder."""
    from lfm3_lab.modeling import apply_lora_and_freeze_audio

    class MockMultimodalLFM3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.audio_encoder = nn.ModuleDict({"q_proj": nn.Linear(8, 8)})
            self.depth_decoder = nn.ModuleDict({"q_proj": nn.Linear(8, 8)})
            self.language_model = nn.ModuleDict(
                {"q_proj": nn.Linear(8, 8), "gate_proj": nn.Linear(8, 8)}
            )

        def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

    cfg = TrainConfig(freeze_audio_encoder=True, freeze_audio_codec=True)
    peft_model = apply_lora_and_freeze_audio(MockMultimodalLFM3(), cfg)
    lora_keys = [name for name, _ in peft_model.named_parameters() if "lora_" in name.lower()]
    assert lora_keys, "Expected LoRA adapters on language_model"
    assert all("language_model" in k for k in lora_keys), f"Unexpected LoRA keys: {lora_keys}"
    assert not any("audio_encoder" in k or "depth_decoder" in k for k in lora_keys)
    for name, param in peft_model.named_parameters():
        if "audio_encoder" in name or "depth_decoder" in name:
            assert not param.requires_grad


def test_arm_a_vs_arm_b_projector_unfreeze_and_differential_lr() -> None:
    """Arm A freezes projector; Arm B unfreezes ONLY projector (5e-5) + LM LoRA (2e-4)."""
    from lfm3_lab.modeling import apply_lora_and_freeze_audio, build_optimizer_param_groups
    from lfm3_lab.train.collator import TASK_PROMPTS

    assert TASK_PROMPTS["ar_en_cs_asr"] == "Perform ASR."

    class MockFullLFM3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.audio_encoder = nn.ModuleDict({"q_proj": nn.Linear(8, 8)})
            self.audio_projector = nn.ModuleDict(
                {
                    "layer_norm": nn.LayerNorm(8),
                    "linear_1": nn.Linear(8, 8),
                    "linear_2": nn.Linear(8, 8),
                }
            )
            self.depth_decoder = nn.ModuleDict({"q_proj": nn.Linear(8, 8)})
            self.language_model = nn.ModuleDict(
                {"q_proj": nn.Linear(8, 8), "gate_proj": nn.Linear(8, 8)}
            )

        def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

    # Arm A: frozen projector
    cfg_a = TrainConfig(
        freeze_audio_encoder=True,
        freeze_audio_codec=True,
        unfreeze_projector=False,
        lr=2e-4,
        projector_lr=5e-5,
    )
    model_a = apply_lora_and_freeze_audio(MockFullLFM3(), cfg_a)
    trainable_a = [n for n, p in model_a.named_parameters() if p.requires_grad]
    assert trainable_a
    assert all("language_model" in n and "lora_" in n.lower() for n in trainable_a)
    assert not any(
        "audio_encoder" in n or "audio_projector" in n or "depth_decoder" in n for n in trainable_a
    )
    groups_a = build_optimizer_param_groups(model_a, cfg_a)
    assert len(groups_a) == 1
    assert groups_a[0]["group_name"] == "lm_lora"
    assert groups_a[0]["lr"] == pytest.approx(2e-4)

    # Arm B: unfrozen full-rank projector (5e-5) + LM LoRA (2e-4); encoder/depth_decoder frozen
    cfg_b = TrainConfig(
        freeze_audio_encoder=True,
        freeze_audio_codec=True,
        unfreeze_projector=True,
        lr=2e-4,
        projector_lr=5e-5,
    )
    model_b = apply_lora_and_freeze_audio(MockFullLFM3(), cfg_b)
    trainable_b = [n for n, p in model_b.named_parameters() if p.requires_grad]
    proj_trainable = [n for n in trainable_b if "audio_projector" in n]
    lm_trainable = [n for n in trainable_b if "language_model" in n]
    assert proj_trainable, "Arm B must unfreeze audio_projector parameters"
    assert lm_trainable, "Arm B must keep LM LoRA parameters trainable"
    assert len(proj_trainable) + len(lm_trainable) == len(trainable_b)
    # Projector must be full-rank (zero LoRA wrappers on audio_projector)
    assert not any("lora_" in n.lower() for n in proj_trainable)
    assert all("lora_" in n.lower() for n in lm_trainable)
    # audio_encoder and depth_decoder must remain strictly frozen
    for name, param in model_b.named_parameters():
        if "audio_encoder" in name or "depth_decoder" in name:
            assert not param.requires_grad

    groups_b = build_optimizer_param_groups(model_b, cfg_b)
    by_name = {g["group_name"]: g for g in groups_b}
    assert set(by_name.keys()) == {"lm_lora", "audio_projector"}
    assert by_name["lm_lora"]["lr"] == pytest.approx(2e-4)
    assert by_name["audio_projector"]["lr"] == pytest.approx(5e-5)
    assert len(by_name["audio_projector"]["params"]) == len(proj_trainable)

    # Mechanical guard must reject accidentally unfrozen audio_encoder param
    for name, param in model_b.named_parameters():
        if "audio_encoder" in name:
            param.requires_grad = True
            break
    with pytest.raises(RuntimeError, match="audio encoder parameter is trainable"):
        build_optimizer_param_groups(model_b, cfg_b)
