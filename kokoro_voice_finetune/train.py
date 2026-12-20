TRAIN_CONFIG = {
    # Phoneme bucket and sampling controls.
    "min_phoneme_length": 3,
    "max_phoneme_length": 510,
    "validation_sentence_count": 10,
    "validation_anchor_sentences": [
        "He that would live in peace and at ease, must not speak all he knows, nor all he sees.",
    ],
    "sampling_mode": "centered_bucket_weighted_with_below_five_penalty",
    "sampling_center_length": 6,
    "sampling_center_sigma": 10.0,
    "sampling_center_peak_scale": 10.0,
    "below_five_penalty_scale": 0.25,
    # Starter-voice ranking weights, and stock voices never used as a starter.
    "voice_ranking_weight_ecapa": 1.0,
    "voice_ranking_weight_resemblyzer": 0.0,
    "disallowed_voice_names": ["af_jessica", "am_liam", "am_santa"],
    # Training loss weights.
    "ecapa_loss_weight": 1.0,
    "resemblyzer_loss_weight": 0.3,
    "ctc_weight": 0.05,
    # UTMOSv2 naturalness loss. The target is the top of the MOS scale, so the
    # penalty never reaches zero; the low weight keeps it below the ECAPA term.
    "utmos_weight": 0.2,
    "utmos_target_mos": 5.0,
    # Pitch loss, against reference stats measured once over speech frames:
    # - p50: relative error of the generated median vs the reference median.
    # - ceiling: one-sided hinge of every voiced F0_pred frame above the reference
    #   p85, summed and divided by a fixed frame count, so each frame over the
    #   ceiling gets the same gradient no matter how many frames are over.
    "pitch_p50_loss_weight": 0.3,
    "pitch_ceiling_weight": 5,
    "pitch_ceiling_norm_frames": 50.0,
    "pitch_voiced_min_hz": 50.0,
    "pitch_voiced_max_hz": 600.0,
    # GT pitch stats use only frames whose 10 ms slice is at least this loud.
    # Digital silence makes detect_pitch_frequency emit values near freq_high,
    # which pulls the median up and pushes the p85 ceiling to the band edge.
    "pitch_speech_min_db": -45.0,
    # Optimization controls.
    "grad_clip_max_norm": 7000.0,
    # Decoder and generator correction layers. The low LR keeps speaker identity
    # in the adapters.
    "finetune_lr": 2.5e-6,
    # Timbre adapter: full affine (W @ s + b) on the timbre half of the style
    # vector, the main carrier of speaker identity.
    "timbre_adapter_lr": 2.5e-4,
    # L2 pull of the timbre adapter toward identity (||W - I||^2 + ||b||^2).
    # Bounds how far the style vector can leave the stock-voice distribution.
    "timbre_adapter_drift_penalty_weight": 0.05,
    # Prosody adapter: full affine on the prosody half, which drives duration,
    # pitch, and energy. ECAPA can raise similarity by raising pitch through this
    # half, so it gets a lower LR and a stronger pull toward identity than timbre.
    "prosody_adapter_lr": 5e-5,
    "prosody_adapter_drift_penalty_weight": 0.5,
    # L2 pull of the correction layers toward their starting weights. The
    # adapters are exempt.
    "finetune_drift_penalty_weight": 0.3,
    "lr_decay_start_iter": 200,
    "lr_decay_end_iter": 400,
    "iterations": 400,
    "gradient_accumulation_steps": 3,
    "checkpoint_every_iterations": 50,
    # Post-train sample synthesis controls.
    "sample_max_phonemes_per_chunk": 150,
    "sample_trailing_silence_rms_threshold": 0.0005,
    "sample_trailing_analysis_window_ms": 20,
    "sample_trailing_safety_tail_ms": 50,
    "sample_lookahead_pad_ms": 0,
    "sample_talking_speed": 1.0,
}


def run_training(
*,
ref_wav_path: str,
gender: str,
output_dir: str,
cache_dir: str,
wandb_enabled: bool,
wandb_name: str,
) -> dict:
    import math
    import re
    import random
    import time
    from pathlib import Path

    import numpy as np
    import torch
    import soundfile as sf
    import torchaudio
    from kokoro import KModel, KPipeline
    from resemblyzer import VoiceEncoder
    from resemblyzer.hparams import (
        mel_n_channels,
        mel_window_length,
        mel_window_step,
        sampling_rate as resemblyzer_sample_rate,
    )
    from speechbrain.inference.ASR import EncoderDecoderASR
    from speechbrain.inference.speaker import SpeakerRecognition
    from speechbrain.nnet.losses import ctc_loss as speechbrain_ctc_loss
    import utmosv2
    from utmosv2.dataset._utils import get_dataset_map as _utmos_get_dataset_map
    from utmosv2.model.ssl import _SSLEncoder as _UtmosSSLEncoder

    from kokoro_voice_finetune.assets import ensure_assets, load_phoneme_map

    if str(ref_wav_path).strip() == "":
        raise ValueError("ref_wav_path is required")
    if str(output_dir).strip() == "":
        raise ValueError("output_dir is required")
    if str(cache_dir).strip() == "":
        raise ValueError("cache_dir is required")
    if wandb_enabled:
        import os
        for wandb_env_key in ("WANDB_API_KEY", "WANDB_PROJECT"):
            wandb_env_value = os.environ.get(wandb_env_key)
            if wandb_env_value is None or wandb_env_value.strip() == "":
                raise RuntimeError(f"{wandb_env_key} is required when W&B logging is enabled")
    gender = gender.strip().lower()
    if gender not in ("both", "male", "female"):
        raise ValueError(
            f"gender must be 'both', 'male', or 'female', got {gender!r}"
        )
    ref_wav = Path(ref_wav_path).expanduser().resolve()
    if not ref_wav.exists():
        raise FileNotFoundError(f"Missing reference WAV: {ref_wav}")
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"✅ Found reference audio: {ref_wav}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Kokoro voice fine-tuning")
    device = "cuda"
    metric_device = torch.device("cuda:0")
    asset_paths = ensure_assets(cache_dir)
    kokoro_root = asset_paths["kokoro_root"]
    kokoro_config_path = asset_paths["kokoro_config"]
    kokoro_model_path = asset_paths["kokoro_model"]
    kokoro_voices_dir = asset_paths["kokoro_voices"]
    kokoro_test_wavs_dir = asset_paths["ranking_wavs"]
    ecapa_dir = asset_paths["ecapa_dir"]
    resemblyzer_weights_path = asset_paths["resemblyzer_weights"]
    phoneme_map_path = asset_paths["phoneme_map"]

    if not kokoro_config_path.exists() or not kokoro_model_path.exists() or not kokoro_voices_dir.exists():
        raise FileNotFoundError(
            "Missing Kokoro assets: "
            f"{kokoro_config_path}, {kokoro_model_path}, {kokoro_voices_dir}"
        )
    if not kokoro_test_wavs_dir.exists():
        raise FileNotFoundError(f"Missing Kokoro ranking WAV snippets: {kokoro_test_wavs_dir}")
    if not ecapa_dir.exists():
        raise FileNotFoundError(f"Missing ECAPA assets: {ecapa_dir}")
    if not resemblyzer_weights_path.exists():
        raise FileNotFoundError(f"Missing Resemblyzer weights: {resemblyzer_weights_path}")
    if not phoneme_map_path.exists():
        raise FileNotFoundError(f"Missing phoneme map file: {phoneme_map_path}")
    min_phoneme_length = int(TRAIN_CONFIG["min_phoneme_length"])
    max_phoneme_length = int(TRAIN_CONFIG["max_phoneme_length"])
    raw_phoneme_map = load_phoneme_map(phoneme_map_path)
    phoneme_count_to_text_to_ps: dict[int, dict[str, str]] = {}
    for phoneme_count, text_to_ps in raw_phoneme_map.items():
        count_int = int(phoneme_count)
        if count_int < min_phoneme_length or count_int > max_phoneme_length:
            continue
        if not isinstance(text_to_ps, dict):
            raise ValueError(
                "Unsupported phoneme map format. Expected dict[int, dict[str, str]] "
                f"for bucket {count_int}, got {type(text_to_ps).__name__}."
            )
        cleaned_bucket: dict[str, str] = {}
        for sentence_text, phoneme_string in text_to_ps.items():
            sentence = str(sentence_text).strip()
            ps = str(phoneme_string).strip()
            if not sentence or not ps:
                continue
            if len(ps) != count_int:
                raise ValueError(
                    f"Map bucket length mismatch for bucket {count_int}: "
                    f"sentence={sentence!r} ps={ps!r} len(ps)={len(ps)}"
                )
            cleaned_bucket[sentence] = ps
        if cleaned_bucket:
            phoneme_count_to_text_to_ps[count_int] = cleaned_bucket
    if not phoneme_count_to_text_to_ps:
        raise ValueError(f"Phoneme map has no usable sentences: {phoneme_map_path}")
    validation_sentence_count = int(TRAIN_CONFIG["validation_sentence_count"])
    validation_anchor_sentences = [
        str(sentence).strip()
        for sentence in TRAIN_CONFIG["validation_anchor_sentences"]
        if str(sentence).strip() != ""
    ]
    validation_text_to_ps_by_length: dict[int, dict[str, str]] = {}
    for phoneme_length in sorted(phoneme_count_to_text_to_ps.keys()):
        text_to_ps_bucket = phoneme_count_to_text_to_ps[phoneme_length]
        if len(text_to_ps_bucket) < 2:
            continue
        reserved_sentence = random.choice(list(text_to_ps_bucket.keys()))
        reserved_ps = text_to_ps_bucket.pop(reserved_sentence)
        validation_text_to_ps_by_length[phoneme_length] = {reserved_sentence: reserved_ps}
    phoneme_count_to_sentences = {
        phoneme_count: list(text_to_ps.keys())
        for phoneme_count, text_to_ps in phoneme_count_to_text_to_ps.items()
        if text_to_ps
    }
    available_phoneme_lengths = sorted(phoneme_count_to_text_to_ps.keys())
    if not available_phoneme_lengths:
        raise ValueError("No trainable phoneme buckets found after validation reservation.")
    validation_available_phoneme_lengths = sorted(validation_text_to_ps_by_length.keys())
    if not validation_available_phoneme_lengths:
        raise ValueError("No validation phoneme buckets available after reservation.")
    reserved_validation_sentence_total = sum(
        len(text_to_ps) for text_to_ps in validation_text_to_ps_by_length.values()
    )
    sampling_center_length = int(TRAIN_CONFIG["sampling_center_length"])
    sampling_center_sigma = float(TRAIN_CONFIG["sampling_center_sigma"])
    sampling_center_peak_scale = float(TRAIN_CONFIG["sampling_center_peak_scale"])
    below_five_penalty_scale = float(TRAIN_CONFIG["below_five_penalty_scale"])
    if sampling_center_sigma <= 0.0:
        raise ValueError("sampling_center_sigma must be > 0")
    if sampling_center_peak_scale < 0.0:
        raise ValueError("sampling_center_peak_scale must be >= 0")
    if below_five_penalty_scale <= 0.0:
        raise ValueError("below_five_penalty_scale must be > 0")
    if below_five_penalty_scale > 1.0:
        raise ValueError("below_five_penalty_scale must be <= 1")
    sampling_mode = str(TRAIN_CONFIG["sampling_mode"]).strip()
    if sampling_mode != "centered_bucket_weighted_with_below_five_penalty":
        raise ValueError(
            "Unsupported sampling_mode. "
            f"Expected 'centered_bucket_weighted_with_below_five_penalty', got {sampling_mode!r}"
        )
    phoneme_length_counts = {
        phoneme_length: len(sentences)
        for phoneme_length, sentences in phoneme_count_to_sentences.items()
    }
    total_train_sentence_count = int(sum(phoneme_length_counts.values()))
    if total_train_sentence_count <= 0:
        raise ValueError("No trainable sentences available for centered sampling.")
    train_sampling_lengths = sorted(phoneme_length_counts.keys())
    train_sampling_weights: list[float] = []
    for length in train_sampling_lengths:
        bucket_count = int(phoneme_length_counts[length])
        z = (float(length) - float(sampling_center_length)) / sampling_center_sigma
        gaussian_peak = math.exp(-0.5 * z * z)
        weight = float(bucket_count) * (1.0 + sampling_center_peak_scale * gaussian_peak)
        if length < 5:
            weight *= below_five_penalty_scale
        train_sampling_weights.append(weight)
    if sum(train_sampling_weights) <= 0.0:
        raise ValueError("All train sampling weights are zero after centered weighting.")
    top_weighted_train_lengths = sorted(
        zip(train_sampling_lengths, train_sampling_weights),
        key=lambda item: item[1],
        reverse=True,
    )[:10]
    validation_pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    validation_anchor_candidates: list[dict[str, str | int]] = []
    for validation_anchor_sentence in validation_anchor_sentences:
        _normalized_text, tokens = validation_pipeline.g2p(validation_anchor_sentence)
        phoneme_chunks: list[str] = []
        for _gs, ps, _tks in validation_pipeline.en_tokenize(tokens):
            if not ps:
                continue
            phoneme_chunks.append(ps)
        selected_ps = "".join(phoneme_chunks)
        total_phonemes = len(selected_ps)
        if total_phonemes < min_phoneme_length or total_phonemes > max_phoneme_length:
            raise ValueError(
                "Validation anchor sentence phoneme length is out of range: "
                f"sentence={validation_anchor_sentence!r} total_phonemes={total_phonemes} "
                f"range={min_phoneme_length}-{max_phoneme_length}"
            )
        validation_anchor_candidates.append(
            {
                "sentence": validation_anchor_sentence,
                "ps": selected_ps,
                "total_phonemes": total_phonemes,
            }
        )
    if len(validation_anchor_candidates) == 0:
        raise ValueError("validation_anchor_sentences is empty")

    print(f"✅ Using phoneme map: {phoneme_map_path}")
    print(
        "✅ Loaded phoneme buckets: "
        f"count={len(available_phoneme_lengths)} "
        f"min={available_phoneme_lengths[0]} "
        f"max={available_phoneme_lengths[-1]}",
        flush=True,
    )
    print(
        "✅ Reserved validation sentences: "
        f"count={reserved_validation_sentence_total} "
        f"across_phoneme_lengths={len(validation_available_phoneme_lengths)}",
        flush=True,
    )
    print(
        "✅ Training phoneme sampler: "
        f"mode={sampling_mode} "
        f"length_buckets={len(train_sampling_lengths)} "
        f"total_train_sentences={total_train_sentence_count} "
        f"center_length={sampling_center_length} "
        f"center_sigma={sampling_center_sigma} "
        f"center_peak_scale={sampling_center_peak_scale} "
        f"below_five_penalty_scale={below_five_penalty_scale}",
        flush=True,
    )
    print(
        "✅ Training phoneme sampler top buckets: "
        + ", ".join(
            f"{length}:{weight:.1f}"
            for length, weight in top_weighted_train_lengths
        ),
        flush=True,
    )
    print(f"✅ Using Kokoro assets dir: {kokoro_root}")
    print(f"✅ Using Kokoro snippet dir: {kokoro_test_wavs_dir}")
    print(f"✅ Using ECAPA dir: {ecapa_dir}")
    print(f"✅ Using Resemblyzer weights: {resemblyzer_weights_path}")

    if gender == "both":
        voice_glob_prefixes = ("am_", "af_")
    elif gender == "male":
        voice_glob_prefixes = ("am_",)
    else:
        voice_glob_prefixes = ("af_",)
    voice_wav_paths = sorted(
        voice_wav_path
        for voice_glob_prefix in voice_glob_prefixes
        for voice_wav_path in kokoro_test_wavs_dir.glob(f"{voice_glob_prefix}*.wav")
    )
    if len(voice_wav_paths) == 0:
        raise FileNotFoundError(
            f"No {gender} Kokoro snippet WAVs "
            f"({', '.join(f'{voice_glob_prefix}*' for voice_glob_prefix in voice_glob_prefixes)}) "
            f"found in {kokoro_test_wavs_dir}"
        )

    def _to_mono_float32(audio_np: np.ndarray) -> np.ndarray:
        if isinstance(audio_np, np.ndarray) and audio_np.ndim == 2:
            audio_np = audio_np.mean(axis=1)
        return np.asarray(audio_np, dtype=np.float32)

    target_audio, target_sr = sf.read(str(ref_wav), dtype="float32")
    target_audio = _to_mono_float32(target_audio)
    if target_audio.size == 0:
        raise RuntimeError(f"Target reference audio is empty: {ref_wav}")

    # Reference pitch stats, measured once over the whole file rather than per
    # slice. Quiet frames are dropped: on digital silence the detector returns
    # values near freq_high, which are still inside the voiced band.
    pitch_p50_loss_weight = float(TRAIN_CONFIG["pitch_p50_loss_weight"])
    pitch_ceiling_weight = float(TRAIN_CONFIG["pitch_ceiling_weight"])
    pitch_ceiling_norm_frames = float(TRAIN_CONFIG["pitch_ceiling_norm_frames"])
    pitch_voiced_min_hz = float(TRAIN_CONFIG["pitch_voiced_min_hz"])
    pitch_voiced_max_hz = float(TRAIN_CONFIG["pitch_voiced_max_hz"])
    pitch_speech_min_db = float(TRAIN_CONFIG["pitch_speech_min_db"])
    gt_pitch_waveform = torch.from_numpy(target_audio).float().unsqueeze(0)
    gt_pitch_frames = torchaudio.functional.detect_pitch_frequency(
        gt_pitch_waveform,
        sample_rate=int(target_sr),
        frame_time=0.01,
        win_length=30,
        freq_low=int(pitch_voiced_min_hz),
        freq_high=int(pitch_voiced_max_hz),
    ).reshape(-1)
    pitch_frame_samples = int(round(0.01 * float(target_sr)))
    if pitch_frame_samples <= 0:
        raise RuntimeError(
            f"Pitch frame size is {pitch_frame_samples} samples at sample_rate={target_sr}"
        )
    gt_pitch_frame_count = int(gt_pitch_frames.numel())
    required_samples = gt_pitch_frame_count * pitch_frame_samples
    if int(target_audio.size) < required_samples:
        raise RuntimeError(
            "Reference audio is shorter than the pitch-frame span: "
            f"samples={int(target_audio.size)} required={required_samples} "
            f"frames={gt_pitch_frame_count} frame_samples={pitch_frame_samples} src={ref_wav}"
        )
    gt_pitch_frame_db = np.empty(gt_pitch_frame_count, dtype=np.float32)
    for frame_index in range(gt_pitch_frame_count):
        start = frame_index * pitch_frame_samples
        segment = target_audio[start : start + pitch_frame_samples]
        rms = float(np.sqrt(np.mean(np.square(segment)) + 1e-12))
        gt_pitch_frame_db[frame_index] = 20.0 * math.log10(rms + 1e-12)
    gt_pitch_speech_mask = torch.from_numpy(gt_pitch_frame_db >= pitch_speech_min_db)
    gt_pitch_in_band = gt_pitch_frames[
        gt_pitch_speech_mask
        & (gt_pitch_frames >= pitch_voiced_min_hz)
        & (gt_pitch_frames <= pitch_voiced_max_hz)
    ]
    if int(gt_pitch_in_band.numel()) == 0:
        raise RuntimeError(
            "No in-band speech GT pitch frames detected; cannot build pitch loss target "
            f"(band={pitch_voiced_min_hz:.0f}-{pitch_voiced_max_hz:.0f} Hz, "
            f"speech_min_db={pitch_speech_min_db:.1f}, src={ref_wav})"
        )
    gt_pitch_median_hz = float(gt_pitch_in_band.median().item())
    gt_pitch_mean_hz = float(gt_pitch_in_band.mean().item())
    gt_pitch_p10_hz = float(torch.quantile(gt_pitch_in_band, 0.10).item())
    gt_pitch_p85_hz = float(torch.quantile(gt_pitch_in_band, 0.85).item())
    gt_pitch_p90_hz = float(torch.quantile(gt_pitch_in_band, 0.90).item())
    gt_pitch_std_hz = float(gt_pitch_in_band.std().item())
    gt_pitch_voiced_frac = float(gt_pitch_in_band.numel()) / float(gt_pitch_frames.numel())
    gt_pitch_target_hz = gt_pitch_median_hz
    gt_pitch_p05_hz = float(torch.quantile(gt_pitch_in_band, 0.05).item())
    gt_pitch_p50_hz = gt_pitch_median_hz
    gt_pitch_ceiling_hz = gt_pitch_p85_hz
    gt_pitch_p95_hz = float(torch.quantile(gt_pitch_in_band, 0.95).item())
    print(
        "[pitch][gt_target] "
        f"target_hz={gt_pitch_target_hz:.2f} (median) "
        f"mean_hz={gt_pitch_mean_hz:.2f} "
        f"p05_hz={gt_pitch_p05_hz:.2f} "
        f"p10_hz={gt_pitch_p10_hz:.2f} "
        f"p85_hz={gt_pitch_p85_hz:.2f} "
        f"p90_hz={gt_pitch_p90_hz:.2f} "
        f"p95_hz={gt_pitch_p95_hz:.2f} "
        f"std_hz={gt_pitch_std_hz:.2f} "
        f"voiced_frac={gt_pitch_voiced_frac:.3f} "
        f"band={pitch_voiced_min_hz:.0f}-{pitch_voiced_max_hz:.0f}Hz "
        f"p50_weight={pitch_p50_loss_weight:.3g} "
        f"ceiling_weight={pitch_ceiling_weight:.3g} "
        f"ceiling_norm_frames={pitch_ceiling_norm_frames:.3g} "
        f"ceiling_hz={gt_pitch_ceiling_hz:.2f}(p85) "
        f"speech_min_db={pitch_speech_min_db:.1f} "
        f"speech_frames={int(gt_pitch_in_band.numel())}/{gt_pitch_frame_count} "
        "(measured once over speech frames of the target audio)",
        flush=True,
    )

    def _write_mono_16k_wav(audio_np: np.ndarray, sample_rate: int, output_path: str) -> None:
        wav = torch.from_numpy(_to_mono_float32(audio_np))
        if wav.ndim > 1:
            wav = wav.mean(dim=1)
        if sample_rate != 16000:
            wav = torchaudio.functional.resample(wav, sample_rate, 16000)
        sf.write(output_path, wav.cpu().numpy().astype(np.float32), 16000)

    def _sample_fixed_gt_snippet(audio_np: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float, float]:
        total_samples = int(audio_np.shape[0])
        fixed_end_samples = min(total_samples, int(15 * sample_rate))
        start_idx = 0
        end_idx = fixed_end_samples
        return (
            audio_np[start_idx:end_idx].astype(np.float32, copy=False),
            float(start_idx) / sample_rate,
            float(end_idx) / sample_rate,
        )

    def _sample_random_gt_snippet(audio_np: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float, float]:
        total_samples = int(audio_np.shape[0])
        min_len_samples = int(10 * sample_rate)
        max_len_samples = int(20 * sample_rate)
        if total_samples <= min_len_samples:
            start_idx = 0
            end_idx = total_samples
        else:
            span_max = min(max_len_samples, total_samples)
            span_len = random.randint(min_len_samples, span_max)
            start_idx = random.randint(0, total_samples - span_len)
            end_idx = start_idx + span_len
        return (
            audio_np[start_idx:end_idx].astype(np.float32, copy=False),
            float(start_idx) / sample_rate,
            float(end_idx) / sample_rate,
        )

    def _ecapa_embedding_from_audio_torch(wav: torch.Tensor, sample_rate: int) -> torch.Tensor:
        wav = wav.to(device=metric_device, dtype=torch.float32)
        if sample_rate != 16000:
            wav = torchaudio.functional.resample(
                wav.unsqueeze(0),
                sample_rate,
                16000,
            ).squeeze(0)
        ecapa_embed = verifier.encode_batch(wav.unsqueeze(0), normalize=False).float()
        return ecapa_embed

    def _resemblyzer_embedding_from_audio_torch(wav: torch.Tensor, sample_rate: int) -> torch.Tensor:
        wav = wav.to(device=metric_device, dtype=torch.float32)
        if sample_rate != resemblyzer_sample_rate:
            wav = torchaudio.functional.resample(
                wav.unsqueeze(0),
                sample_rate,
                resemblyzer_sample_rate,
            ).squeeze(0)
        wav_slices, mel_slices = VoiceEncoder.compute_partial_slices(
            int(wav.shape[0]),
            rate=1.3,
            min_coverage=0.75,
        )
        max_wave_length = wav_slices[-1].stop
        if max_wave_length >= int(wav.shape[0]):
            wav = torch.nn.functional.pad(wav, (0, max_wave_length - int(wav.shape[0])))
        resemblyzer_mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=resemblyzer_sample_rate,
            n_fft=int(resemblyzer_sample_rate * mel_window_length / 1000),
            hop_length=int(resemblyzer_sample_rate * mel_window_step / 1000),
            n_mels=mel_n_channels,
            power=2.0,
        ).to(metric_device)
        mel = resemblyzer_mel(wav).transpose(0, 1)
        partial_mels = [mel[s] for s in mel_slices]
        mels = torch.stack(partial_mels, dim=0)
        partial_embeds = resemblyzer_encoder(mels)
        raw_embed = partial_embeds.mean(dim=0)
        return raw_embed / torch.norm(raw_embed, p=2)

    def _similarities_between(
        gen_audio: torch.Tensor,
        gen_sr: int,
        ref_audio: torch.Tensor,
        ref_sr: int,
        *,
        ref_ecapa_embed: torch.Tensor | None = None,
        ref_resemblyzer_embed: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        gen_wav_torch = gen_audio.to(device=metric_device, dtype=torch.float32)
        ref_wav_torch = ref_audio.to(device=metric_device, dtype=torch.float32)
        gen_ecapa_embed = _ecapa_embedding_from_audio_torch(gen_wav_torch, gen_sr)
        if ref_ecapa_embed is None:
            ref_ecapa_embed_local = _ecapa_embedding_from_audio_torch(ref_wav_torch, ref_sr)
        else:
            ref_ecapa_embed_local = ref_ecapa_embed
        ecapa_similarity_local = verifier.similarity(
            ref_ecapa_embed_local,
            gen_ecapa_embed,
        ).squeeze()

        gen_resemblyzer_embed = _resemblyzer_embedding_from_audio_torch(gen_wav_torch, gen_sr)
        if ref_resemblyzer_embed is None:
            ref_resemblyzer_embed_local = _resemblyzer_embedding_from_audio_torch(ref_wav_torch, ref_sr)
        else:
            ref_resemblyzer_embed_local = ref_resemblyzer_embed
        resemblyzer_similarity_local = torch.nn.functional.cosine_similarity(
            ref_resemblyzer_embed_local.unsqueeze(0),
            gen_resemblyzer_embed.unsqueeze(0),
            dim=1,
        ).squeeze(0)

        combined_similarity_local = (
            weight_ecapa * ecapa_similarity_local
            + weight_resemblyzer * resemblyzer_similarity_local
        ) / (weight_ecapa + weight_resemblyzer)

        return {
            "ecapa_similarity": ecapa_similarity_local,
            "resemblyzer_similarity": resemblyzer_similarity_local,
            "combined_similarity": combined_similarity_local,
        }

    print("⏳ Initializing ECAPA and Resemblyzer for voice ranking ...", flush=True)
    verifier = SpeakerRecognition.from_hparams(
        source=str(ecapa_dir),
        savedir=str(ecapa_dir),
        run_opts={"device": "cuda:0"},
    )
    resemblyzer_encoder = VoiceEncoder(
        device=device,
        weights_fpath=str(resemblyzer_weights_path),
    )
    speechbrain_asr_dir = asset_paths["speechbrain_asr_dir"]
    asr_ctc_model = EncoderDecoderASR.from_hparams(
        source=str(speechbrain_asr_dir),
        savedir=str(speechbrain_asr_dir),
        run_opts={"device": "cuda:0"},
    )
    asr_ctc_model.mods = asr_ctc_model.mods.to(metric_device)
    asr_ctc_model.hparams.ctc_lin = asr_ctc_model.hparams.ctc_lin.to(metric_device)
    for model_param in asr_ctc_model.mods.parameters():
        model_param.requires_grad_(False)
    for model_param in asr_ctc_model.hparams.ctc_lin.parameters():
        model_param.requires_grad_(False)
    asr_ctc_tokenizer = asr_ctc_model.tokenizer
    asr_ctc_blank_index = int(asr_ctc_model.hparams.blank_index)
    asr_sample_rate = int(asr_ctc_model.hparams.sample_rate)
    ctc_weight = float(TRAIN_CONFIG["ctc_weight"])
    # UTMOSv2 differentiable naturalness loss (5 folds loaded, frozen; one fold
    # sampled at random per micro-step so each optimizer step averages ~3 folds
    # while keeping single-fold activation memory).
    # The SSL feature-extractor and librosa mel build are replaced with
    # torch-native ops so gradients flow from the synthesized waveform to MOS.
    def _utmos_ssl_encoder_forward(self, x):
        if isinstance(x, torch.Tensor):
            seqs = [x[i] for i in range(x.shape[0])]
        else:
            seqs = list(x)
        normed = []
        for seq in seqs:
            seq = seq.float()
            seq = (seq - seq.mean()) / torch.sqrt(seq.var(unbiased=False) + 1e-7)
            normed.append(seq)
        input_values = torch.stack(normed, dim=0)
        outputs = self.model(input_values, output_hidden_states=True)
        return outputs.hidden_states

    _UtmosSSLEncoder.forward = _utmos_ssl_encoder_forward

    utmos_models = []
    for utmos_fold in range(5):
        utmos_model = utmosv2.create_model(
            pretrained=True, config="fusion_stage3", fold=utmos_fold, device="cuda"
        )
        utmos_model._model.to(metric_device).eval()
        for model_param in utmos_model._model.parameters():
            model_param.requires_grad_(False)
        utmos_models.append(utmos_model)
    utmos_cfg = utmos_models[0]._cfg
    utmos_sample_rate = int(utmos_cfg.sr)
    utmos_mel_transforms = [
        torchaudio.transforms.MelSpectrogram(
            sample_rate=utmos_cfg.sr,
            n_fft=spec_cfg.n_fft,
            win_length=spec_cfg.win_length,
            hop_length=spec_cfg.hop_length,
            n_mels=spec_cfg.n_mels,
            f_min=0.0,
            f_max=utmos_cfg.sr / 2,
            power=2.0,
            norm="slaney",
            mel_scale="slaney",
            center=True,
        ).to(metric_device)
        for spec_cfg in utmos_cfg.dataset.specs
    ]
    utmos_resize = utmos_cfg.transform["valid"]
    utmos_dataset_map = _utmos_get_dataset_map(utmos_cfg)
    utmos_domain_d = torch.zeros(1, len(utmos_dataset_map), device=metric_device)
    utmos_domain_d[0, utmos_dataset_map["sarulab"]] = 1.0
    utmos_weight = float(TRAIN_CONFIG["utmos_weight"])
    utmos_target_mos = float(TRAIN_CONFIG["utmos_target_mos"])
    print("✅ Similarity models initialized", flush=True)

    gt_snippet_audio_fixed, gt_start_s_fixed, gt_end_s_fixed = _sample_fixed_gt_snippet(
        target_audio,
        target_sr,
    )
    gt_snippet_torch_fixed = torch.from_numpy(gt_snippet_audio_fixed).to(
        device=metric_device,
        dtype=torch.float32,
    )
    gt_ecapa_embed_fixed = _ecapa_embedding_from_audio_torch(gt_snippet_torch_fixed, target_sr)
    target_ecapa_embed = gt_ecapa_embed_fixed
    target_resemblyzer_embed = _resemblyzer_embedding_from_audio_torch(gt_snippet_torch_fixed, target_sr)

    weight_ecapa = float(TRAIN_CONFIG["voice_ranking_weight_ecapa"])
    weight_resemblyzer = float(TRAIN_CONFIG["voice_ranking_weight_resemblyzer"])
    if weight_ecapa + weight_resemblyzer <= 0.0:
        raise ValueError("voice ranking weights must sum to > 0")
    ecapa_loss_weight = float(TRAIN_CONFIG["ecapa_loss_weight"])
    resemblyzer_loss_weight = float(TRAIN_CONFIG["resemblyzer_loss_weight"])
    grad_clip_max_norm = float(TRAIN_CONFIG["grad_clip_max_norm"])
    print(
        "CTC guidance settings: "
        f"weight={ctc_weight:.3f} "
        f"blank_index={asr_ctc_blank_index} "
        f"sample_rate={asr_sample_rate}",
        flush=True,
    )
    print(
        "Similarity loss weights: "
        f"ecapa={ecapa_loss_weight:.3f} "
        f"resemblyzer={resemblyzer_loss_weight:.3f}",
        flush=True,
    )
    print(
        "Training objective weights: "
        f"ecapa={ecapa_loss_weight:.3f} "
        f"resemblyzer={resemblyzer_loss_weight:.3f} "
        f"ctc={ctc_weight:.3f} "
        f"utmos={utmos_weight:.3f} "
        f"utmos_target_mos={utmos_target_mos:.2f}",
        flush=True,
    )

    disallowed_voice_names = {
        str(voice_name) for voice_name in TRAIN_CONFIG["disallowed_voice_names"]
    }
    print(
        "🚫 Disallowed voices for selection: "
        f"{', '.join(sorted(disallowed_voice_names))}",
        flush=True,
    )
    voice_scores: list[dict] = []
    for voice_wav_path in voice_wav_paths:
        voice_name = voice_wav_path.stem
        if voice_name in disallowed_voice_names:
            print(f"⏭️ Skipping disallowed voice candidate: {voice_name}", flush=True)
            continue
        voice_audio, voice_sr = sf.read(str(voice_wav_path), dtype="float32")
        voice_audio = _to_mono_float32(voice_audio)
        if voice_audio.size == 0:
            raise RuntimeError(f"Voice snippet audio is empty: {voice_wav_path}")
        voice_audio_torch = torch.from_numpy(voice_audio).to(
            device=metric_device,
            dtype=torch.float32,
        )
        sims = _similarities_between(
            gen_audio=voice_audio_torch,
            gen_sr=voice_sr,
            ref_audio=gt_snippet_torch_fixed,
            ref_sr=target_sr,
            ref_ecapa_embed=target_ecapa_embed,
            ref_resemblyzer_embed=target_resemblyzer_embed,
        )
        voice_scores.append(
            {
                "voice": voice_name,
                "ecapa_similarity": float(sims["ecapa_similarity"].detach().item()),
                "resemblyzer_similarity": float(sims["resemblyzer_similarity"].detach().item()),
                "combined_similarity": float(sims["combined_similarity"].detach().item()),
            }
        )

    ranked_voice_scores = sorted(
        voice_scores,
        key=lambda row: row["combined_similarity"],
        reverse=True,
    )
    if len(ranked_voice_scores) == 0:
        raise RuntimeError(
            "No eligible Kokoro voices available after applying disallowed voice filter."
        )
    print(
        "Voice similarity ranking on fixed 0-15s GT target "
        f"(weights: ecapa={weight_ecapa:.2f}, "
        f"resemblyzer={weight_resemblyzer:.2f})",
        flush=True,
    )
    for rank_idx, row in enumerate(ranked_voice_scores[:10], start=1):
        print(
            f"#{rank_idx:02d} {row['voice']}: "
            f"combined={row['combined_similarity']:.6f} "
            f"(ecapa={row['ecapa_similarity']:.6f}, "
            f"resemblyzer={row['resemblyzer_similarity']:.6f})",
            flush=True,
        )

    selected_voice_name = str(ranked_voice_scores[0]["voice"])
    selected_voice_score = ranked_voice_scores[0]
    selected_voice_path = kokoro_voices_dir / f"{selected_voice_name}.pt"
    if not selected_voice_path.exists():
        raise FileNotFoundError(f"Selected Kokoro voice tensor not found: {selected_voice_path}")
    print(f"✅ Selected best-matching voice tensor: {selected_voice_path}", flush=True)
    print(
        "✅ Selected voice scores: "
        f"combined={selected_voice_score['combined_similarity']:.6f} "
        f"ecapa={selected_voice_score['ecapa_similarity']:.6f} "
        f"resemblyzer={selected_voice_score['resemblyzer_similarity']:.6f}",
        flush=True,
    )
    print(f"⏳ Loading Kokoro model on device={device} ...", flush=True)
    kokoro_model = KModel(
        repo_id="hexgrad/Kokoro-82M",
        config=str(kokoro_config_path),
        model=str(kokoro_model_path),
    ).to(device).eval()
    kokoro_pipeline = KPipeline(
        lang_code="a",
        repo_id="hexgrad/Kokoro-82M",
        model=kokoro_model,
    )
    print("✅ Kokoro model/pipeline loaded", flush=True)
    print("⏳ Loading base voice style ...", flush=True)
    loaded_voice_pack = kokoro_pipeline.load_voice(str(selected_voice_path)).to(kokoro_model.device)
    base_voice_pack = loaded_voice_pack.detach().clone()
    if base_voice_pack.ndim == 2:
        selected_voice_pack_view = base_voice_pack
    elif base_voice_pack.ndim == 3 and int(base_voice_pack.shape[1]) == 1:
        selected_voice_pack_view = base_voice_pack[:, 0, :]
    else:
        raise ValueError(
            "Unsupported selected voice tensor shape. "
            f"Expected [rows, dim] or [rows, 1, dim], got {tuple(base_voice_pack.shape)}"
        )
    voice_pack_dim = int(selected_voice_pack_view.shape[1])
    timbre_dim = voice_pack_dim
    finetune_lr = float(TRAIN_CONFIG["finetune_lr"])
    timbre_adapter_lr = float(TRAIN_CONFIG["timbre_adapter_lr"])
    finetune_drift_penalty_weight = float(
        TRAIN_CONFIG["finetune_drift_penalty_weight"]
    )
    timbre_adapter_drift_penalty_weight = float(
        TRAIN_CONFIG["timbre_adapter_drift_penalty_weight"]
    )
    prosody_adapter_lr = float(TRAIN_CONFIG["prosody_adapter_lr"])
    prosody_adapter_drift_penalty_weight = float(
        TRAIN_CONFIG["prosody_adapter_drift_penalty_weight"]
    )
    lr_decay_start_iter = int(TRAIN_CONFIG["lr_decay_start_iter"])
    lr_decay_end_iter = int(TRAIN_CONFIG["lr_decay_end_iter"])

    def _lr_decay_factor(step_idx: int) -> float:
        if step_idx < lr_decay_start_iter:
            return 1.0
        if step_idx >= lr_decay_end_iter:
            return 0.0
        decay_span = lr_decay_end_iter - lr_decay_start_iter
        return float(lr_decay_end_iter - step_idx) / float(decay_span)

    for model_param in kokoro_model.parameters():
        model_param.requires_grad_(False)
    for model_param in verifier.parameters():
        model_param.requires_grad_(False)
    for model_param in resemblyzer_encoder.parameters():
        model_param.requires_grad_(False)
    finetune_params: list[torch.nn.Parameter] = []
    finetune_param_names: list[str] = []

    def _unfreeze_full_block(root_module: torch.nn.Module, prefix: str) -> tuple[int, int]:
        tensor_count = 0
        param_count = 0
        for param_name, param in root_module.named_parameters():
            param.requires_grad_(True)
            finetune_params.append(param)
            finetune_param_names.append(f"{prefix}.{param_name}")
            tensor_count += 1
            param_count += param.numel()
        return tensor_count, param_count

    # Correction layers: decoder.encode, decoder.decode, and the whole generator.
    # They train at finetune_lr under the drift penalty.
    encode_ft_tensors, encode_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.encode, "decoder.encode"
    )
    decode_ft_tensors, decode_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.decode, "decoder.decode"
    )
    resblocks_ft_tensors, resblocks_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.generator.resblocks, "decoder.generator.resblocks"
    )
    noise_res_ft_tensors, noise_res_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.generator.noise_res, "decoder.generator.noise_res"
    )
    ups_ft_tensors, ups_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.generator.ups, "decoder.generator.ups"
    )
    noise_convs_ft_tensors, noise_convs_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.generator.noise_convs, "decoder.generator.noise_convs"
    )
    conv_post_ft_tensors, conv_post_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.generator.conv_post, "decoder.generator.conv_post"
    )
    m_source_ft_tensors, m_source_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.generator.m_source, "decoder.generator.m_source"
    )
    generator_ft_tensors = (
        resblocks_ft_tensors + noise_res_ft_tensors + ups_ft_tensors
        + noise_convs_ft_tensors + conv_post_ft_tensors + m_source_ft_tensors
    )
    generator_ft_params = (
        resblocks_ft_params + noise_res_ft_params + ups_ft_params
        + noise_convs_ft_params + conv_post_ft_params + m_source_ft_params
    )
    # The predictor's F0 and N stacks and their output heads are also correction
    # layers. The shared LSTM and the duration path stay frozen.
    f0_ft_tensors, f0_ft_params = _unfreeze_full_block(
        kokoro_model.predictor.F0, "predictor.F0"
    )
    n_ft_tensors, n_ft_params = _unfreeze_full_block(
        kokoro_model.predictor.N, "predictor.N"
    )
    f0_proj_ft_tensors, f0_proj_ft_params = _unfreeze_full_block(
        kokoro_model.predictor.F0_proj, "predictor.F0_proj"
    )
    n_proj_ft_tensors, n_proj_ft_params = _unfreeze_full_block(
        kokoro_model.predictor.N_proj, "predictor.N_proj"
    )
    predictor_ft_tensors = (
        f0_ft_tensors + n_ft_tensors + f0_proj_ft_tensors + n_proj_ft_tensors
    )
    predictor_ft_params = (
        f0_ft_params + n_ft_params + f0_proj_ft_params + n_proj_ft_params
    )
    f0_conv_ft_tensors, f0_conv_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.F0_conv, "decoder.F0_conv"
    )
    n_conv_ft_tensors, n_conv_ft_params = _unfreeze_full_block(
        kokoro_model.decoder.N_conv, "decoder.N_conv"
    )
    decoder_curve_ft_tensors = f0_conv_ft_tensors + n_conv_ft_tensors
    decoder_curve_ft_params = f0_conv_ft_params + n_conv_ft_params
    decoder_ft_tensor_count = (
        encode_ft_tensors + decode_ft_tensors + generator_ft_tensors
        + predictor_ft_tensors + decoder_curve_ft_tensors
    )
    decoder_ft_param_count = (
        encode_ft_params + decode_ft_params + generator_ft_params
        + predictor_ft_params + decoder_curve_ft_params
    )

    _FT_CATEGORIES = ("adain_fc", "norm_affine", "conv")

    def _ft_category(name: str) -> str:
        if ".fc." in name:
            return "adain_fc"
        if ".norm." in name:
            return "norm_affine"
        return "conv"

    finetune_category_tensor_counts = {category: 0 for category in _FT_CATEGORIES}
    finetune_category_param_counts = {category: 0 for category in _FT_CATEGORIES}
    for _ft_name, _ft_param in zip(finetune_param_names, finetune_params):
        _cat = _ft_category(_ft_name)
        finetune_category_tensor_counts[_cat] += 1
        finetune_category_param_counts[_cat] += _ft_param.numel()

    print(
        "✅ Adapter + correction fine-tune: decoder.encode + decoder.decode + "
        "FULL generator (resblocks + noise_res + ups + noise_convs + conv_post + m_source) "
        f"(encode: tensors={encode_ft_tensors} params={encode_ft_params:,} | "
        f"decode: tensors={decode_ft_tensors} params={decode_ft_params:,} | "
        f"resblocks: tensors={resblocks_ft_tensors} params={resblocks_ft_params:,} | "
        f"noise_res: tensors={noise_res_ft_tensors} params={noise_res_ft_params:,} | "
        f"ups: tensors={ups_ft_tensors} params={ups_ft_params:,} | "
        f"noise_convs: tensors={noise_convs_ft_tensors} params={noise_convs_ft_params:,} | "
        f"conv_post: tensors={conv_post_ft_tensors} params={conv_post_ft_params:,} | "
        f"m_source: tensors={m_source_ft_tensors} params={m_source_ft_params:,} | "
        f"predictor.F0: tensors={f0_ft_tensors} params={f0_ft_params:,} | "
        f"predictor.N: tensors={n_ft_tensors} params={n_ft_params:,} | "
        f"predictor.F0_proj: tensors={f0_proj_ft_tensors} params={f0_proj_ft_params:,} | "
        f"predictor.N_proj: tensors={n_proj_ft_tensors} params={n_proj_ft_params:,} | "
        f"decoder.F0_conv: tensors={f0_conv_ft_tensors} params={f0_conv_ft_params:,} | "
        f"decoder.N_conv: tensors={n_conv_ft_tensors} params={n_conv_ft_params:,} | "
        f"total correction tensors={decoder_ft_tensor_count} params={decoder_ft_param_count:,} "
        f"lr={finetune_lr:.6g} drift_penalty_w={finetune_drift_penalty_weight:.3g}); "
        "F0/N pitch+energy + decoder F0/N curve convs unfrozen (correction); "
        "shared LSTM + duration path FROZEN. "
        "Identity carried by the timbre+prosody adapters (below); these layers are correction-only.",
        flush=True,
    )
    print(
        "   [decoder_ft] trainable breakdown by sub-layer: "
        + " ".join(
            f"{category}(tensors={finetune_category_tensor_counts[category]},"
            f"params={finetune_category_param_counts[category]:,})"
            for category in _FT_CATEGORIES
        ),
        flush=True,
    )

    # Timbre and prosody adapters: full affines on each 128-d half of the style
    # vector, identity at init, shared by every voice-pack row. Each has its own
    # optimizer group and its own pull toward identity.
    timbre_adapter_dim = 128
    timbre_adapter_W = torch.nn.Parameter(
        torch.eye(timbre_adapter_dim, device=kokoro_model.device)
    )
    timbre_adapter_b = torch.nn.Parameter(
        torch.zeros(timbre_adapter_dim, device=kokoro_model.device)
    )
    prosody_adapter_dim = 128
    prosody_adapter_W = torch.nn.Parameter(
        torch.eye(prosody_adapter_dim, device=kokoro_model.device)
    )
    prosody_adapter_b = torch.nn.Parameter(
        torch.zeros(prosody_adapter_dim, device=kokoro_model.device)
    )
    timbre_adapter_params = [timbre_adapter_W, timbre_adapter_b]
    prosody_adapter_params = [prosody_adapter_W, prosody_adapter_b]
    adapter_params = timbre_adapter_params + prosody_adapter_params
    adapter_param_names = [
        "timbre_adapter.W",
        "timbre_adapter.b",
        "prosody_adapter.W",
        "prosody_adapter.b",
    ]
    adapter_drift_penalty_by_param = {
        "timbre_adapter.W": timbre_adapter_drift_penalty_weight,
        "timbre_adapter.b": timbre_adapter_drift_penalty_weight,
        "prosody_adapter.W": prosody_adapter_drift_penalty_weight,
        "prosody_adapter.b": prosody_adapter_drift_penalty_weight,
    }
    adapter_init_snapshot = {
        name: param.detach().clone()
        for name, param in zip(adapter_param_names, adapter_params)
    }

    def _adapter_drift_l2_by_param() -> dict[str, float]:
        out: dict[str, float] = {}
        for name, param in zip(adapter_param_names, adapter_params):
            delta = param.detach() - adapter_init_snapshot[name]
            out[name] = math.sqrt(float(torch.sum(delta * delta).item()))
        return out

    def _adapter_grad_l2_by_param() -> dict[str, float]:
        out: dict[str, float] = {}
        for name, param in zip(adapter_param_names, adapter_params):
            if param.grad is None:
                out[name] = 0.0
                continue
            out[name] = math.sqrt(float(torch.sum(param.grad * param.grad).item()))
        return out

    print(
        "✅ Timbre + prosody adapters: FULL affine on EACH half of the style vector "
        f"(timbre W {timbre_adapter_dim}x{timbre_adapter_dim} + b on ref_s[:, :128]; "
        f"prosody W {prosody_adapter_dim}x{prosody_adapter_dim} + b on ref_s[:, 128:]; "
        "both W init=I, b init=0, "
        f"timbre[lr={timbre_adapter_lr:.6g}, drift_penalty_w={timbre_adapter_drift_penalty_weight:.3g}] "
        f"prosody[lr={prosody_adapter_lr:.6g}, drift_penalty_w={prosody_adapter_drift_penalty_weight:.3g}] "
        "(restoring force toward identity)). "
        "Primary speaker-identity carriers; row-agnostic, bakeable into a voicepack.",
        flush=True,
    )

    trainable_param_names = [
        param_name
        for param_name, model_param in kokoro_model.named_parameters()
        if model_param.requires_grad
    ]

    finetune_init_snapshot = {
        name: param.detach().clone()
        for name, param in zip(finetune_param_names, finetune_params)
    }

    def _finetune_drift_l2() -> float:
        total = 0.0
        for name, param in zip(finetune_param_names, finetune_params):
            delta = param.detach() - finetune_init_snapshot[name]
            total += float(torch.sum(delta * delta).item())
        return math.sqrt(total)

    def _finetune_grad_l2() -> float:
        total = 0.0
        for param in finetune_params:
            if param.grad is None:
                continue
            total += float(torch.sum(param.grad * param.grad).item())
        return math.sqrt(total)

    def _finetune_drift_l2_by_category() -> dict[str, float]:
        sums = {category: 0.0 for category in _FT_CATEGORIES}
        for name, param in zip(finetune_param_names, finetune_params):
            delta = param.detach() - finetune_init_snapshot[name]
            sums[_ft_category(name)] += float(torch.sum(delta * delta).item())
        return {category: math.sqrt(value) for category, value in sums.items()}

    def _finetune_grad_l2_by_category() -> dict[str, float]:
        sums = {category: 0.0 for category in _FT_CATEGORIES}
        for name, param in zip(finetune_param_names, finetune_params):
            if param.grad is None:
                continue
            sums[_ft_category(name)] += float(torch.sum(param.grad * param.grad).item())
        return {category: math.sqrt(value) for category, value in sums.items()}

    # Group order is read back for LR logging: timbre, prosody, correction.
    optimizer = torch.optim.Adam(
        [
            {"params": timbre_adapter_params, "lr": timbre_adapter_lr},
            {"params": prosody_adapter_params, "lr": prosody_adapter_lr},
            {"params": finetune_params, "lr": finetune_lr},
        ]
    )
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=_lr_decay_factor
    )
    # cuDNN RNN backward requires training mode for these LSTMs.
    kokoro_model.predictor.lstm.train()
    kokoro_model.predictor.shared.train()
    resemblyzer_encoder.lstm.train()
    torch.backends.cudnn.enabled = False
    print("✅ Base voice style loaded", flush=True)
    print("✅ Base style is fixed to selected voice", flush=True)
    wandb_run_name = (
        wandb_name.strip()
        if wandb_name.strip() != ""
        else output_path.name
    )
    wandb_url = ""
    wandb = None
    if wandb_enabled:
        import os
        import wandb as wandb_module
        wandb = wandb_module
        wandb.init(
        project=os.environ["WANDB_PROJECT"].strip(),
        job_type="forward-pass",
        name=wandb_run_name,
        config={
            "ref_wav_name": ref_wav.name,
            "gender": gender,
            "iterations": int(TRAIN_CONFIG["iterations"]),
            "gradient_accumulation_steps": int(TRAIN_CONFIG["gradient_accumulation_steps"]),
            "lr_decay_start_iter": int(TRAIN_CONFIG["lr_decay_start_iter"]),
            "lr_decay_end_iter": int(TRAIN_CONFIG["lr_decay_end_iter"]),
            "validation_sentence_count": validation_sentence_count,
            "validation_phoneme_min": min_phoneme_length,
            "validation_phoneme_max": max_phoneme_length,
            "validation_phoneme_bucket_count": len(validation_available_phoneme_lengths),
            "sampling_mode": sampling_mode,
            "sampling_length_bucket_count": len(train_sampling_lengths),
            "sampling_total_train_sentences": total_train_sentence_count,
            "sampling_weighting": "bucket_count_with_center_gaussian_and_below_five_penalty",
            "sampling_center_length": sampling_center_length,
            "sampling_center_sigma": sampling_center_sigma,
            "sampling_center_peak_scale": sampling_center_peak_scale,
            "sampling_below_five_penalty_scale": below_five_penalty_scale,
            "ctc_weight": ctc_weight,
            "ecapa_loss_weight": ecapa_loss_weight,
            "resemblyzer_loss_weight": resemblyzer_loss_weight,
            "base_style_trainable": False,
            "finetune_lr": finetune_lr,
            "timbre_adapter_lr": timbre_adapter_lr,
            "timbre_adapter_kind": "full_affine",
            "timbre_adapter_drift_penalty_weight": timbre_adapter_drift_penalty_weight,
            "prosody_adapter_kind": "full_affine",
            "prosody_adapter_lr": prosody_adapter_lr,
            "prosody_adapter_drift_penalty_weight": prosody_adapter_drift_penalty_weight,
            "predictor_f0_n_unfrozen": True,
            "finetune_drift_penalty_weight": finetune_drift_penalty_weight,
            "finetune_stage": "adapter_plus_encode_decode_resblocks_noiseres",
            "finetune_trainable_tensor_count": decoder_ft_tensor_count,
            "finetune_trainable_param_count": decoder_ft_param_count,
            "selected_voice": selected_voice_name,
            "selected_voice_combined_similarity": selected_voice_score["combined_similarity"],
            "selected_voice_ecapa_similarity": selected_voice_score["ecapa_similarity"],
            "selected_voice_resemblyzer_similarity": selected_voice_score["resemblyzer_similarity"],
            "voice_timbre_dim": timbre_dim,
            "base_style_mode": "selected_voice_fixed",
        },
        )
        if wandb.run is None or not wandb.run.url:
            raise RuntimeError("W&B started without a run URL")
        wandb_url = str(wandb.run.url)
        print(f"✅ Weights & Biases initialized: {wandb_url}", flush=True)
    else:
        print("W&B logging disabled", flush=True)
    kokoro_sample_rate_hz = 24000

    def _input_ids_from_phonemes(ps: str) -> torch.LongTensor:
        input_ids_list = [kokoro_model.vocab[p] for p in ps if kokoro_model.vocab.get(p) is not None]
        if len(input_ids_list) + 2 > kokoro_model.context_length:
            raise ValueError(
                f"Phoneme length exceeds model context: {len(input_ids_list)+2} > "
                f"{kokoro_model.context_length}"
            )
        return torch.LongTensor([0, *input_ids_list, 0]).to(kokoro_model.device)

    # Holder for the most recent forward pass's predicted pitch curve (F0_pred,
    # in Hz). The training micro-step reads this right after rendering to build
    # a differentiable pitch loss.
    _forward_f0_capture: dict[str, torch.Tensor] = {}

    def _kokoro_forward_with_tokens(
        input_ids: torch.LongTensor,
        ref_s: torch.FloatTensor,
        speed_value: float,
        input_lengths: torch.LongTensor | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be rank-2 [B, T], got shape={tuple(input_ids.shape)}")
        batch_size = int(input_ids.shape[0])
        if input_lengths is None:
            input_lengths = torch.full(
                (batch_size,),
                input_ids.shape[-1],
                device=input_ids.device,
                dtype=torch.long,
            )
        if input_lengths.ndim != 1 or int(input_lengths.shape[0]) != batch_size:
            raise ValueError(
                f"input_lengths must be rank-1 with batch size {batch_size}, "
                f"got shape={tuple(input_lengths.shape)}"
            )
        if ref_s.ndim == 1:
            ref_s = ref_s.unsqueeze(0)
        if int(ref_s.shape[0]) != batch_size:
            raise ValueError(
                f"ref_s batch size must match input_ids batch size {batch_size}, "
                f"got shape={tuple(ref_s.shape)}"
            )
        text_mask = torch.arange(input_lengths.max(), device=input_ids.device).unsqueeze(0)
        text_mask = text_mask.expand(input_lengths.shape[0], -1).type_as(input_lengths)
        text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1)).to(kokoro_model.device)
        bert_dur = kokoro_model.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = kokoro_model.bert_encoder(bert_dur).transpose(-1, -2)
        # Prosody adapter: full affine on the prosody half before it drives the
        # duration encoder + F0/N predictor. prosody' = prosody @ W_p^T + b_p,
        # identity at init, row-agnostic (same W_p/b_p for every voicepack row).
        s = ref_s[:, 128:]
        s = s @ prosody_adapter_W.t() + prosody_adapter_b.unsqueeze(0)
        d = kokoro_model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _hidden = kokoro_model.predictor.lstm(d)
        duration = kokoro_model.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1) / speed_value
        pred_dur_rows: list[torch.LongTensor] = []
        frame_lengths: list[int] = []
        for batch_idx in range(batch_size):
            token_len = int(input_lengths[batch_idx].item())
            pred_dur_row = torch.round(duration[batch_idx, :token_len]).clamp(min=1).long()
            pred_dur_rows.append(pred_dur_row)
            frame_lengths.append(int(pred_dur_row.sum().item()))
        max_frames = max(frame_lengths)
        pred_aln_trg = torch.zeros(
            (batch_size, input_ids.shape[1], max_frames),
            device=kokoro_model.device,
            dtype=d.dtype,
        )
        for batch_idx in range(batch_size):
            token_len = int(input_lengths[batch_idx].item())
            pred_dur_row = pred_dur_rows[batch_idx]
            token_indices = torch.arange(token_len, device=kokoro_model.device)
            repeated_token_indices = torch.repeat_interleave(token_indices, pred_dur_row)
            frame_len = int(repeated_token_indices.shape[0])
            frame_indices = torch.arange(frame_len, device=kokoro_model.device)
            pred_aln_trg[batch_idx, repeated_token_indices, frame_indices] = 1.0
        en = d.transpose(-1, -2) @ pred_aln_trg
        f0_pred, n_pred = kokoro_model.predictor.F0Ntrain(en, s)
        # Stash the predicted pitch curve (Hz) for the pitch loss / diagnostics.
        _forward_f0_capture["f0_pred"] = f0_pred
        t_en = kokoro_model.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln_trg
        # Timbre adapter: full affine on the timbre half before it reaches the
        # decoder/generator. timbre' = timbre @ W^T + b, with W (dim x dim) and
        # b (dim,). Identity at init (W=I, b=0). Row-agnostic (same W/b for every
        # voicepack row).
        timbre_ref = ref_s[:, :128]
        timbre_ref = timbre_ref @ timbre_adapter_W.t() + timbre_adapter_b.unsqueeze(0)
        decoded = kokoro_model.decoder(asr, f0_pred, n_pred, timbre_ref)
        if decoded.ndim == 3 and decoded.shape[1] == 1:
            decoded = decoded.squeeze(1)
        if batch_size == 1:
            return decoded[0, : frame_lengths[0] * 600]
        audio_rows: list[torch.Tensor] = []
        for batch_idx in range(batch_size):
            audio_rows.append(decoded[batch_idx, : frame_lengths[batch_idx] * 600])
        return audio_rows

    def _ref_style_for_phoneme_length(phoneme_length: int) -> torch.FloatTensor:
        # No adapter: feed the FIXED base voice pack row for this phoneme length
        # straight into the model (timbre half -> decoder, prosody half -> F0/N).
        style = selected_voice_pack_view[phoneme_length - 1]
        if style.ndim == 1:
            style = style.unsqueeze(0)
        elif style.ndim != 2 or style.shape[0] != 1:
            raise ValueError(f"Unsupported style tensor shape from pack: {tuple(style.shape)}")
        return style.to(kokoro_model.device)

    def _render_sentence_audio_torch(sentence: str, ps: str, *, track_grad: bool) -> torch.Tensor:
        if len(ps) < min_phoneme_length or len(ps) > max_phoneme_length:
            raise ValueError(
                "Detected out-of-range phoneme length during synthesis: "
                f"expected_range={min_phoneme_length}-{max_phoneme_length} "
                f"got={len(ps)} sentence={sentence!r} ps={ps!r}"
            )
        input_ids = _input_ids_from_phonemes(ps).unsqueeze(0)
        ref_s = _ref_style_for_phoneme_length(len(ps))
        if track_grad:
            rendered_audio = _kokoro_forward_with_tokens(input_ids, ref_s, 1.0)
        else:
            with torch.no_grad():
                rendered_audio = _kokoro_forward_with_tokens(input_ids, ref_s, 1.0)
        if isinstance(rendered_audio, list):
            raise RuntimeError("Expected single-sample tensor output from _kokoro_forward_with_tokens")
        return rendered_audio.float()

    # Percentiles of the voiced pitch distribution that the contour-aware loss pins:
    # p05 (low end), p50 (center), p95 (high end / onsets). Order matters: it is the
    # same order used for the GT targets and all per-percentile diagnostics.
    pitch_quantiles_tuple = (0.05, 0.50, 0.95)

    def _synth_voiced_mean_pitch_hz(f0_pred: torch.Tensor) -> torch.Tensor:
        # Differentiable mean of the predicted pitch curve over voiced frames.
        # The voiced gate is selected from the detached curve (a mask, not a
        # threshold the gradient flows through); gradient still flows through the
        # selected F0_pred values, so this trains the prosody adapter + F0 layers.
        f0_flat = f0_pred.reshape(-1)
        voiced_mask = (f0_flat.detach() > pitch_voiced_min_hz).float()
        voiced_count = voiced_mask.sum()
        if float(voiced_count.item()) <= 0.0:
            return f0_flat.mean()
        return (f0_flat * voiced_mask).sum() / voiced_count

    def _synth_voiced_percentiles_hz(f0_pred: torch.Tensor) -> torch.Tensor:
        # Differentiable percentiles (p05/p50/p95) of the predicted pitch curve over
        # voiced frames. Voiced selection uses the detached curve (a boolean mask, not
        # a path the gradient flows through); gradient still flows through the selected
        # F0_pred values via torch.quantile, so this trains the prosody adapter + F0
        # layers on the whole pitch CONTOUR (low/mid/high), not just its mean.
        f0_flat = f0_pred.reshape(-1)
        voiced = f0_flat[f0_flat.detach() > pitch_voiced_min_hz]
        if int(voiced.numel()) == 0:
            voiced = f0_flat
        quantiles = torch.tensor(
            pitch_quantiles_tuple, device=voiced.device, dtype=voiced.dtype
        )
        return torch.quantile(voiced, quantiles)

    def _synth_ceiling_overshoot(
        f0_pred: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        # Per-frame high-pitch ceiling penalty on the PREDICTED pitch curve.
        # A single-percentile ceiling (e.g. relu(synth_p95 - GT_p85)) only constrains
        # one order statistic: every frame above synth p95, exactly the high-pitched
        # onset on a long utterance, is left free, and torch.quantile only feeds
        # gradient to the one frame AT p95. Here we instead hinge EVERY voiced frame
        # against the fixed GT ceiling, so each frame above it gets a direct downward
        # gradient regardless of position. Reduction is a SUM of the relative overshoot
        # over offending frames divided by a FIXED frame normalizer (pitch_ceiling_norm
        # _frames), NOT the offender count. So d(loss)/d(f0_i) = weight / (ceiling *
        # norm) is the SAME constant for every over-ceiling frame, no matter how many
        # offend or how long the utterance is. (Dividing by the offender count, as the
        # previous mean-over-offenders version did, made the per-frame pull ∝ 1/n_over,
        # i.e. it went soft exactly when the whole curve rode high (~70% of frames over),
        # which is how the curve kept drifting up all run.) The total penalty now
        # scales with how many frames cheat, which is the correct signal. Returns the
        # differentiable summed relative overshoot plus no-grad diagnostics: worst
        # single-frame overshoot (Hz) and fraction of voiced frames over the ceiling.
        # Differentiable directly on F0_pred (Hz); no straight-through needed.
        f0_flat = f0_pred.reshape(-1)
        voiced = f0_flat[f0_flat.detach() > pitch_voiced_min_hz]
        if int(voiced.numel()) == 0:
            voiced = f0_flat
        overshoot_hz = torch.relu(voiced - gt_pitch_ceiling_hz)
        n_over = int((voiced.detach() > gt_pitch_ceiling_hz).sum().item())
        summed_overshoot_rel = overshoot_hz.sum() / (
            gt_pitch_ceiling_hz * pitch_ceiling_norm_frames
        )
        max_overshoot_hz = float(overshoot_hz.detach().max().item())
        over_frac = float(n_over) / float(max(int(voiced.numel()), 1))
        return summed_overshoot_rel, max_overshoot_hz, over_frac

    def _synth_voiced_frac(f0_pred: torch.Tensor) -> float:
        f0_flat = f0_pred.detach().reshape(-1)
        return float((f0_flat > pitch_voiced_min_hz).float().mean().item())

    def _measured_pitch_stats_hz(
        audio: torch.Tensor, sample_rate: int
    ) -> tuple[float, torch.Tensor]:
        # Acoustic pitch of the rendered waveform (NCCF), no-grad. Returns the mean
        # and the p05/p50/p95 percentiles. The percentile values are what the
        # straight-through pitch loss is pinned to; F0_pred supplies the gradient.
        wav = audio.detach().float()
        if wav.ndim > 1:
            wav = wav.mean(dim=0)
        frames = torchaudio.functional.detect_pitch_frequency(
            wav.unsqueeze(0).cpu(),
            sample_rate=int(sample_rate),
            frame_time=0.01,
            win_length=30,
            freq_low=int(pitch_voiced_min_hz),
            freq_high=int(pitch_voiced_max_hz),
        ).reshape(-1)
        in_band = frames[
            (frames >= pitch_voiced_min_hz) & (frames <= pitch_voiced_max_hz)
        ]
        quantiles = torch.tensor(pitch_quantiles_tuple, dtype=in_band.dtype)
        if int(in_band.numel()) == 0:
            return 0.0, torch.zeros_like(quantiles)
        return float(in_band.mean().item()), torch.quantile(in_band, quantiles)

    def _sample_training_sentence_and_phonemes() -> tuple[int, str, str, str]:
        sampled_length = int(
            random.choices(train_sampling_lengths, weights=train_sampling_weights, k=1)[0]
        )
        bucket_sentences = phoneme_count_to_sentences[sampled_length]
        sentence = str(random.choice(bucket_sentences))
        ps = str(phoneme_count_to_text_to_ps[sampled_length][sentence])
        return (sampled_length, sentence, ps, "centered_bucket_weighted")

    def _utmos_power_to_db(spec: torch.Tensor) -> torch.Tensor:
        amin = 1e-10
        log_spec = 10.0 * torch.log10(torch.clamp(spec, min=amin))
        log_spec = log_spec - 10.0 * torch.log10(torch.clamp(spec.max(), min=amin))
        return torch.clamp(log_spec, min=-80.0)

    def _utmos_take(wav: torch.Tensor, start: int, length: int) -> torch.Tensor:
        seg = wav[start : start + length]
        if seg.shape[0] < length:
            reps = length // max(seg.shape[0], 1) + 1
            seg = seg.repeat(reps)[:length]
        return seg

    def _utmos_features_from_audio_torch(
        audio: torch.Tensor, sample_rate: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wav = audio.float()
        if wav.ndim > 1:
            wav = wav.mean(dim=0)
        if sample_rate != utmos_sample_rate:
            wav = torchaudio.functional.resample(
                wav.unsqueeze(0),
                sample_rate,
                utmos_sample_rate,
            ).squeeze(0)
        wav = wav.to(metric_device)

        ssl_len = int(utmos_cfg.dataset.ssl.duration * utmos_cfg.sr)
        ssl_start = max((wav.shape[0] - ssl_len) // 2, 0)
        x1 = _utmos_take(wav, ssl_start, ssl_len).unsqueeze(0)

        frame_len = int(utmos_cfg.dataset.spec_frames.frame_sec * utmos_cfg.sr)
        num_frames = int(utmos_cfg.dataset.spec_frames.num_frames)
        usable = max(wav.shape[0] - frame_len, 0)
        frame_starts = [
            int(round(j * usable / max(num_frames - 1, 1))) for j in range(num_frames)
        ]
        specs = []
        for frame_start in frame_starts:
            frame = _utmos_take(wav, frame_start, frame_len)
            for spec_idx, spec_cfg in enumerate(utmos_cfg.dataset.specs):
                mel = utmos_mel_transforms[spec_idx](frame)
                mel_db = _utmos_power_to_db(mel)
                mel_norm = (mel_db + spec_cfg.norm) / spec_cfg.norm
                img = mel_norm.unsqueeze(0).expand(3, -1, -1)
                img = utmos_resize(img)
                specs.append(img)
        x2 = torch.stack(specs, dim=0).unsqueeze(0)
        return x1, x2

    def _utmos_mos_from_audio_torch(audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        x1, x2 = _utmos_features_from_audio_torch(audio, sample_rate)
        chosen_utmos_model = random.choice(utmos_models)
        return chosen_utmos_model._model(x1, x2, utmos_domain_d).reshape(-1)[0]

    def _utmos_mos_all_folds(audio: torch.Tensor, sample_rate: int) -> list[float]:
        # Deterministic naturalness readout: run every loaded fold and return all
        # five MOS values so cross-run comparison isn't polluted by random-fold
        # selection. Used for logging only (no_grad expected at call site).
        x1, x2 = _utmos_features_from_audio_torch(audio, sample_rate)
        return [
            float(utmos_model._model(x1, x2, utmos_domain_d).reshape(-1)[0].item())
            for utmos_model in utmos_models
        ]

    with torch.no_grad():
        gt_utmos_all_folds = _utmos_mos_all_folds(gt_snippet_torch_fixed, target_sr)
    gt_utmos_mos_value = sum(gt_utmos_all_folds) / float(len(gt_utmos_all_folds))
    gt_utmos_mos_min = min(gt_utmos_all_folds)
    gt_utmos_mos_max = max(gt_utmos_all_folds)
    print(
        "[utmos][gt_baseline] "
        f"gt_mos={gt_utmos_mos_value:.4f} "
        f"gt_mos_min={gt_utmos_mos_min:.4f} "
        f"gt_mos_max={gt_utmos_mos_max:.4f} "
        f"gt_mos_spread={gt_utmos_mos_max - gt_utmos_mos_min:.4f} "
        f"per_fold=[{', '.join(f'{v:.4f}' for v in gt_utmos_all_folds)}] "
        f"target_mos={utmos_target_mos:.2f} "
        f"weight={utmos_weight:.3f} "
        "(human GT ceiling, mean over all 5 folds; tune utmos_target_mos near/above this)",
        flush=True,
    )

    def _normalize_transcript_for_ctc(text: str) -> str:
        normalized = text.upper()
        normalized = re.sub(r"[^A-Z0-9'\s]", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    def _encode_ctc_targets(normalized_text: str) -> torch.LongTensor:
        token_ids = [int(token_id) for token_id in asr_ctc_tokenizer.encode_as_ids(normalized_text)]
        if len(token_ids) == 0:
            raise ValueError("Normalized text produced an empty token sequence for CTC.")
        return torch.LongTensor(token_ids).to(metric_device)

    def _ctc_loss_for_sentence(audio: torch.Tensor, text: str, sample_rate: int) -> tuple[torch.Tensor, str]:
        normalized_text = _normalize_transcript_for_ctc(text)
        if len(normalized_text) == 0:
            raise ValueError(f"Normalized transcript is empty for text: {text}")
        wav = audio.float()
        if wav.ndim > 1:
            wav = wav.mean(dim=0)
        if sample_rate != asr_sample_rate:
            wav = torchaudio.functional.resample(
                wav.unsqueeze(0),
                sample_rate,
                asr_sample_rate,
            ).squeeze(0)
        wav = wav.to(metric_device)
        wav_batch = wav.unsqueeze(0)
        wav_lens = torch.ones(1, device=metric_device)
        encoded = asr_ctc_model.mods.encoder(wav_batch, wav_lens)
        encoded = asr_ctc_model.hparams.ctc_lin(encoded)
        log_probs = asr_ctc_model.hparams.log_softmax(encoded)
        target_ids = _encode_ctc_targets(normalized_text).unsqueeze(0)
        target_lens = torch.ones(1, device=metric_device)
        ctc_value = speechbrain_ctc_loss(
            log_probs=log_probs,
            targets=target_ids,
            input_lens=wav_lens,
            target_lens=target_lens,
            blank_index=asr_ctc_blank_index,
            reduction="mean",
        )
        return ctc_value, normalized_text

    iterations = int(TRAIN_CONFIG["iterations"])
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    gradient_accumulation_steps = int(TRAIN_CONFIG["gradient_accumulation_steps"])
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1")
    checkpoint_every_iterations = int(TRAIN_CONFIG["checkpoint_every_iterations"])
    checkpoint_dir = output_path
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainable_param_name_set = set(trainable_param_names)

    def _build_voice_bundle_payload(
        elapsed_ms_value: float,
        checkpoint_iteration: int,
    ) -> dict:
        finetuned_model_state = {
            param_name: model_param.detach().cpu()
            for param_name, model_param in kokoro_model.named_parameters()
            if param_name in trainable_param_name_set
        }
        return {
            "format_version": 3,
            "selected_voice_name": selected_voice_name,
            "gender": gender,
            "ref_wav_name": ref_wav.name,
            "finetune_lr": finetune_lr,
            "finetune_trainable_tensor_count": decoder_ft_tensor_count,
            "finetune_trainable_param_count": decoder_ft_param_count,
            "finetuned_param_names": trainable_param_names,
            "finetuned_model_state": finetuned_model_state,
            "timbre_adapter_dim": timbre_adapter_dim,
            "timbre_adapter_kind": "full_affine",
            "timbre_adapter_lr": timbre_adapter_lr,
            "timbre_adapter_drift_penalty_weight": timbre_adapter_drift_penalty_weight,
            "finetune_drift_penalty_weight": finetune_drift_penalty_weight,
            "timbre_adapter_state": {
                "W": timbre_adapter_W.detach().cpu(),
                "b": timbre_adapter_b.detach().cpu(),
            },
            "prosody_adapter_dim": prosody_adapter_dim,
            "prosody_adapter_kind": "full_affine",
            "prosody_adapter_lr": prosody_adapter_lr,
            "prosody_adapter_drift_penalty_weight": prosody_adapter_drift_penalty_weight,
            "prosody_adapter_state": {
                "W": prosody_adapter_W.detach().cpu(),
                "b": prosody_adapter_b.detach().cpu(),
            },
            "base_style_trainable": False,
            "iterations": iterations,
            "checkpoint_iteration": checkpoint_iteration,
            "elapsed_ms": round(elapsed_ms_value, 3),
            "last_losses": last_losses,
        }

    print(
        f"✅ Gradient accumulation: averaging gradient over {gradient_accumulation_steps} sentence(s) per optimizer step",
        flush=True,
    )
    print(
        "🚀 Starting Kokoro forward-pass loop: "
        f"iterations={iterations} "
        f"gradient_accumulation_steps={gradient_accumulation_steps}",
        flush=True,
    )
    t0 = time.perf_counter()
    best_val_ecapa_mean = float("-inf")
    best_val_ecapa_iter = 0
    best_val_anchor_ecapa_mean = float("-inf")
    best_val_anchor_ecapa_iter = 0
    gt_slice_start_history: list[float] = []

    # Log the starter voice before any update, so W&B has an iter 0 clip.
    iter0_gt_audio, iter0_gt_start_s, iter0_gt_end_s = _sample_random_gt_snippet(
        target_audio,
        target_sr,
    )
    iter0_gt_torch = torch.from_numpy(iter0_gt_audio).to(
        device=metric_device,
        dtype=torch.float32,
    )
    iter0_anchor_parts: list[np.ndarray] = []
    iter0_anchor_ecapa_scores: list[float] = []
    iter0_anchor_resemblyzer_scores: list[float] = []
    iter0_anchor_combined_scores: list[float] = []
    iter0_silence = np.zeros(int(0.20 * kokoro_sample_rate_hz), dtype=np.float32)
    for validation_anchor_sentence in validation_anchor_sentences:
        _anchor_normalized_text, anchor_tokens = kokoro_pipeline.g2p(validation_anchor_sentence)
        anchor_audio_chunks: list[torch.Tensor] = []
        for _anchor_gs, anchor_ps, _anchor_tks in kokoro_pipeline.en_tokenize(anchor_tokens):
            if not anchor_ps:
                continue
            anchor_audio_chunks.append(
                _render_sentence_audio_torch(
                    validation_anchor_sentence,
                    anchor_ps,
                    track_grad=False,
                )
            )
        if len(anchor_audio_chunks) == 0:
            raise ValueError(
                "Validation anchor sentence produced no phoneme chunks: "
                f"{validation_anchor_sentence!r}"
            )
        if len(anchor_audio_chunks) == 1:
            anchor_audio_torch = anchor_audio_chunks[0]
        else:
            anchor_chunk_silence = torch.zeros(
                int(0.05 * kokoro_sample_rate_hz),
                device=anchor_audio_chunks[0].device,
                dtype=anchor_audio_chunks[0].dtype,
            )
            anchor_audio_join_parts: list[torch.Tensor] = []
            for anchor_chunk_idx, anchor_chunk_audio in enumerate(anchor_audio_chunks):
                anchor_audio_join_parts.append(anchor_chunk_audio)
                if anchor_chunk_idx < len(anchor_audio_chunks) - 1:
                    anchor_audio_join_parts.append(anchor_chunk_silence)
            anchor_audio_torch = torch.cat(anchor_audio_join_parts, dim=0)
        anchor_sims = _similarities_between(
            gen_audio=anchor_audio_torch,
            gen_sr=kokoro_sample_rate_hz,
            ref_audio=iter0_gt_torch,
            ref_sr=target_sr,
        )
        iter0_anchor_ecapa_scores.append(float(anchor_sims["ecapa_similarity"].detach().item()))
        iter0_anchor_resemblyzer_scores.append(
            float(anchor_sims["resemblyzer_similarity"].detach().item())
        )
        iter0_anchor_combined_scores.append(float(anchor_sims["combined_similarity"].detach().item()))
        iter0_anchor_parts.append(anchor_audio_torch.detach().cpu().numpy().astype(np.float32))
    iter0_anchor_joined: list[np.ndarray] = []
    for idx, audio_part in enumerate(iter0_anchor_parts):
        iter0_anchor_joined.append(audio_part)
        if idx < len(iter0_anchor_parts) - 1:
            iter0_anchor_joined.append(iter0_silence)
    iter0_anchor_audio = np.concatenate(iter0_anchor_joined).astype(np.float32)
    iter0_anchor_ecapa_mean = float(np.mean(iter0_anchor_ecapa_scores))
    iter0_anchor_resemblyzer_mean = float(np.mean(iter0_anchor_resemblyzer_scores))
    iter0_anchor_combined_mean = float(np.mean(iter0_anchor_combined_scores))
    best_val_anchor_ecapa_mean = iter0_anchor_ecapa_mean
    best_val_anchor_ecapa_iter = 0
    if wandb_enabled:
        wandb.log(
            {
                "iter": 0,
                "elapsed_ms": 0.0,
                "gt_snippet_audio": wandb.Audio(
                    iter0_gt_audio,
                    sample_rate=target_sr,
                    caption=f"iter=0 gt={iter0_gt_start_s:.2f}-{iter0_gt_end_s:.2f}s",
                ),
                "validation_anchor_forward_pass_audio": wandb.Audio(
                    iter0_anchor_audio,
                    sample_rate=kokoro_sample_rate_hz,
                    caption=(
                        "iter=0 "
                        f"validation_anchor_sentences={len(iter0_anchor_parts)}"
                    ),
                ),
                "val_anchor/sim/ecapa_mean": iter0_anchor_ecapa_mean,
                "val_anchor/sim/resemblyzer_mean": iter0_anchor_resemblyzer_mean,
                "val_anchor/sim/combined_mean": iter0_anchor_combined_mean,
                "val_anchor/sim/ecapa_best_so_far": best_val_anchor_ecapa_mean,
                "val_anchor/sim/ecapa_best_iter": best_val_anchor_ecapa_iter,
            }
        )
        print("Logged audio to wandb at iter=0", flush=True)
    print(
        "[val_anchor][means] "
        f"iter=0/{iterations} "
        f"ecapa={iter0_anchor_ecapa_mean:.6f} "
        f"resemblyzer={iter0_anchor_resemblyzer_mean:.6f} "
        f"combined={iter0_anchor_combined_mean:.6f}",
        flush=True,
    )

    for i in range(iterations):
        iteration_count = i + 1
        optimizer.zero_grad()
        accum_ecapa_similarity = 0.0
        accum_resemblyzer_similarity = 0.0
        accum_combined_similarity = 0.0
        accum_ecapa_loss = 0.0
        accum_resemblyzer_loss = 0.0
        accum_combined_loss = 0.0
        accum_ctc_loss = 0.0
        accum_weighted_ctc_loss = 0.0
        accum_utmos_mos = 0.0
        accum_utmos_loss = 0.0
        accum_synth_pitch_hz = 0.0
        accum_measured_pitch_hz = 0.0
        accum_pitch_abs_error_hz = 0.0
        accum_pitch_rel_error = 0.0
        accum_pitch_voiced_frac = 0.0
        accum_pitch_loss = 0.0
        accum_pitch_p50_loss = 0.0
        accum_pitch_ceiling_loss = 0.0
        accum_pitch_ceiling_overshoot_max_hz = 0.0
        accum_pitch_ceiling_over_frac = 0.0
        accum_synth_meas_p05_hz = 0.0
        accum_synth_meas_p50_hz = 0.0
        accum_synth_meas_p95_hz = 0.0
        accum_synth_pred_p05_hz = 0.0
        accum_synth_pred_p50_hz = 0.0
        accum_synth_pred_p95_hz = 0.0
        accum_total_loss = 0.0
        accum_gt_start_s = 0.0
        accum_gt_end_s = 0.0
        accum_ctc_probe_text_len = 0

        target_phoneme_length = min_phoneme_length
        sentence = ""
        gt_snippet_audio = np.zeros((0,), dtype=np.float32)
        gt_snippet_torch = torch.zeros((0,), device=metric_device, dtype=torch.float32)
        gt_start_s = 0.0
        gt_end_s = 0.0
        rendered_audio_torch = torch.zeros((0,), device=kokoro_model.device, dtype=torch.float32)

        gt_snippet_audio_iter, gt_start_s_iter, gt_end_s_iter = _sample_random_gt_snippet(
            target_audio,
            target_sr,
        )
        gt_snippet_torch_iter = torch.from_numpy(gt_snippet_audio_iter).to(
            device=metric_device,
            dtype=torch.float32,
        )
        gt_ecapa_embed_iter = _ecapa_embedding_from_audio_torch(gt_snippet_torch_iter, target_sr)
        gt_slice_start_history.append(float(gt_start_s_iter))
        print(
            f"[train][gt_slice] iter={iteration_count} "
            f"start={gt_start_s_iter:.2f}s end={gt_end_s_iter:.2f}s "
            f"dur={gt_end_s_iter - gt_start_s_iter:.2f}s",
            flush=True,
        )

        batch_ecapa_values: list[float] = []
        for micro_step in range(gradient_accumulation_steps):
            target_phoneme_length, sentence, selected_ps, sample_source = (
                _sample_training_sentence_and_phonemes()
            )
            last_sentence = sentence
            rendered_audio_torch = _render_sentence_audio_torch(
                sentence,
                selected_ps,
                track_grad=True,
            )
            last_audio_samples = int(rendered_audio_torch.shape[0])
            # Pitch loss. Two terms:
            # - p50 (straight-through): symmetric relative error of the synth median vs
            #   the GT median (centers pitch). VALUE = acoustic measure, GRADIENT flows
            #   through F0_pred's p50.
            # - ceiling (per-frame): hinge of EVERY voiced F0_pred frame against the
            #   fixed GT ceiling (GT p85), averaged over the offending frames. Kills a
            #   high-pitch onset directly regardless of where it sits or how long the
            #   utterance is. See _synth_ceiling_overshoot. Differentiable on F0_pred.
            f0_pred_t = _forward_f0_capture["f0_pred"]
            synth_f0pred_mean_hz_t = _synth_voiced_mean_pitch_hz(f0_pred_t)
            synth_pitch_voiced_frac_step = _synth_voiced_frac(f0_pred_t)
            synth_pred_pcts_t = _synth_voiced_percentiles_hz(f0_pred_t)
            measured_pitch_hz_step, measured_pcts_t = _measured_pitch_stats_hz(
                rendered_audio_torch, kokoro_sample_rate_hz
            )
            synth_pred_p50_hz_t = synth_pred_pcts_t[1]
            gt_pitch_p50_t = torch.tensor(
                gt_pitch_p50_hz,
                device=synth_pred_pcts_t.device,
                dtype=synth_pred_pcts_t.dtype,
            )
            if measured_pitch_hz_step > 0.0:
                measured_pcts_on_device = measured_pcts_t.to(
                    device=synth_pred_pcts_t.device, dtype=synth_pred_pcts_t.dtype
                )
                synth_pitch_p50_value_t = (
                    synth_pred_p50_hz_t
                    - synth_pred_p50_hz_t.detach()
                    + measured_pcts_on_device[1]
                )
            else:
                synth_pitch_p50_value_t = synth_pred_p50_hz_t
            pitch_p50_abs_error_hz_t = torch.abs(synth_pitch_p50_value_t - gt_pitch_p50_t)
            pitch_p50_rel_error_t = pitch_p50_abs_error_hz_t / gt_pitch_p50_t
            (
                pitch_ceiling_overshoot_rel_t,
                pitch_ceiling_overshoot_max_hz_step,
                pitch_ceiling_over_frac_step,
            ) = _synth_ceiling_overshoot(f0_pred_t)
            pitch_p50_loss_t = pitch_p50_loss_weight * pitch_p50_rel_error_t
            pitch_ceiling_loss_t = pitch_ceiling_weight * pitch_ceiling_overshoot_rel_t
            pitch_loss_t = pitch_p50_loss_t + pitch_ceiling_loss_t
            pitch_rel_error_t = pitch_p50_rel_error_t + pitch_ceiling_overshoot_rel_t
            pitch_abs_error_hz_t = pitch_p50_abs_error_hz_t
            # Per-percentile scalars (acoustic measured + F0_pred) for diagnostics.
            if measured_pitch_hz_step > 0.0:
                synth_meas_p05_hz_step = float(measured_pcts_t[0].item())
                synth_meas_p50_hz_step = float(measured_pcts_t[1].item())
                synth_meas_p95_hz_step = float(measured_pcts_t[2].item())
            else:
                synth_meas_p05_hz_step = 0.0
                synth_meas_p50_hz_step = 0.0
                synth_meas_p95_hz_step = 0.0
            synth_pred_p05_hz_step = float(synth_pred_pcts_t[0].detach().item())
            synth_pred_p50_hz_step = float(synth_pred_pcts_t[1].detach().item())
            synth_pred_p95_hz_step = float(synth_pred_pcts_t[2].detach().item())

            gt_snippet_audio = gt_snippet_audio_iter
            gt_start_s = gt_start_s_iter
            gt_end_s = gt_end_s_iter
            gt_snippet_torch = gt_snippet_torch_iter

            sims = _similarities_between(
                gen_audio=rendered_audio_torch,
                gen_sr=kokoro_sample_rate_hz,
                ref_audio=gt_snippet_torch,
                ref_sr=target_sr,
                ref_ecapa_embed=gt_ecapa_embed_iter,
            )
            ecapa_similarity_t = sims["ecapa_similarity"]
            ecapa_loss_t = 1.0 - ecapa_similarity_t
            resemblyzer_similarity_t = sims["resemblyzer_similarity"]
            resemblyzer_loss_t = 1.0 - resemblyzer_similarity_t
            combined_similarity_t = sims["combined_similarity"]
            combined_loss_t = 1.0 - combined_similarity_t
            ctc_loss_t, ctc_probe_text = _ctc_loss_for_sentence(
                rendered_audio_torch,
                sentence,
                kokoro_sample_rate_hz,
            )
            weighted_ctc_loss_t = ctc_weight * ctc_loss_t
            utmos_mos_t = _utmos_mos_from_audio_torch(
                rendered_audio_torch,
                kokoro_sample_rate_hz,
            )
            utmos_penalty_t = torch.clamp(
                (utmos_target_mos - utmos_mos_t) / utmos_target_mos, min=0.0
            )
            utmos_loss_t = utmos_weight * utmos_penalty_t
            total_loss_t = (
                (ecapa_loss_weight * ecapa_loss_t)
                + (resemblyzer_loss_weight * resemblyzer_loss_t)
                + weighted_ctc_loss_t
                + utmos_loss_t
                + pitch_loss_t
            )
            # Divide by accumulation steps so accumulated grads are the MEAN over the batch.
            (total_loss_t / float(gradient_accumulation_steps)).backward()

            accum_ecapa_similarity += float(ecapa_similarity_t.detach().item())
            accum_resemblyzer_similarity += float(resemblyzer_similarity_t.detach().item())
            accum_combined_similarity += float(combined_similarity_t.detach().item())
            accum_ecapa_loss += float(ecapa_loss_t.detach().item())
            accum_resemblyzer_loss += float(resemblyzer_loss_t.detach().item())
            accum_combined_loss += float(combined_loss_t.detach().item())
            accum_ctc_loss += float(ctc_loss_t.detach().item())
            accum_weighted_ctc_loss += float(weighted_ctc_loss_t.detach().item())
            accum_utmos_mos += float(utmos_mos_t.detach().item())
            accum_utmos_loss += float(utmos_loss_t.detach().item())
            accum_synth_pitch_hz += float(synth_f0pred_mean_hz_t.detach().item())
            accum_measured_pitch_hz += float(measured_pitch_hz_step)
            accum_pitch_abs_error_hz += float(pitch_abs_error_hz_t.detach().item())
            accum_pitch_rel_error += float(pitch_rel_error_t.detach().item())
            accum_pitch_voiced_frac += float(synth_pitch_voiced_frac_step)
            accum_pitch_loss += float(pitch_loss_t.detach().item())
            accum_pitch_p50_loss += float(pitch_p50_loss_t.detach().item())
            accum_pitch_ceiling_loss += float(pitch_ceiling_loss_t.detach().item())
            accum_pitch_ceiling_overshoot_max_hz += float(pitch_ceiling_overshoot_max_hz_step)
            accum_pitch_ceiling_over_frac += float(pitch_ceiling_over_frac_step)
            accum_synth_meas_p05_hz += synth_meas_p05_hz_step
            accum_synth_meas_p50_hz += synth_meas_p50_hz_step
            accum_synth_meas_p95_hz += synth_meas_p95_hz_step
            accum_synth_pred_p05_hz += synth_pred_p05_hz_step
            accum_synth_pred_p50_hz += synth_pred_p50_hz_step
            accum_synth_pred_p95_hz += synth_pred_p95_hz_step
            accum_total_loss += float(total_loss_t.detach().item())
            accum_gt_start_s += gt_start_s
            accum_gt_end_s += gt_end_s
            accum_ctc_probe_text_len += len(ctc_probe_text)
            batch_ecapa_values.append(float(ecapa_similarity_t.detach().item()))
            print(
                "[train][micro_step] "
                f"iter={iteration_count}/{iterations} "
                f"micro={micro_step + 1}/{gradient_accumulation_steps} "
                f"phoneme_length={target_phoneme_length} "
                f"source={sample_source} "
                f"ecapa={float(ecapa_similarity_t.detach().item()):.6f} "
                f"micro_loss={float(total_loss_t.detach().item()):.6f} "
                f"sentence={sentence!r}",
                flush=True,
            )
        batch_ecapa_mean = sum(batch_ecapa_values) / float(len(batch_ecapa_values))
        batch_ecapa_min = min(batch_ecapa_values)
        batch_ecapa_max = max(batch_ecapa_values)
        print(
            "[train][batch_ecapa] "
            f"iter={iteration_count}/{iterations} "
            f"n={gradient_accumulation_steps} "
            f"mean={batch_ecapa_mean:.6f} "
            f"min={batch_ecapa_min:.6f} "
            f"max={batch_ecapa_max:.6f} "
            f"spread={(batch_ecapa_max - batch_ecapa_min):.6f}",
            flush=True,
        )

        scale = 1.0 / float(gradient_accumulation_steps)
        # Drift-to-init penalty on the NON-adapter correction params only. Adds a
        # pull-back gradient (2*w*(p - p_init)) so these layers stay near base and
        # speaker identity is forced through the adapter. Computed once per
        # optimizer step (params, not batch, dependent). Adapter is exempt.
        drift_penalty_sq_t = torch.zeros((), device=kokoro_model.device)
        for _dp_name, _dp_param in zip(finetune_param_names, finetune_params):
            _dp_delta = _dp_param - finetune_init_snapshot[_dp_name]
            drift_penalty_sq_t = drift_penalty_sq_t + torch.sum(_dp_delta * _dp_delta)
        weighted_drift_penalty_t = finetune_drift_penalty_weight * drift_penalty_sq_t
        if finetune_drift_penalty_weight > 0.0:
            weighted_drift_penalty_t.backward()
        drift_penalty_sq_value = float(drift_penalty_sq_t.detach().item())
        weighted_drift_penalty_value = float(weighted_drift_penalty_t.detach().item())

        # Restoring force on the ADAPTER: pull W toward identity and b toward zero
        # (‖W−I‖² + ‖b‖², since the adapter init snapshot is W=I, b=0). Bounds how
        # far OOD the adapter can push the style vector. Backward BEFORE the
        # adapter grad capture/clip below so this gradient is included.
        # Per-param weight (prosody held more firmly than timbre), so the weighted
        # penalty is Σ_name w_name * ‖p - p_init‖² and backward applies the correct
        # restoring force to each half.
        adapter_drift_penalty_sq_t = torch.zeros((), device=kokoro_model.device)
        weighted_adapter_drift_penalty_t = torch.zeros((), device=kokoro_model.device)
        for _ap_name, _ap_param in zip(adapter_param_names, adapter_params):
            _ap_delta = _ap_param - adapter_init_snapshot[_ap_name]
            _ap_sq = torch.sum(_ap_delta * _ap_delta)
            adapter_drift_penalty_sq_t = adapter_drift_penalty_sq_t + _ap_sq
            weighted_adapter_drift_penalty_t = weighted_adapter_drift_penalty_t + (
                adapter_drift_penalty_by_param[_ap_name] * _ap_sq
            )
        if max(adapter_drift_penalty_by_param.values()) > 0.0:
            weighted_adapter_drift_penalty_t.backward()
        adapter_drift_penalty_sq_value = float(
            adapter_drift_penalty_sq_t.detach().item()
        )
        weighted_adapter_drift_penalty_value = float(
            weighted_adapter_drift_penalty_t.detach().item()
        )

        # Capture adapter grad magnitudes (pre-clip) so we can verify identity is
        # actually flowing through the adapter, then clip it separately from the
        # correction params (separate group, so its clip can't be starved by the
        # much larger decoder/generator gradient norm).
        adapter_grad_by_param = _adapter_grad_l2_by_param()
        if len(adapter_params) > 0:
            adapter_pre_clip_grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    adapter_params,
                    max_norm=grad_clip_max_norm,
                )
                .detach()
                .item()
            )
        else:
            adapter_pre_clip_grad_norm = 0.0

        if len(finetune_params) > 0:
            pre_clip_grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    finetune_params,
                    max_norm=grad_clip_max_norm,
                )
                .detach()
                .item()
            )
        else:
            pre_clip_grad_norm = 0.0
        clip_fired = 1.0 if pre_clip_grad_norm > grad_clip_max_norm else 0.0
        finetune_grads = [
            model_param.grad
            for model_param in finetune_params
            if model_param.grad is not None
        ]
        if len(finetune_grads) == 0:
            grad_l2 = 0.0
            grad_max_abs = 0.0
            grad_mean_abs = 0.0
        else:
            grad_l2_sq = torch.tensor(0.0, device=finetune_grads[0].device)
            grad_max_abs_tensor = torch.tensor(0.0, device=finetune_grads[0].device)
            grad_abs_sum = torch.tensor(0.0, device=finetune_grads[0].device)
            grad_elem_count = 0
            for model_grad in finetune_grads:
                grad_l2_sq = grad_l2_sq + torch.sum(model_grad * model_grad)
                grad_max_abs_tensor = torch.maximum(
                    grad_max_abs_tensor,
                    torch.max(torch.abs(model_grad)),
                )
                grad_abs_sum = grad_abs_sum + torch.sum(torch.abs(model_grad))
                grad_elem_count += model_grad.numel()
            grad_l2 = float(torch.sqrt(grad_l2_sq).detach().item())
            grad_max_abs = float(grad_max_abs_tensor.detach().item())
            grad_mean_abs = float((grad_abs_sum / float(grad_elem_count)).detach().item())
        optimizer.step()
        lr_scheduler.step()
        current_adapter_lr, current_prosody_adapter_lr, current_finetune_lr = (
            float(lr_value) for lr_value in lr_scheduler.get_last_lr()
        )

        rendered_audio = rendered_audio_torch.detach().cpu().numpy().astype(np.float32)
        ecapa_similarity = accum_ecapa_similarity * scale
        ecapa_loss = accum_ecapa_loss * scale
        resemblyzer_similarity = accum_resemblyzer_similarity * scale
        resemblyzer_loss = accum_resemblyzer_loss * scale
        combined_similarity = accum_combined_similarity * scale
        combined_loss = accum_combined_loss * scale
        ctc_loss = accum_ctc_loss * scale
        weighted_ctc_loss = accum_weighted_ctc_loss * scale
        utmos_mos = accum_utmos_mos * scale
        utmos_loss = accum_utmos_loss * scale
        synth_pitch_hz = accum_synth_pitch_hz * scale
        measured_pitch_hz = accum_measured_pitch_hz * scale
        pitch_abs_error_hz = accum_pitch_abs_error_hz * scale
        pitch_rel_error = accum_pitch_rel_error * scale
        synth_pitch_voiced_frac = accum_pitch_voiced_frac * scale
        pitch_loss = accum_pitch_loss * scale
        pitch_p50_loss = accum_pitch_p50_loss * scale
        pitch_ceiling_loss = accum_pitch_ceiling_loss * scale
        pitch_ceiling_overshoot_max_hz = accum_pitch_ceiling_overshoot_max_hz * scale
        pitch_ceiling_over_frac = accum_pitch_ceiling_over_frac * scale
        synth_meas_p05_hz = accum_synth_meas_p05_hz * scale
        synth_meas_p50_hz = accum_synth_meas_p50_hz * scale
        synth_meas_p95_hz = accum_synth_meas_p95_hz * scale
        synth_pred_p05_hz = accum_synth_pred_p05_hz * scale
        synth_pred_p50_hz = accum_synth_pred_p50_hz * scale
        synth_pred_p95_hz = accum_synth_pred_p95_hz * scale
        total_loss = accum_total_loss * scale
        gt_start_s = accum_gt_start_s * scale
        gt_end_s = accum_gt_end_s * scale
        ctc_probe_text_len = int(round(accum_ctc_probe_text_len * scale))
        last_losses = {
            "ecapa_loss": ecapa_loss,
            "resemblyzer_loss": resemblyzer_loss,
            "combined_loss": combined_loss,
            "ctc_loss": ctc_loss,
            "utmos_loss": utmos_loss,
            "pitch_loss": pitch_loss,
            "total_loss": total_loss,
        }

        finetune_grad_value = _finetune_grad_l2()
        finetune_drift_value = _finetune_drift_l2()
        finetune_grad_by_cat = _finetune_grad_l2_by_category()
        finetune_drift_by_cat = _finetune_drift_l2_by_category()

        elapsed_ms_so_far = (time.perf_counter() - t0) * 1000.0
        print(
            "[train][values] "
            f"iter={i+1}/{iterations} "
            f"target_phoneme_length={target_phoneme_length} "
            f"ecapa={ecapa_similarity:.6f} "
            f"resemblyzer={resemblyzer_similarity:.6f} "
        f"combined={combined_similarity:.6f} "
        f"ctc_loss={ctc_loss:.6f} "
        f"utmos_mos={utmos_mos:.4f} "
            f"gt_window_s={gt_start_s:.2f}-{gt_end_s:.2f}",
            flush=True,
        )
        print(
            "[train][pitch] "
            f"iter={i+1}/{iterations} "
            f"gt_target_hz={gt_pitch_target_hz:.2f} "
            f"synth_measured_hz={measured_pitch_hz:.2f} "
            f"synth_f0pred_hz={synth_pitch_hz:.2f} "
            f"f0pred_offset_hz={synth_pitch_hz - measured_pitch_hz:+.2f} "
            f"delta_hz={measured_pitch_hz - gt_pitch_target_hz:+.2f} "
            f"abs_error_hz={pitch_abs_error_hz:.2f} "
            f"rel_error={pitch_rel_error:.4f} "
            f"voiced_frac={synth_pitch_voiced_frac:.3f} "
            f"pitch_loss={pitch_loss:.6f} "
            f"p50_loss={pitch_p50_loss:.6f} "
            f"ceiling_loss={pitch_ceiling_loss:.6f} "
            f"ceiling_overshoot_max_hz={pitch_ceiling_overshoot_max_hz:.2f} "
            f"ceiling_over_frac={pitch_ceiling_over_frac:.3f} "
            f"p50_w={pitch_p50_loss_weight:.3g} "
            f"ceiling_w={pitch_ceiling_weight:.3g}",
            flush=True,
        )
        print(
            "[train][grads] "
            f"iter={i+1}/{iterations} "
            f"grad_l2={grad_l2:.6f} "
            f"grad_mean_abs={grad_mean_abs:.6f} "
            f"grad_max_abs={grad_max_abs:.6f} "
            f"pre_clip_grad_norm={pre_clip_grad_norm:.6f} "
            f"clip_fired={int(clip_fired)}",
            flush=True,
        )
        print(
            "[train][decoder_ft] "
            f"iter={i+1}/{iterations} "
            f"trainable_tensors={decoder_ft_tensor_count} "
            f"params={decoder_ft_param_count} "
            f"grad_l2={finetune_grad_value:.6f} "
            f"drift_from_init_l2={finetune_drift_value:.6f}",
            flush=True,
        )
        adapter_drift_by_param = _adapter_drift_l2_by_param()
        _W_detached = timbre_adapter_W.detach()
        _b_detached = timbre_adapter_b.detach()
        _W_diag = torch.diagonal(_W_detached)
        _W_offdiag_absmax = float(
            (_W_detached - torch.diag(_W_diag)).abs().max().item()
        )
        print(
            "[train][adapter] "
            f"iter={i+1}/{iterations} "
            f"W_grad={adapter_grad_by_param['timbre_adapter.W']:.6f} "
            f"b_grad={adapter_grad_by_param['timbre_adapter.b']:.6f} "
            f"W_drift_from_I={adapter_drift_by_param['timbre_adapter.W']:.6f} "
            f"b_drift={adapter_drift_by_param['timbre_adapter.b']:.6f} "
            f"pre_clip_grad_norm={adapter_pre_clip_grad_norm:.6f} "
            f"W_diag_mean={float(_W_diag.mean().item()):.4f} "
            f"W_offdiag_absmax={_W_offdiag_absmax:.4f} "
            f"b_absmax={float(_b_detached.abs().max().item()):.4f}",
            flush=True,
        )
        _Wp_detached = prosody_adapter_W.detach()
        _bp_detached = prosody_adapter_b.detach()
        _Wp_diag = torch.diagonal(_Wp_detached)
        _Wp_offdiag_absmax = float(
            (_Wp_detached - torch.diag(_Wp_diag)).abs().max().item()
        )
        print(
            "[train][adapter_prosody] "
            f"iter={i+1}/{iterations} "
            f"W_grad={adapter_grad_by_param['prosody_adapter.W']:.6f} "
            f"b_grad={adapter_grad_by_param['prosody_adapter.b']:.6f} "
            f"W_drift_from_I={adapter_drift_by_param['prosody_adapter.W']:.6f} "
            f"b_drift={adapter_drift_by_param['prosody_adapter.b']:.6f} "
            f"W_diag_mean={float(_Wp_diag.mean().item()):.4f} "
            f"W_offdiag_absmax={_Wp_offdiag_absmax:.4f} "
            f"b_absmax={float(_bp_detached.abs().max().item()):.4f}",
            flush=True,
        )
        print(
            "[train][drift_penalty] "
            f"iter={i+1}/{iterations} "
            f"weight={finetune_drift_penalty_weight:.3g} "
            f"sum_sq_drift={drift_penalty_sq_value:.6f} "
            f"weighted_penalty={weighted_drift_penalty_value:.6f}",
            flush=True,
        )
        print(
            "[train][adapter_drift_penalty] "
            f"iter={i+1}/{iterations} "
            f"timbre_weight={timbre_adapter_drift_penalty_weight:.3g} "
            f"prosody_weight={prosody_adapter_drift_penalty_weight:.3g} "
            f"sum_sq_drift={adapter_drift_penalty_sq_value:.6f} "
            f"weighted_penalty={weighted_adapter_drift_penalty_value:.6f}",
            flush=True,
        )
        print(
            "[train][lr] "
            f"iter={i+1}/{iterations} "
            f"adapter_lr={current_adapter_lr:.3e} "
            f"prosody_adapter_lr={current_prosody_adapter_lr:.3e} "
            f"finetune_lr={current_finetune_lr:.3e}",
            flush=True,
        )
        if wandb_enabled:
            wandb.log(
            {
                "iter": i + 1,
                "elapsed_ms": elapsed_ms_so_far,
                "sim/ecapa": ecapa_similarity,
                "sim/resemblyzer": resemblyzer_similarity,
                "sim/combined": combined_similarity,
                "loss/ecapa": ecapa_loss,
                "loss/resemblyzer": resemblyzer_loss,
                "loss/combined": combined_loss,
                "loss/ctc": ctc_loss,
                "loss/ctc_weighted": weighted_ctc_loss,
                "sim/utmos_mos": utmos_mos,
                "loss/utmos": utmos_loss,
                "pitch/gt_target_hz": gt_pitch_target_hz,
                "pitch/synth_f0pred_hz": synth_pitch_hz,
                "pitch/synth_measured_hz": measured_pitch_hz,
                "pitch/f0pred_offset_hz": synth_pitch_hz - measured_pitch_hz,
                "pitch/delta_hz": measured_pitch_hz - gt_pitch_target_hz,
                "pitch/abs_error_hz": pitch_abs_error_hz,
                "pitch/rel_error": pitch_rel_error,
                "pitch/synth_voiced_frac": synth_pitch_voiced_frac,
                "pitch/gt_p05_hz": gt_pitch_p05_hz,
                "pitch/gt_p50_hz": gt_pitch_p50_hz,
                "pitch/gt_ceiling_p85_hz": gt_pitch_ceiling_hz,
                "pitch/gt_p95_hz": gt_pitch_p95_hz,
                "pitch/meas_p05_hz": synth_meas_p05_hz,
                "pitch/meas_p50_hz": synth_meas_p50_hz,
                "pitch/meas_p95_hz": synth_meas_p95_hz,
                "pitch/pred_p05_hz": synth_pred_p05_hz,
                "pitch/pred_p50_hz": synth_pred_p50_hz,
                "pitch/pred_p95_hz": synth_pred_p95_hz,
                "pitch/delta_p50_hz": synth_meas_p50_hz - gt_pitch_p50_hz,
                "pitch/delta_vs_ceiling_hz": synth_meas_p95_hz - gt_pitch_ceiling_hz,
                "pitch/ceiling_overshoot_max_hz": pitch_ceiling_overshoot_max_hz,
                "pitch/ceiling_over_frac": pitch_ceiling_over_frac,
                "loss/pitch": pitch_loss,
                "loss/pitch_p50": pitch_p50_loss,
                "loss/pitch_ceiling": pitch_ceiling_loss,
                "loss/total": total_loss,
                "ctc/probe_text_len": ctc_probe_text_len,
                "gt/start_s": gt_start_s,
                "gt/end_s": gt_end_s,
                "gt/duration_s": gt_end_s - gt_start_s,
                "grad/decoder_adain/l2": grad_l2,
                "grad/decoder_adain/mean_abs": grad_mean_abs,
                "grad/decoder_adain/max_abs": grad_max_abs,
                "grad/pre_clip_global_norm": pre_clip_grad_norm,
                "grad/clip_fired": clip_fired,
                "train/lr_finetune": current_finetune_lr,
                "train/lr_adapter": current_adapter_lr,
                "train/lr_prosody_adapter": current_prosody_adapter_lr,
                "drift/decoder_adain/l2": finetune_drift_value,
                "grad/decoder_ft/adain_fc_l2": finetune_grad_by_cat["adain_fc"],
                "grad/decoder_ft/norm_affine_l2": finetune_grad_by_cat["norm_affine"],
                "grad/decoder_ft/conv_l2": finetune_grad_by_cat["conv"],
                "drift/decoder_ft/adain_fc_l2": finetune_drift_by_cat["adain_fc"],
                "drift/decoder_ft/norm_affine_l2": finetune_drift_by_cat["norm_affine"],
            "drift/decoder_ft/conv_l2": finetune_drift_by_cat["conv"],
        }
        )

        if i < 3 or (i + 1) % 25 == 0:
            print(
                "[train][progress] "
                f"iter={i+1}/{iterations} "
                f"target_phoneme_length={target_phoneme_length} "
                f"audio_samples={last_audio_samples} "
                f"sentence={sentence!r} "
                f"elapsed_ms={elapsed_ms_so_far:.1f}",
                flush=True,
            )
        should_log_audio = (i == 0) or ((i + 1) % 25 == 0) or (i == iterations - 1)
        if should_log_audio:
            validation_audio_parts: list[np.ndarray] = []
            validation_ecapa_scores: list[float] = []
            validation_resemblyzer_scores: list[float] = []
            validation_combined_scores: list[float] = []
            validation_utmos_scores: list[float] = []
            validation_anchor_audio_parts: list[np.ndarray] = []
            validation_anchor_ecapa_scores: list[float] = []
            validation_anchor_resemblyzer_scores: list[float] = []
            validation_anchor_combined_scores: list[float] = []
            validation_silence = np.zeros(int(0.20 * kokoro_sample_rate_hz), dtype=np.float32)
            for _validation_idx in range(validation_sentence_count):
                validation_phoneme_length = random.choice(validation_available_phoneme_lengths)
                validation_bucket = validation_text_to_ps_by_length[validation_phoneme_length]
                validation_sentence = random.choice(list(validation_bucket.keys()))
                validation_ps = validation_bucket[validation_sentence]
                validation_audio_torch = _render_sentence_audio_torch(
                    validation_sentence,
                    validation_ps,
                    track_grad=False,
                )
                validation_sims = _similarities_between(
                    gen_audio=validation_audio_torch,
                    gen_sr=kokoro_sample_rate_hz,
                    ref_audio=gt_snippet_torch,
                    ref_sr=target_sr,
                )
                validation_ecapa_scores.append(
                    float(validation_sims["ecapa_similarity"].detach().item())
                )
                validation_resemblyzer_scores.append(
                    float(validation_sims["resemblyzer_similarity"].detach().item())
                )
                validation_combined_scores.append(
                    float(validation_sims["combined_similarity"].detach().item())
                )
                with torch.no_grad():
                    validation_utmos_scores.append(
                        float(
                            _utmos_mos_from_audio_torch(
                                validation_audio_torch, kokoro_sample_rate_hz
                            ).item()
                        )
                    )
                validation_audio_parts.append(
                    validation_audio_torch.detach().cpu().numpy().astype(np.float32)
                )
            for validation_anchor_sentence in validation_anchor_sentences:
                _anchor_normalized_text, anchor_tokens = kokoro_pipeline.g2p(validation_anchor_sentence)
                anchor_audio_chunks: list[torch.Tensor] = []
                for _anchor_gs, anchor_ps, _anchor_tks in kokoro_pipeline.en_tokenize(anchor_tokens):
                    if not anchor_ps:
                        continue
                    anchor_audio_chunks.append(
                        _render_sentence_audio_torch(
                            validation_anchor_sentence,
                            anchor_ps,
                            track_grad=False,
                        )
                    )
                if len(anchor_audio_chunks) == 0:
                    raise ValueError(
                        "Validation anchor sentence produced no phoneme chunks: "
                        f"{validation_anchor_sentence!r}"
                    )
                if len(anchor_audio_chunks) == 1:
                    anchor_audio_torch = anchor_audio_chunks[0]
                else:
                    anchor_chunk_silence = torch.zeros(
                        int(0.05 * kokoro_sample_rate_hz),
                        device=anchor_audio_chunks[0].device,
                        dtype=anchor_audio_chunks[0].dtype,
                    )
                    anchor_audio_join_parts: list[torch.Tensor] = []
                    for anchor_chunk_idx, anchor_chunk_audio in enumerate(anchor_audio_chunks):
                        anchor_audio_join_parts.append(anchor_chunk_audio)
                        if anchor_chunk_idx < len(anchor_audio_chunks) - 1:
                            anchor_audio_join_parts.append(anchor_chunk_silence)
                    anchor_audio_torch = torch.cat(anchor_audio_join_parts, dim=0)
                anchor_sims = _similarities_between(
                    gen_audio=anchor_audio_torch,
                    gen_sr=kokoro_sample_rate_hz,
                    ref_audio=gt_snippet_torch,
                    ref_sr=target_sr,
                )
                validation_anchor_ecapa_scores.append(
                    float(anchor_sims["ecapa_similarity"].detach().item())
                )
                validation_anchor_resemblyzer_scores.append(
                    float(anchor_sims["resemblyzer_similarity"].detach().item())
                )
                validation_anchor_combined_scores.append(
                    float(anchor_sims["combined_similarity"].detach().item())
                )
                validation_anchor_audio_parts.append(
                    anchor_audio_torch.detach().cpu().numpy().astype(np.float32)
                )
            validation_joined_audio_parts: list[np.ndarray] = []
            for idx, audio_part in enumerate(validation_audio_parts):
                validation_joined_audio_parts.append(audio_part)
                if idx < len(validation_audio_parts) - 1:
                    validation_joined_audio_parts.append(validation_silence)
            validation_combined_audio = np.concatenate(validation_joined_audio_parts).astype(np.float32)
            validation_anchor_joined_audio_parts: list[np.ndarray] = []
            for idx, audio_part in enumerate(validation_anchor_audio_parts):
                validation_anchor_joined_audio_parts.append(audio_part)
                if idx < len(validation_anchor_audio_parts) - 1:
                    validation_anchor_joined_audio_parts.append(validation_silence)
            validation_anchor_combined_audio = np.concatenate(
                validation_anchor_joined_audio_parts
            ).astype(np.float32)
            validation_ecapa_mean = float(np.mean(validation_ecapa_scores))
            validation_resemblyzer_mean = float(np.mean(validation_resemblyzer_scores))
            validation_combined_mean = float(np.mean(validation_combined_scores))
            validation_utmos_mean = float(np.mean(validation_utmos_scores))
            validation_anchor_ecapa_mean = float(np.mean(validation_anchor_ecapa_scores))
            validation_anchor_resemblyzer_mean = float(
                np.mean(validation_anchor_resemblyzer_scores)
            )
            validation_anchor_combined_mean = float(np.mean(validation_anchor_combined_scores))
            if validation_ecapa_mean > best_val_ecapa_mean:
                best_val_ecapa_mean = validation_ecapa_mean
                best_val_ecapa_iter = i + 1
            if validation_anchor_ecapa_mean > best_val_anchor_ecapa_mean:
                best_val_anchor_ecapa_mean = validation_anchor_ecapa_mean
                best_val_anchor_ecapa_iter = i + 1
            if wandb_enabled:
                wandb.log(
                {
                    "iter": i + 1,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    "forward_pass_audio": wandb.Audio(
                        rendered_audio,
                        sample_rate=kokoro_sample_rate_hz,
                        caption=f"iter={i+1} sentence={sentence}",
                    ),
                    "gt_snippet_audio": wandb.Audio(
                        gt_snippet_audio,
                        sample_rate=target_sr,
                        caption=f"iter={i+1} gt={gt_start_s:.2f}-{gt_end_s:.2f}s",
                    ),
                    "validation_forward_pass_audio": wandb.Audio(
                        validation_combined_audio,
                        sample_rate=kokoro_sample_rate_hz,
                        caption=f"iter={i+1} validation_sentences={len(validation_audio_parts)}",
                    ),
                    "validation_anchor_forward_pass_audio": wandb.Audio(
                        validation_anchor_combined_audio,
                        sample_rate=kokoro_sample_rate_hz,
                        caption=(
                            f"iter={i+1} "
                            f"validation_anchor_sentences={len(validation_anchor_audio_parts)}"
                        ),
                    ),
                    "val/sim/ecapa_mean": validation_ecapa_mean,
                    "val/sim/resemblyzer_mean": validation_resemblyzer_mean,
                    "val/sim/combined_mean": validation_combined_mean,
                    "val/sim/utmos_mos_mean": validation_utmos_mean,
                    "val_anchor/sim/ecapa_mean": validation_anchor_ecapa_mean,
                    "val_anchor/sim/resemblyzer_mean": validation_anchor_resemblyzer_mean,
                    "val_anchor/sim/combined_mean": validation_anchor_combined_mean,
                    "val/sim/ecapa_best_so_far": best_val_ecapa_mean,
                    "val/sim/ecapa_best_iter": best_val_ecapa_iter,
                    "val_anchor/sim/ecapa_best_so_far": best_val_anchor_ecapa_mean,
                    "val_anchor/sim/ecapa_best_iter": best_val_anchor_ecapa_iter,
                }
                )
            print(
                "[val][means] "
                f"iter={i+1}/{iterations} "
                f"ecapa={validation_ecapa_mean:.6f} "
                f"resemblyzer={validation_resemblyzer_mean:.6f} "
                f"combined={validation_combined_mean:.6f} "
                f"utmos_mos={validation_utmos_mean:.4f}",
                flush=True,
            )
            print(
                "[val_anchor][means] "
                f"iter={i+1}/{iterations} "
                f"ecapa={validation_anchor_ecapa_mean:.6f} "
                f"resemblyzer={validation_anchor_resemblyzer_mean:.6f} "
                f"combined={validation_anchor_combined_mean:.6f}",
                flush=True,
            )
            print(
                "[val][best_so_far] "
                f"ecapa={best_val_ecapa_mean:.6f} "
                f"iter={best_val_ecapa_iter} "
                f"anchor_ecapa={best_val_anchor_ecapa_mean:.6f} "
                f"anchor_iter={best_val_anchor_ecapa_iter}",
                flush=True,
            )
            print(
                "[val][gt_slice_summary] "
                f"iter={i+1}/{iterations} "
                f"n={len(gt_slice_start_history)} "
                f"start_mean={float(np.mean(gt_slice_start_history)):.2f}s "
                f"start_min={float(np.min(gt_slice_start_history)):.2f}s "
                f"start_max={float(np.max(gt_slice_start_history)):.2f}s "
                f"start_std={float(np.std(gt_slice_start_history)):.2f}s",
                flush=True,
            )
            if wandb_enabled:
                print(f"📈 Logged audio to wandb at iter={i+1}", flush=True)

        if iteration_count % checkpoint_every_iterations == 0:
            checkpoint_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            checkpoint_bundle_path = (
                checkpoint_dir
                / f"kokoro_voice_finetune_bundle_iter_{iteration_count}.pt"
            )
            checkpoint_payload = _build_voice_bundle_payload(
                elapsed_ms_value=checkpoint_elapsed_ms,
                checkpoint_iteration=iteration_count,
            )
            torch.save(checkpoint_payload, checkpoint_bundle_path)
            print(f"✅ Saved checkpoint bundle: {checkpoint_bundle_path}", flush=True)
            print(
                "[checkpoint][best_so_far] "
                f"iter={iteration_count} "
                f"val_ecapa={best_val_ecapa_mean:.6f} "
                f"val_iter={best_val_ecapa_iter} "
                f"val_anchor_ecapa={best_val_anchor_ecapa_mean:.6f} "
                f"val_anchor_iter={best_val_anchor_ecapa_iter}",
                flush=True,
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Final artifacts live under this run's keyed dir so parallel trains don't clobber
    # each other under the run output directory.
    final_voice_bundle_path = checkpoint_dir / "kokoro_voice_finetune_bundle.pt"
    final_bundle_payload = _build_voice_bundle_payload(
        elapsed_ms_value=elapsed_ms,
        checkpoint_iteration=iteration_count,
    )
    torch.save(final_bundle_payload, final_voice_bundle_path)
    print(f"✅ Saved final voice bundle: {final_voice_bundle_path}", flush=True)

    voice_sample_path = checkpoint_dir / "voice_sample.wav"
    benchmark_texts = [
        "He that would live in peace and at ease, must not speak all he knows, nor all he sees.",
    ]
    sample_max_phonemes_per_chunk = int(TRAIN_CONFIG["sample_max_phonemes_per_chunk"])
    sample_trailing_silence_rms_threshold = float(
        TRAIN_CONFIG["sample_trailing_silence_rms_threshold"]
    )
    sample_trailing_analysis_window_ms = int(
        TRAIN_CONFIG["sample_trailing_analysis_window_ms"]
    )
    sample_trailing_safety_tail_ms = int(TRAIN_CONFIG["sample_trailing_safety_tail_ms"])
    sample_lookahead_pad_ms = int(TRAIN_CONFIG["sample_lookahead_pad_ms"])
    sample_talking_speed = float(TRAIN_CONFIG["sample_talking_speed"])

    def _elapsed_with_optional_cuda_sync(start_t: float) -> float:
        if device == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - start_t) * 1000.0

    t_sample_total_start = time.perf_counter()
    sentence_outputs: list[np.ndarray] = []
    sentence_profiles: list[dict[str, float | int | str]] = []
    t_sample_generation_loop_start = time.perf_counter()
    for sentence_idx, sentence in enumerate(benchmark_texts):
        t_sentence_start = time.perf_counter()
        t_kokoro_g2p_start = time.perf_counter()
        _normalized_text, tokens = kokoro_pipeline.g2p(sentence)
        kokoro_g2p_ms = (time.perf_counter() - t_kokoro_g2p_start) * 1000.0
        kokoro_en_tokenize_ms = 0.0
        kokoro_forward_total_ms = 0.0
        kokoro_chunk_count = 0
        kokoro_chunks: list[np.ndarray] = []
        for _gs, ps, _tks in kokoro_pipeline.en_tokenize(tokens):
            t_en_tokenize_start = time.perf_counter()
            if not ps:
                continue
            if len(ps) > sample_max_phonemes_per_chunk:
                ps = ps[:sample_max_phonemes_per_chunk]
            kokoro_en_tokenize_ms += (time.perf_counter() - t_en_tokenize_start) * 1000.0
            input_ids = _input_ids_from_phonemes(ps).unsqueeze(0)
            ref_s = _ref_style_for_phoneme_length(len(ps))
            with torch.no_grad():
                t_kokoro_forward_start = time.perf_counter()
                chunk_audio = _kokoro_forward_with_tokens(
                    input_ids,
                    ref_s,
                    sample_talking_speed,
                )
                kokoro_forward_total_ms += _elapsed_with_optional_cuda_sync(
                    t_kokoro_forward_start
                )
            if isinstance(chunk_audio, list):
                raise RuntimeError(
                    "Expected tensor output while rendering voice sample benchmark chunk"
                )
            kokoro_chunks.append(chunk_audio.detach().cpu().numpy().astype(np.float32))
            kokoro_chunk_count += 1
        if len(kokoro_chunks) == 0:
            raise RuntimeError(
                f"No Kokoro audio generated while building voice_sample.wav sentence={sentence!r}"
            )
        kokoro_audio = np.concatenate(kokoro_chunks).astype(np.float32)

        cloned_wav = torch.from_numpy(kokoro_audio).to(kokoro_model.device)
        if cloned_wav.ndim > 1:
            cloned_wav = cloned_wav.mean(dim=0)
        t_trim_start = time.perf_counter()
        raw_samples = int(cloned_wav.shape[0])
        window_samples = max(
            1,
            int(kokoro_sample_rate_hz * (sample_trailing_analysis_window_ms / 1000.0)),
        )
        if raw_samples <= window_samples:
            trimmed_wav = cloned_wav
            trimmed_samples = raw_samples
        else:
            trim_idx = raw_samples
            for start in range(raw_samples - window_samples, -1, -window_samples):
                frame = cloned_wav[start : start + window_samples]
                if frame.numel() == 0:
                    continue
                frame_rms = torch.sqrt(torch.mean(frame * frame) + 1e-12).item()
                if frame_rms > sample_trailing_silence_rms_threshold:
                    trim_idx = min(
                        raw_samples,
                        start
                        + window_samples
                        + int(
                            kokoro_sample_rate_hz
                            * (sample_trailing_safety_tail_ms / 1000.0)
                        ),
                    )
                    break
            trimmed_wav = cloned_wav[:trim_idx]
            trimmed_samples = int(trimmed_wav.shape[0])
        lookahead_pad_samples = int(
            kokoro_sample_rate_hz * (sample_lookahead_pad_ms / 1000.0)
        )
        if lookahead_pad_samples > 0:
            pad = torch.zeros(
                lookahead_pad_samples,
                dtype=trimmed_wav.dtype,
                device=trimmed_wav.device,
            )
            final_wav = torch.cat([trimmed_wav, pad], dim=0)
        else:
            final_wav = trimmed_wav
        trim_compute_ms = _elapsed_with_optional_cuda_sync(t_trim_start)
        cloned_audio = final_wav.detach().cpu().numpy().astype(np.float32)
        sentence_outputs.append(cloned_audio)

        sentence_total_ms = (time.perf_counter() - t_sentence_start) * 1000.0
        sentence_profile: dict[str, float | int | str] = {
            "sentence_index": sentence_idx,
            "sentence_text": sentence,
            "sentence_total_ms": sentence_total_ms,
            "kokoro_g2p_ms": kokoro_g2p_ms,
            "kokoro_en_tokenize_ms": kokoro_en_tokenize_ms,
            "kokoro_forward_total_ms": kokoro_forward_total_ms,
            "kokoro_chunks": kokoro_chunk_count,
            "trim_compute_ms": trim_compute_ms,
            "raw_samples": raw_samples,
            "trimmed_samples": trimmed_samples,
            "lookahead_pad_samples": lookahead_pad_samples,
            "output_samples": int(cloned_audio.shape[0]),
        }
        sentence_profiles.append(sentence_profile)
        print(
            f"[profile][synthesize_test_audio][sentence {sentence_idx+1}/{len(benchmark_texts)}] "
            f"total_ms={sentence_total_ms:.1f} "
            f"kokoro_g2p_ms={kokoro_g2p_ms:.1f} "
            f"kokoro_en_tokenize_ms={kokoro_en_tokenize_ms:.1f} "
            f"kokoro_forward_total_ms={kokoro_forward_total_ms:.1f} "
            f"trim_compute_ms={trim_compute_ms:.1f} "
            f"trimmed_tail_ms={(raw_samples - trimmed_samples) * 1000.0 / kokoro_sample_rate_hz:.1f} "
            f"audio_s={cloned_audio.shape[0] / kokoro_sample_rate_hz:.2f}",
            flush=True,
        )

    if len(sentence_outputs) == 0:
        raise RuntimeError("No benchmark audio produced for voice_sample.wav")
    sample_generation_loop_ms = (time.perf_counter() - t_sample_generation_loop_start) * 1000.0
    sample_audio = np.concatenate(sentence_outputs).astype(np.float32)
    sf.write(str(voice_sample_path), sample_audio, kokoro_sample_rate_hz)

    sample_total_ms = (time.perf_counter() - t_sample_total_start) * 1000.0
    first_sentence_ms = (
        float(sentence_profiles[0]["sentence_total_ms"])
        if sentence_profiles
        else 0.0
    )
    later_sentence_avg_ms = (
        sum(float(p["sentence_total_ms"]) for p in sentence_profiles[1:])
        / max(1, len(sentence_profiles) - 1)
        if len(sentence_profiles) > 1
        else first_sentence_ms
    )
    cold_start_delta_ms = first_sentence_ms - later_sentence_avg_ms
    print(
        f"[profile][synthesize_test_audio] complete total_ms={sample_total_ms:.1f} "
        f"generation_loop_ms={sample_generation_loop_ms:.1f} "
        f"first_sentence_ms={first_sentence_ms:.1f} "
        f"later_sentence_avg_ms={later_sentence_avg_ms:.1f} "
        f"cold_start_delta_ms={cold_start_delta_ms:.1f} "
        f"output_audio_s={sample_audio.shape[0] / kokoro_sample_rate_hz:.2f}",
        flush=True,
    )
    print(
        f"[kokoro] wrote {voice_sample_path} "
        f"voice={selected_voice_name} duration_s={sample_audio.shape[0] / kokoro_sample_rate_hz:.2f}",
        flush=True,
    )

    if wandb_enabled:
        wandb.finish()
        print("✅ Weights & Biases run finished", flush=True)
    print(f"✅ Kokoro forward-pass loop completed: iterations={iterations} elapsed_ms={elapsed_ms:.1f}")
    return {
        "ref_wav_path": str(ref_wav),
        "training_target_audio_path": str(ref_wav),
        "wandb_url": wandb_url,
        "iterations": iterations,
        "device": device,
        "selected_voice": selected_voice_name,
        "selected_voice_scores": {
            "combined_similarity": float(selected_voice_score["combined_similarity"]),
            "ecapa_similarity": float(selected_voice_score["ecapa_similarity"]),
            "resemblyzer_similarity": float(selected_voice_score["resemblyzer_similarity"]),
        },
        "sample_rate_hz": kokoro_sample_rate_hz,
        "last_sentence": last_sentence,
        "last_audio_samples": last_audio_samples,
        "last_losses": last_losses,
        "voice_sample_path": str(voice_sample_path),
        "voice_bundle_path": str(final_voice_bundle_path),
        "checkpoint_dir": str(checkpoint_dir),
        "wandb_run_name": wandb_run_name,
        "elapsed_ms": round(elapsed_ms, 3),
    }
