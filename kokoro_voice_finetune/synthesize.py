import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from kokoro_voice_finetune.assets import KOKORO_REPO_ID, ensure_kokoro_assets

KOKORO_SAMPLE_RATE_HZ = 24000
BUNDLE_FORMAT_VERSION = 3


def load_bundle(bundle_path: str | Path) -> dict:
    path = Path(bundle_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing voice bundle: {path}")
    bundle = torch.load(str(path), map_location="cpu", weights_only=True)
    if bundle["format_version"] != BUNDLE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported bundle format_version={bundle['format_version']}, "
            f"expected {BUNDLE_FORMAT_VERSION}: {path}"
        )
    return bundle


def bake_voice_pack(base_pack: torch.Tensor, bundle: dict) -> torch.Tensor:
    # The adapters are row-agnostic affines on each style half, so applying them
    # to every row gives a plain Kokoro voice pack.
    timbre_w = bundle["timbre_adapter_state"]["W"].float()
    timbre_b = bundle["timbre_adapter_state"]["b"].float()
    prosody_w = bundle["prosody_adapter_state"]["W"].float()
    prosody_b = bundle["prosody_adapter_state"]["b"].float()
    pack = base_pack.float()
    timbre = pack[..., :128] @ timbre_w.t() + timbre_b
    prosody = pack[..., 128:] @ prosody_w.t() + prosody_b
    return torch.cat([timbre, prosody], dim=-1).contiguous()


def load_finetuned_voice(bundle_path: str | Path, cache_dir: str | Path, device: str):
    from kokoro import KModel, KPipeline

    bundle = load_bundle(bundle_path)
    paths = ensure_kokoro_assets(cache_dir)
    model = KModel(
        repo_id=KOKORO_REPO_ID,
        config=str(paths["kokoro_config"]),
        model=str(paths["kokoro_model"]),
    )
    model_param_names = {name for name, _param in model.named_parameters()}
    finetuned_state = bundle["finetuned_model_state"]
    unknown = sorted(set(finetuned_state) - model_param_names)
    if unknown:
        raise KeyError(f"Bundle has {len(unknown)} params that Kokoro does not, e.g. {unknown[:3]}")
    load_result = model.load_state_dict(finetuned_state, strict=False)
    if load_result.unexpected_keys:
        raise KeyError(f"Unexpected bundle keys: {load_result.unexpected_keys[:3]}")
    model = model.to(device).eval()

    voice_path = paths["kokoro_voices"] / f"{bundle['selected_voice_name']}.pt"
    if not voice_path.is_file():
        raise FileNotFoundError(f"Missing starter voice pack: {voice_path}")
    base_pack = torch.load(str(voice_path), map_location="cpu", weights_only=True)
    voice_pack = bake_voice_pack(base_pack, bundle)
    pipeline = KPipeline(lang_code="a", repo_id=KOKORO_REPO_ID, model=model)
    return pipeline, voice_pack


def synthesize(pipeline, voice_pack: torch.Tensor, text: str) -> np.ndarray:
    if text.strip() == "":
        raise ValueError("text is empty")
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for result in pipeline(text, voice=voice_pack):
            if result.audio is None:
                raise RuntimeError(f"Kokoro returned no audio for {result.graphemes!r}")
            chunks.append(result.audio.detach().cpu().numpy().astype(np.float32).reshape(-1))
    if len(chunks) == 0:
        raise RuntimeError(f"Kokoro produced no audio for {text!r}")
    return np.concatenate(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Speak text with a fine-tuned voice bundle.")
    parser.add_argument("--bundle", required=True, help="kokoro_voice_finetune_bundle*.pt from training.")
    parser.add_argument("--text", required=True, help="Text to speak.")
    parser.add_argument("--output", required=True, help="Output WAV path (24 kHz).")
    parser.add_argument(
        "--cache-dir",
        default=str(Path.home() / ".cache" / "kokoro-voice-finetune"),
        help="Directory for downloaded Kokoro weights.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device, for example cpu or cuda.")
    args = parser.parse_args()

    pipeline, voice_pack = load_finetuned_voice(args.bundle, args.cache_dir, args.device)
    audio = synthesize(pipeline, voice_pack, args.text)
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, KOKORO_SAMPLE_RATE_HZ)
    print(f"wrote {output_path} ({audio.shape[0] / KOKORO_SAMPLE_RATE_HZ:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
