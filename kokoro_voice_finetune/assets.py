import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

KOKORO_REPO_ID = "hexgrad/Kokoro-82M"
KOKORO_VOICE_PREFIXES = ("af_", "am_")
ECAPA_REPO_ID = "speechbrain/spkrec-ecapa-voxceleb"
SPEECHBRAIN_ASR_REPO_ID = "speechbrain/asr-crdnn-rnnlm-librispeech"
RESEMBLYZER_PRETRAINED_URL = (
    "https://raw.githubusercontent.com/resemble-ai/Resemblyzer/master/resemblyzer/pretrained.pt"
)
RANKING_SENTENCE = "Hello there, this is a short sample used to pick a starter voice."
PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
PHONEME_MAP_PATH = REPO_ROOT / "data" / "phoneme_count_to_chunks.json"


def cache_paths(cache_dir: Path) -> dict[str, Path]:
    return {
        "cache_dir": cache_dir,
        "hf_home": cache_dir / "hf",
        "utmos_cache": cache_dir / "utmosv2",
        "torch_home": cache_dir / "torch",
        "kokoro_root": cache_dir / "kokoro",
        "kokoro_config": cache_dir / "kokoro" / "config.json",
        "kokoro_model": cache_dir / "kokoro" / "kokoro-v1_0.pth",
        "kokoro_voices": cache_dir / "kokoro" / "voices",
        "ranking_wavs": cache_dir / "ranking_wavs",
        "ecapa_dir": cache_dir / "ecapa" / "spkrec-ecapa-voxceleb",
        "speechbrain_asr_dir": cache_dir / "speechbrain_asr" / "asr-crdnn-rnnlm-librispeech",
        "resemblyzer_weights": cache_dir / "resemblyzer" / "pretrained.pt",
    }


def apply_cache_env(paths: dict[str, Path]) -> None:
    paths["hf_home"].mkdir(parents=True, exist_ok=True)
    paths["utmos_cache"].mkdir(parents=True, exist_ok=True)
    paths["torch_home"].mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(paths["hf_home"])
    os.environ["UTMOSV2_CHACHE"] = str(paths["utmos_cache"])
    os.environ["TORCH_HOME"] = str(paths["torch_home"])


def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if path.is_file() and path.stat().st_size <= 0:
        raise RuntimeError(f"Empty {label}: {path}")


def _download_kokoro(paths: dict[str, Path]) -> None:
    from huggingface_hub import hf_hub_download, list_repo_files

    kokoro_root = paths["kokoro_root"]
    voices_dir = paths["kokoro_voices"]
    kokoro_root.mkdir(parents=True, exist_ok=True)
    voices_dir.mkdir(parents=True, exist_ok=True)

    repo_files = list_repo_files(repo_id=KOKORO_REPO_ID)
    voice_files = sorted(
        filename
        for filename in repo_files
        if filename.startswith("voices/")
        and filename.endswith(".pt")
        and filename.split("/")[-1].startswith(KOKORO_VOICE_PREFIXES)
    )
    if len(voice_files) == 0:
        raise RuntimeError(f"No American Kokoro voices found in {KOKORO_REPO_ID}")

    for filename in ["config.json", "kokoro-v1_0.pth", *voice_files]:
        target = kokoro_root / filename
        if target.exists() and target.stat().st_size > 0:
            continue
        print(f"Downloading {KOKORO_REPO_ID}:{filename}", flush=True)
        hf_hub_download(
            repo_id=KOKORO_REPO_ID,
            filename=filename,
            local_dir=str(kokoro_root),
        )
        _require_file(target, f"Kokoro file {filename}")


def _download_speechbrain(repo_id: str, target_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    marker = target_dir / "hyperparams.yaml"
    if marker.exists() and marker.stat().st_size > 0:
        return
    print(f"Downloading {repo_id} -> {target_dir}", flush=True)
    snapshot_download(repo_id=repo_id, local_dir=str(target_dir))
    _require_file(marker, f"{repo_id} hyperparams.yaml")


def _download_resemblyzer(weights_path: Path) -> None:
    if weights_path.exists() and weights_path.stat().st_size > 0:
        return
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Resemblyzer weights -> {weights_path}", flush=True)
    urllib.request.urlretrieve(RESEMBLYZER_PRETRAINED_URL, str(weights_path))
    _require_file(weights_path, "Resemblyzer pretrained.pt")


def _synthesize_ranking_wavs(paths: dict[str, Path]) -> None:
    from kokoro import KModel, KPipeline

    ranking_dir = paths["ranking_wavs"]
    ranking_dir.mkdir(parents=True, exist_ok=True)
    voice_paths = sorted(paths["kokoro_voices"].glob("*.pt"))
    if len(voice_paths) == 0:
        raise FileNotFoundError(f"No Kokoro voice tensors in {paths['kokoro_voices']}")

    missing = [
        voice_path
        for voice_path in voice_paths
        if not (ranking_dir / f"{voice_path.stem}.wav").exists()
    ]
    if len(missing) == 0:
        return

    print(f"Synthesizing {len(missing)} starter-voice ranking snippets", flush=True)
    model = KModel(
        repo_id=KOKORO_REPO_ID,
        config=str(paths["kokoro_config"]),
        model=str(paths["kokoro_model"]),
    ).eval()
    pipeline = KPipeline(lang_code="a", repo_id=KOKORO_REPO_ID, model=model)
    for voice_path in missing:
        chunks: list[np.ndarray] = []
        for _gs, _ps, audio in pipeline(RANKING_SENTENCE, voice=str(voice_path)):
            if audio is None:
                continue
            chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
        if len(chunks) == 0:
            raise RuntimeError(f"Kokoro produced no ranking audio for {voice_path.name}")
        wav_path = ranking_dir / f"{voice_path.stem}.wav"
        sf.write(str(wav_path), np.concatenate(chunks), 24000)
        _require_file(wav_path, f"ranking snippet {voice_path.stem}")


def ensure_kokoro_assets(cache_dir: str | Path) -> dict[str, Path]:
    cache_path = Path(cache_dir).expanduser().resolve()
    cache_path.mkdir(parents=True, exist_ok=True)
    paths = cache_paths(cache_path)
    apply_cache_env(paths)
    _download_kokoro(paths)
    _require_file(paths["kokoro_config"], "Kokoro config.json")
    _require_file(paths["kokoro_model"], "Kokoro kokoro-v1_0.pth")
    if not paths["kokoro_voices"].exists():
        raise FileNotFoundError(f"Missing Kokoro voices dir: {paths['kokoro_voices']}")
    return paths


def ensure_assets(cache_dir: str | Path) -> dict[str, Path]:
    paths = ensure_kokoro_assets(cache_dir)
    cache_path = paths["cache_dir"]
    _download_speechbrain(ECAPA_REPO_ID, paths["ecapa_dir"])
    _download_speechbrain(SPEECHBRAIN_ASR_REPO_ID, paths["speechbrain_asr_dir"])
    _download_resemblyzer(paths["resemblyzer_weights"])
    _synthesize_ranking_wavs(paths)
    _require_file(PHONEME_MAP_PATH, "phoneme map")
    paths["phoneme_map"] = PHONEME_MAP_PATH
    print(f"Using cache dir: {cache_path}", flush=True)
    return paths


def load_phoneme_map(phoneme_map_path: Path) -> dict:
    if not phoneme_map_path.exists():
        raise FileNotFoundError(f"Missing phoneme map: {phoneme_map_path}")
    raw = json.loads(phoneme_map_path.read_text())
    if not isinstance(raw, dict) or len(raw) == 0:
        raise ValueError(f"Phoneme map is empty or not an object: {phoneme_map_path}")
    return raw
