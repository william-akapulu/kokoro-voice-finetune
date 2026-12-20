import os
from pathlib import Path

import modal

APP_NAME = "kokoro-voice-finetune"
CACHE_VOLUME_NAME = "kokoro-voice-finetune-cache"
CACHE_PATH = "/cache"
REPO_REMOTE_PATH = "/root/kokoro-voice-finetune"
WANDB_REQUIRED_ENV = ("WANDB_API_KEY", "WANDB_PROJECT")
WANDB_OPTIONAL_ENV = ("WANDB_BASE_URL", "WANDB_ENTITY")

this_file = Path(__file__).resolve()
repo_root = this_file.parent

app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)


def _ignore_repo_path(path: str) -> bool:
    path_obj = Path(path)
    ignored_parts = {
        "__pycache__",
        ".git",
        ".venv",
        "venv",
        "wandb",
        ".wandb",
        "outputs",
        ".cache",
        ".DS_Store",
    }
    if any(part in ignored_parts for part in path_obj.parts):
        return True
    return path_obj.suffix in {".pyc", ".pyo", ".wav", ".pt"}


image = (
    modal.Image.from_registry("pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel")
    .apt_install("espeak-ng", "git", "wget")
    .pip_install_from_requirements(str(repo_root / "requirements.txt"))
    .add_local_dir(
        local_path=str(repo_root),
        remote_path=REPO_REMOTE_PATH,
        copy=True,
        ignore=_ignore_repo_path,
    )
    .env({"PYTHONPATH": REPO_REMOTE_PATH})
)


@app.function(
    image=image,
    volumes={CACHE_PATH: cache_volume},
    timeout=7200,
    gpu="L40S",
    memory=8192,
)
def train_remote(
    ref_wav_bytes: bytes,
    ref_wav_name: str,
    gender: str,
    run_name: str,
    wandb_enabled: bool,
) -> dict:
    import sys

    sys.path.insert(0, REPO_REMOTE_PATH)
    from kokoro_voice_finetune.train import run_training

    if len(ref_wav_bytes) == 0:
        raise ValueError("ref_wav_bytes is empty")
    if ref_wav_name.strip() == "":
        raise ValueError("ref_wav_name is required")

    work_dir = Path("/tmp/kokoro-voice-finetune-run")
    work_dir.mkdir(parents=True, exist_ok=True)
    ref_wav_path = work_dir / ref_wav_name
    ref_wav_path.write_bytes(ref_wav_bytes)

    output_dir = Path(CACHE_PATH) / "runs" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_training(
        ref_wav_path=str(ref_wav_path),
        gender=gender,
        output_dir=str(output_dir),
        cache_dir=CACHE_PATH,
        wandb_enabled=wandb_enabled,
        wandb_name=run_name,
    )
    cache_volume.commit()
    return result


@app.local_entrypoint()
def main(
    ref_wav: str,
    gender: str,
    run_name: str,
    wandb: bool = False,
) -> None:
    ref_path = Path(ref_wav).expanduser().resolve()
    if not ref_path.exists():
        raise FileNotFoundError(f"Missing reference WAV: {ref_path}")
    safe_run_name = "".join(
        c if (c.isalnum() or c in "._-") else "_" for c in run_name.strip()
    ).strip("_")
    if safe_run_name == "":
        raise ValueError("--run-name is required and must contain a letter or digit")

    train_fn = train_remote
    if wandb:
        missing = [key for key in WANDB_REQUIRED_ENV if os.environ.get(key, "").strip() == ""]
        if missing:
            raise RuntimeError(f"--wandb needs these env vars set locally: {', '.join(missing)}")
        env_keys = list(WANDB_REQUIRED_ENV) + [
            key for key in WANDB_OPTIONAL_ENV if os.environ.get(key, "").strip() != ""
        ]
        train_fn = train_remote.with_options(
            secrets=[modal.Secret.from_local_environ(env_keys)]
        )

    result = train_fn.remote(
        ref_path.read_bytes(),
        ref_path.name,
        gender,
        safe_run_name,
        wandb,
    )
    print(f"selected_voice={result['selected_voice']}", flush=True)
    print(f"voice_bundle_path={result['voice_bundle_path']}", flush=True)
    print(f"voice_sample_path={result['voice_sample_path']}", flush=True)
    print(f"checkpoint_dir={result['checkpoint_dir']}", flush=True)
    if result["wandb_url"]:
        print(f"wandb_url={result['wandb_url']}", flush=True)
