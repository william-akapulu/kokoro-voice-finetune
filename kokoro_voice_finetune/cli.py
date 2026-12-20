import argparse
from pathlib import Path

from kokoro_voice_finetune.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Kokoro to a new speaker from one reference recording."
    )
    parser.add_argument("--ref-wav", required=True, help="Reference speaker WAV.")
    parser.add_argument(
        "--gender",
        required=True,
        choices=("male", "female", "both"),
        help="Starter-voice pool: American male, female, or both.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for bundles and sample WAV.")
    parser.add_argument(
        "--cache-dir",
        default=str(Path.home() / ".cache" / "kokoro-voice-finetune"),
        help="Directory for downloaded weights and ranking snippets.",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging. Needs WANDB_API_KEY and WANDB_PROJECT. Off by default.",
    )
    parser.add_argument("--wandb-name", default="", help="W&B run name. Empty uses the output directory name.")
    args = parser.parse_args()
    result = run_training(
        ref_wav_path=args.ref_wav,
        gender=args.gender,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        wandb_enabled=bool(args.wandb),
        wandb_name=args.wandb_name,
    )
    print(f"voice_bundle_path={result['voice_bundle_path']}", flush=True)
    print(f"voice_sample_path={result['voice_sample_path']}", flush=True)
    print(f"checkpoint_dir={result['checkpoint_dir']}", flush=True)
    if result["wandb_url"]:
        print(f"wandb_url={result['wandb_url']}", flush=True)


if __name__ == "__main__":
    main()
