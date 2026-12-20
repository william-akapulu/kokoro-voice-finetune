# kokoro-voice-finetune

Fine-tune [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) to a new speaker from one reference recording. No transcript is needed.

The trainer picks the closest stock American voice, then trains two small adapters on its style vector plus a low learning-rate correction on the decoder, the generator, and the pitch and energy predictor. Each step samples a sentence from `data/phoneme_count_to_chunks.json` and runs Kokoro's forward pass to synthesize a 24 kHz waveform, which is scored against a random 10 to 20 second slice of the reference (ECAPA and Resemblyzer for speaker match, CTC for intelligibility, UTMOSv2 for naturalness, and a pitch term measured on speech frames). Word timing stays Kokoro's own, because the duration path is frozen.

Tested on one NVIDIA L40S, where 400 steps take about 20 minutes. Python 3.10 to 3.12 (`kokoro==0.9.4` does not install on 3.13); the Modal image uses 3.11.

## Samples

From the run in the [blog post](https://blog.akapulu.com/p/kokoro-voice-finetune/): starter voice `am_eric`, 400 steps on one L40S. The step clips are the validation sentence synthesized with the weights at that step. ECAPA is cosine similarity to the reference.

| Clip | Validation ECAPA |
|---|---|
| [Reference audio, 75 s](samples/reference.wav) | |
| [Step 0, stock `am_eric`](samples/step_000.wav) | 0.246 |
| [Step 200](samples/step_200.wav) | 0.771 |
| [Step 400](samples/step_400.wav) | 0.789 |

## Install

System dependency: `espeak-ng`.

```bash
pip install -r requirements.txt
```

## Train locally

```bash
python -m kokoro_voice_finetune \
  --ref-wav /path/to/reference.wav \
  --gender female \
  --output-dir ./outputs/my-voice
```

`--gender` is `male`, `female`, or `both`. It selects the pool of American starter voices.

Weights download on the first run into `~/.cache/kokoro-voice-finetune`. Pass `--cache-dir` to use another directory.

## W&B logging

W&B logging is off by default. To turn it on, pass `--wandb` and set these environment variables:

- `WANDB_API_KEY` (required)
- `WANDB_PROJECT` (required)
- `WANDB_ENTITY` (optional)
- `WANDB_BASE_URL` (optional, for a self-hosted W&B server)

Every 25 steps the run logs the validation sentence and 10 held-out lines, with audio. Locally, `--wandb-name` sets the run name; it defaults to the output directory name.

## Outputs

- `kokoro_voice_finetune_bundle.pt`, the final step
- `kokoro_voice_finetune_bundle_iter_*.pt`, every 50 steps
- `voice_sample.wav`, the validation sentence in the final voice

A bundle is not a stock Kokoro voice pack. It holds the starter voice name, both adapters, and the fine-tuned weights for 586 Kokoro tensors (about 60M of the 82M parameters), so it needs the loader below.

## Use the voice

```bash
python -m kokoro_voice_finetune.synthesize \
  --bundle ./outputs/my-voice/kokoro_voice_finetune_bundle.pt \
  --text "He that would live in peace and at ease, must not speak all he knows, nor all he sees." \
  --output ./outputs/my-voice/franklin.wav
```

The loader starts from stock Kokoro, loads the fine-tuned weights, and bakes the two adapters into the starter voice pack. Synthesis then runs through the normal `KPipeline`. It runs on CPU by default; pass `--device cuda` for a GPU.

Listen to a few checkpoints before you pick one. The last step is not always the best one.

## Train on Modal

```bash
modal run modal_train.py \
  --ref-wav /path/to/reference.wav \
  --gender female \
  --run-name my-voice \
  --wandb
```

`--run-name` is required. It names the output folder and the W&B run. With `--wandb`, the W&B variables above are read from your local shell and passed to the Modal container, so you do not need a Modal secret.

The Modal image installs the same `requirements.txt` on an L40S. Downloaded weights and run outputs live on a volume named `kokoro-voice-finetune-cache`, with each run under `runs/<run-name>/`. To copy a bundle back:

```bash
modal volume get kokoro-voice-finetune-cache runs/my-voice/kokoro_voice_finetune_bundle.pt .
```

## Reference audio

The reference should be one speaker. Each step scores against a random 10 to 20 second slice, and a file of 10 seconds or less is used whole. The example in the blog post used 75 seconds. Pitch targets are measured only on frames at or above -45 dB, so hard-muted gaps (exact digital silence) do not skew them.

## Data

`data/phoneme_count_to_chunks.json` holds 2,321 English sentences grouped by phoneme length. Training text is sampled from it. One sentence per length bucket is held out for validation and never used as training text.
