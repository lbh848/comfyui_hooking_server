# MOSS Image LoRA training

The character and style workflows use the `moss` profile of
`comfyui-instant-lora_v_soya`.

Each workflow exists in two variants that differ only in the training
checkpoint loaded by the `UNETLoader` connected to the trainer's `model` input:

| Workflow | Training checkpoint |
| --- | --- |
| `배포_공방_LoRA학습_캐릭터_MOSS_V2_0.json` | MOSS-Image Base ConvRot INT8 |
| `배포_공방_LoRA학습_스타일_MOSS_V2_0.json` | MOSS-Image Base ConvRot INT8 |
| `배포_공방_LoRA학습_캐릭터_MOSS_SFT_V2_0.json` | MOSS-Image SFT ConvRot INT8 |
| `배포_공방_LoRA학습_스타일_MOSS_SFT_V2_0.json` | MOSS-Image SFT ConvRot INT8 |

The trainer selects the `base` variant when the connected checkpoint is
`moss_image_base_int8_convrot.safetensors` and `sft` otherwise, and records
it in the LoRA's `base_variant` metadata. The built-in presets keep the Base
workflows; select an SFT workflow under "학습 워크플로우" to train on SFT.

The `MOSS 기본` character preset uses `md_soya MOSS LoRA V2`. It trains with
`anima_lora`'s MOSS trainer, batch 1, accumulation 1, Kaiming initialization,
5% warmup, gradient clip 1.0, caption dropout 0.0, EMA window 0.1, and BF16
LoRA weights. The preset supplies rank 32, alpha 128, Muon, learning rate
5e-5, resolution 1024, and the selected step budget. All four workflows
generate test images with the SFT ConvRot INT8 checkpoint and its 4-step LoRA
at strength 1, using Euler, simple scheduling and CFG 1.

The `MOSS 그림체` preset selects the style V2 workflow. Training uses the
connected Qwen3.5-9B INT8 encoder and FLUX.2 VAE. The V2 trainer uses Muon at
1e-4, rank 32, alpha 128, Kaiming initialization, 8 epochs, batch and
accumulation 1, clip 1.0, 5% warmup, caption dropout 0, EMA window 0.1, BF16
LoRA output and FP32 residuals. REPA is off. With 30 images this gives 240
updates. The default checkpoint interval is 200 updates.

The V2 loader prepares reusable forward weights and backward initialization
shards from the selected ConvRot file in a cache keyed by the source SHA-256.
Base and SFT each get their own cache of approximately 14.9 GB of additional
disk space, created on the first training run with that checkpoint.
Model download metadata is in `install_manifest.json`.

The upstream memory table reports roughly 9.1GB for INT8 DiT/encoder, batch 1,
1024 resolution and rank 16. Actual peaks depend on captions, buckets and GPU:
https://github.com/kohya-ss/sd-scripts/blob/cb70b96858477e716a2096292ab8aab433277f38/docs/moss_image_train_network.md

MOSS run directories retain a unique run identity, resolved configuration,
command and dataset hashes plus separate model/preprocessing source snapshots
and content-addressed versions in `moss-runtime.json`. Preview images are not
held-out evaluation results.
