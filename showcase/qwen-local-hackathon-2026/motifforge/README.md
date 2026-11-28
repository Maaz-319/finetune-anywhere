# MotifForge

MotifForge turns a short text brief into one clean, editable SVG motif, icon or simple logo. It is a Qwen3-1.7B model fine-tuned with QLoRA and quantized to Q4_K_M, and it runs on a CPU-only laptop through Ollama.

## What it does

A designer types a brief such as "a polka dot repeat tile with coral dots and cream gaps on a warm white background". MotifForge replies with one self-contained SVG document. The output can be opened in Inkscape or Illustrator, edited shape by shape, and scaled to any print size.

## Why we built it

Textile and apparel printing needs vector artwork. Screen printing, sublimation and large-format prints have to scale without losing quality. Most image generators produce PNGs, and those pixelate when enlarged. Tracing a PNG produces noisy paths that are hard to edit. A small language model can write SVG directly from the brief, producing compact shapes that a designer can change. Because it runs on a normal laptop, small print shops do not need a GPU or a cloud subscription.

The base Qwen3-1.7B can write SVG, but it often ignores the requested colors, uses color names SVG does not understand, or leaves the drawing unfinished. MotifForge is tuned to follow the brief's colors and composition and to always return one complete, valid SVG.

Demo video: https://youtu.be/9ARuUyWzKNY

## Dataset

Training set "D-mix", 2,200 training rows and 200 validation rows:

- **1,000 rows from the SVG-Stack captioned subset** ([JackertheHacker/svg-stack-qwen-captioned-subset](https://huggingface.co/datasets/JackertheHacker/svg-stack-qwen-captioned-subset), revision `80e42492`, derived from [StarVector's svg-stack](https://huggingface.co/datasets/starvector/svg-stack)). We used the "C-strict" filter: comments, metadata, editor markup, titles and descriptions stripped; `currentColor` replaced with black; long decimals rounded; SVG at most 1,000 tokens; captions at least 100 characters; no text, image, script or external references. The team confirmed with the hackathon organizers that this subset and its parent may be used for training and release. Credit: StarVector.
- **1,200 original, code-generated shape and color rows** (MIT). Each one is a simple shape in a named color on a named background, for example "a green circle on a cream background". They teach color names and short, closed SVGs. The data is split by (shape, color, background) combination, so the evaluation combinations never appear in training.
- Rows are short: median about 367 chat tokens.

Held-out evaluation (never used for training, prompts checked for overlap):

| Set | Rows | Reference SVG | What it measures |
| --- | ---: | --- | --- |
| Real held-out | 60 | yes | SVG-Stack test split, captions the model never saw |
| Project briefs | 20 | no | Original textile, logo and icon briefs written by the team |
| Synthetic held-out | 60 | yes | Unseen shape, color and background combinations |

## Training

- Tool: Unsloth, TRL `SFTTrainer`
- Platform: Kaggle free GPU, one Tesla T4 (16 GB) used
- Base model: `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, non-thinking chat template
- Method: 4-bit QLoRA, rank 32, alpha 64, all attention and MLP projections, learning rate 2e-4, 2 epochs, batch 1 with gradient accumulation 8, warmup 10 percent, AdamW 8-bit, seed 42, context 2,048
- Software: unsloth 2026.11.12, torch 2.11.0+cu130, transformers 4.57.6, trl 0.22.2, peft 0.21.2, datasets 4.3.0
- Training time: 29.6 minutes (550 optimizer steps). Mean train loss 0.53, validation loss 0.389 after epoch 1 and 0.371 after epoch 2
- Peak VRAM: 4.65 GiB
- Notebook: [`motifforge/train_dmix.ipynb`](https://github.com/Maaz-319/finetune-anywhere/blob/main/motifforge/train_dmix.ipynb)

## Run it locally

```bash
# 1. Download the quantized model, Modelfile and demo app (skips the LoRA adapter)
pip install -U huggingface_hub
hf download maaz-319/motifforge-qwen3-1.7b --exclude "adapter/*" --local-dir motifforge

# 2. Create and run it in Ollama
cd motifforge
ollama create motifforge -f Modelfile
ollama run motifforge "A minimal sunburst logo with twelve terracotta rays around a small circle on an off white background."

# 3. Optional Gradio demo with live preview at several sizes and SVG download
pip install -r requirements.txt
python app.py --model motifforge --max-new-tokens 1800
```

- Quantization: Q4_K_M GGUF, 1.11 GB
- Runtime: Ollama, temperature 0, repeat penalty 1.1 over the last 64 tokens, context 4,096, Qwen3 non-thinking template (see `Modelfile`)
- Hardware tested: Lenovo ThinkBook 14 G6, 16 GB DDR5, Ubuntu, CPU only
- CPU: 13th Gen Intel Core i7-1355U, no GPU
- Generation speed: 9 to 10 tokens per second (median 9.1 over 5 briefs)
- Time per SVG: 18 to 46 seconds for a normal 160 to 410 token answer.
- Peak RAM: 2.2 GB for the Ollama server and model runner together
- For comparison, the base `qwen3:1.7b` from the Ollama library (1.4 GB) ran at 7 to 11 tokens per second on the same laptop, and 1 of 3 sample briefs ran to the 1,800 token cap without producing valid SVG.

Measured with [`motifforge/benchmark_local.py`](https://github.com/Maaz-319/finetune-anywhere/blob/main/motifforge/benchmark_local.py). This is a small speed sample, not a quality benchmark. The quality comparison is the Kaggle table below.

## Before and after

All numbers use greedy decoding with identical settings for both models, on prompts the model never saw during training.

| Set | Model | Valid SVG | Finished | Blank | Color match | Mean SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Project briefs (20) | base | 95.0% | 95.0% | 5.0% | 0.798 | n/a |
| Project briefs (20) | tuned | **100%** | **100%** | **0.0%** | **0.933** | n/a |
| Synthetic held-out (60) | base | 98.3% | 98.3% | 3.3% | 0.807 | 0.642 |
| Synthetic held-out (60) | tuned | **100%** | **100%** | **0.0%** | **0.949** | **0.959** |
| Real held-out (60) | base | 88.3% | 95.0% | 1.7% | 0.925 | 0.596 |
| Real held-out (60) | tuned | **95.0%** | 95.0% | **0.0%** | 0.746 | 0.428 |

These come from the Kaggle run: the 4-bit base model with and without the LoRA adapter, greedy decoding, up to 1,800 new tokens, stopping at the first `</svg>`. Raw outputs, per-row scores and side-by-side renders for every prompt are in `motifforge-evidence.zip` on the [model page](https://huggingface.co/maaz-319/motifforge-qwen3-1.7b).

How we judged it:

- **Valid SVG**: well-formed XML with an `svg` root and a viewBox, no scripts, images, text or external links.
- **Finished**: the answer reached `</svg>` instead of running out of tokens.
- **Blank**: renders, but almost no visible ink.
- **Color match**: the share of colors named in the prompt that appear in the SVG within a small RGB distance.
- **SSIM**: pixel similarity to the reference drawing. It is a secondary signal, because many different drawings satisfy one brief.

### Example: a project brief the model never saw

Prompt: `A target motif of four concentric rings in plum and blush on a warm white background, minimal line art.`

![Base, tuned](example-rings.png)

The base model drew its four rings as white circles on a white page, so they are invisible, then stacked four identical plum triangles in the middle. The tuned model drew exactly four concentric rings in plum on a warm background, with real hex colors, in 423 characters.

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" fill="#FFF3D6"/><circle cx="32" cy="32" r="10" fill="none" stroke="#6A2C70" stroke-width="6"/><circle cx="32" cy="32" r="22" fill="none" stroke="#6A2C70" stroke-width="6"/><circle cx="32" cy="32" r="34" fill="none" stroke="#6A2C70" stroke-width="6"/><circle cx="32" cy="32" r="46" fill="none" stroke="#6A2C70" stroke-width="6"/></svg>
```

![Polka dot tile, base and tuned](example-polka.png)

Side-by-side renders for every prompt in all three sets are in `motifforge-evidence.zip` on the [model page](https://huggingface.co/maaz-319/motifforge-qwen3-1.7b).


## What we learned

- Training-target length and style shape the output. Short, cleaned SVGs taught the model to return compact, complete drawings.
- Mixing in simple, code-generated color-and-shape rows taught the model to use real hex colors that match the brief.
- Valid-SVG rate and color match are clearer signals for this task than training loss, because most SVG tokens are coordinates.
- Next steps: more motif families (paisley, damask, ikat, florals) in the generator, and distilling drawings from a larger Qwen model.

## Team

- Maaz, GitHub [Maaz-319](https://github.com/Maaz-319): training, evaluation, submission
- Ahmad, GitHub [Ahmad-Rzx](https://github.com/Ahmad-Rzx): data preparation, permissions and validation
- Waleed, GitHub [waleeedxd](https://github.com/waleeedxd): local inference and demo

Credits: Qwen3-1.7B by the Qwen team (Apache-2.0), Unsloth, TRL, StarVector svg-stack and the captioned subset by JackertheHacker, Ollama, CairoSVG.
