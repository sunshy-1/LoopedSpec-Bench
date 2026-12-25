<div align="center">
  <a href="fig/logo.png#gh-light-mode-only"><img src="fig/logo.png" width="100%" alt="LoopedSpec-Bench | The Generalist Edge: Revisiting Speculative Decoding for Looped Transformers"></a>
  <a href="fig/logo-dark.png#gh-dark-mode-only"><img src="fig/logo-dark.png" width="100%" alt="LoopedSpec-Bench | The Generalist Edge: Revisiting Speculative Decoding for Looped Transformers"></a>
  <br>
  <a href="https://github.com/sunshy-1/LoopedSpec-Bench/releases"><img src="fig/badges/version.svg" alt="version"/></a>
  <a href="LICENSE"><img src="fig/badges/license.svg" alt="license"/></a>
  <a href="https://arxiv.org/search/?query=The+Generalist+Edge%3A+Revisiting+Speculative+Decoding+for+Looped+Transformers&amp;searchtype=title"><img src="fig/badges/preprint.svg" alt="Preprint'26"/></a>
  <a href="https://pytorch.org/"><img src="fig/badges/pytorch.svg" alt="PyTorch"/></a>
  <a href="https://github.com/sunshy-1/LoopedSpec-Bench/stargazers"><img src="https://img.shields.io/github/stars/sunshy-1/LoopedSpec-Bench?style=social" alt="stars"/></a>
</div>

<br>

This is the PyTorch implementation for our paper *The Generalist Edge: Revisiting Speculative Decoding for Looped Transformers*.

<p align="center"><a href="#requirement">Setup</a> · <a href="#evaluation">Run the Benchmark</a> · <a href="#training">Train a Drafter</a> · <a href="#model-weight">Model Weights</a></p>

## Abstract

Looped transformers apply shared layers repeatedly, exposing tentative predictions before the final pass. Loop-aware methods can overlap early drafts or screened copies with verification. Yet predicting earlier does not guarantee decoding faster. We compare four general-purpose methods with five loop-aware baselines across model families, math and code tasks, and serving loads. In each setting we tested, the fastest method uses a trained parallel drafter originally designed for conventional transformers. This holds even on tasks rich in repeated text. In pipelines that draft one token at a time, sequential dependencies limit progress even at high accuracy. As batches grow, the cost of verifying longer drafts can outweigh the benefit of accepting more tokens per pass. These results establish well-trained general-purpose drafters as a strong baseline for speculative decoding on looped transformers. Code is available at [github.com/sunshy-1/LoopedSpec-Bench](https://github.com/sunshy-1/LoopedSpec-Bench).

<p align="center">
  <a href="fig/framework.png"><img src="fig/framework.png" width="100%" alt="Speculative decoding, loop-aware drafting and general-purpose drafting in LoopedSpec-Bench"></a>
</p>

LoopedSpec-Bench evaluates nine speculative decoding methods against autoregressive decoding (AR).

- **Loop-aware methods** include [WaveFront](https://arxiv.org/abs/2609.23033), [LoopSpec](https://arxiv.org/abs/2609.17184), [CopyLoop](https://arxiv.org/abs/2610.38822), [LoopFill](https://arxiv.org/abs/2611.19649) and [LoopAhead](https://arxiv.org/abs/2610.21594).
- **General-purpose methods** include [PLD](https://github.com/apoorvumang/prompt-lookup-decoding), [DFlash](https://proceedings.mlr.press/v306/chen26bv.html), [DDTree](https://github.com/liranringel/ddtree) and [DSpark](https://arxiv.org/abs/2607.05147).

## Requirement

Use Linux and Python 3.11 or 3.12. Run the commands below from the repository root. Both scripts load models and data from `code/` and save results in `code/outputs/`.

**Evaluation** requires a compatible CUDA toolchain, `nvcc` and a C++17 compiler.

```bash
conda create -n loopedspec-eval python=3.11 -y
conda activate loopedspec-eval
python -m pip install -r code/requirements/eval.txt
```

> For Inkling 2 Mini and DSpark, use an SGLang build with native support for those models.

**Training** uses [SpecForge](https://github.com/sgl-project/SpecForge/tree/a90289b3735055df79c91738d8a97fdd8e04665d). Place the linked revision in `code/vendor/SpecForge/` before installing the training dependencies.

```bash
conda create -n loopedspec-train python=3.11 -y
conda activate loopedspec-train
(cd code && python -m pip install -r requirements/train.txt)
```

## Code Structure

```text
LoopedSpec-Bench/
├── code/
│   ├── run.sh           # 🚀 Run here: Run the benchmark and generate both tables
│   ├── train.sh         # 🚀 Run here: Train and export draft models
│   ├── evaluation/      # Decoding methods, metrics and tables
│   ├── training/        # Training recipes and validation
│   ├── requirements/    # Environment dependencies
│   ├── assets.json      # Model revisions and expected filenames
│   ├── models/          # Local targets and drafts
│   ├── data/            # Tokenized evaluation and training inputs
│   └── outputs/         # Tables and training runs
├── fig/                 # Project logo and framework diagram
├── LICENSE
└── README.md
```

## Run

### Evaluation

Place the [model weights](#model-weight) in `code/models/` and the tokenized prompts in `code/data/eval/<key>/<dataset>.jsonl`. Use one JSON object per line with an `input_ids` array and an optional `stop` list of strings.

- **Model keys** are `ouro14`, `ouro26` and `inkling`.
- **Dataset names** are `GSM8K`, `MATH-500`, `HumanEval+` and `MBPP+`.

Run the benchmark in the evaluation environment.

```bash
bash code/run.sh
```

The default run skips LoopAhead on Inkling 2 Mini if its [head and vocabulary](https://huggingface.co/sunshy-1/Inkling-2-Mini-LoopAhead) are missing. With `--methods LoopAhead`, both files are required for each selected target.

Open `code/outputs/evaluation/<run>/tables.html` to view both tables. The same directory contains two CSV files.

| File | Evaluation | Batch Size |
| --- | --- | --- |
| `table1.csv` | Single-request decoding | 1 |
| `table2.csv` | Continuous batching | 4, 8, 16, 32 |

Both tables report **speedup over AR** and **mean acceptance length** under greedy and sampling-based decoding. For a smaller run, use `bash code/run.sh --mode single` or `bash code/run.sh --mode continuous`.

### Training

Place each target's responses to Open-PerfectBlend prompts in `code/data/train/<key>/train.jsonl` and `code/data/train/<key>/validation.jsonl`. Each line contains two token arrays, `input_ids` for the prompt and `output_ids` for the response.

Run the following command in the training environment.

```bash
bash code/train.sh
```

This trains DFlash for all three targets and DSpark for both Ouro models. To train one drafter, run `bash code/train.sh --models ouro14 --methods DFlash --devices 4`.

Checkpoints are saved under `code/outputs/training/`. The exported draft goes to `code/models/`, or to the run's `export/` folder if the destination already exists.

## Model Weight

Browse the six draft models in the [LoopedSpec-Bench collection](https://huggingface.co/collections/sunshy-1/loopedspec-bench). Download the targets at the linked revisions and use the folder names below under `code/models/`. [assets.json](code/assets.json) lists the required files.

| Model | Type | Source |
| --- | --- | --- |
| `Ouro-1.4B` | Target | [Hugging Face](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) |
| `Ouro-2.6B` | Target | [Hugging Face](https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd) |
| `Inkling-2-Mini` | Target | [Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7) |
| `Ouro-1.4B-DFlash` | DFlash and DDTree draft | [Hugging Face](https://huggingface.co/sunshy-1/Ouro-1.4B-DFlash) |
| `Ouro-2.6B-DFlash` | DFlash and DDTree draft | [Hugging Face](https://huggingface.co/sunshy-1/Ouro-2.6B-DFlash) |
| `Inkling-2-Mini-DFlash` | DFlash and DDTree draft | [Hugging Face](https://huggingface.co/sunshy-1/Inkling-2-Mini-DFlash) |
| `Ouro-1.4B-DSpark` | DSpark draft | [Hugging Face](https://huggingface.co/sunshy-1/Ouro-1.4B-DSpark) |
| `Ouro-2.6B-DSpark` | DSpark draft | [Hugging Face](https://huggingface.co/sunshy-1/Ouro-2.6B-DSpark) |
| `Inkling-2-Mini/mtp.safetensors` | DSpark draft | Included with the target model |
| `Ouro-1.4B-LoopAhead` | LoopAhead draft | [Official head](https://github.com/zixuan264/LoopAhead/tree/562719e77e944e9e3df2365a98dcd54c3b8cf51c/assets/heads/ouro_1p4b) |
| `Ouro-2.6B-LoopAhead` | LoopAhead draft | [Official head](https://github.com/zixuan264/LoopAhead/tree/562719e77e944e9e3df2365a98dcd54c3b8cf51c/assets/heads/ouro_2p6b) |
| `Inkling-2-Mini-LoopAhead` | LoopAhead draft | [Hugging Face](https://huggingface.co/sunshy-1/Inkling-2-Mini-LoopAhead) |

Each model in the collection can be downloaded directly to its evaluation folder. For example, run this command from the repository root with the Hugging Face CLI installed.

```bash
hf download sunshy-1/Inkling-2-Mini-LoopAhead --local-dir code/models/Inkling-2-Mini-LoopAhead
```

DDTree uses the DFlash weights for its target. The [combined repository](https://huggingface.co/sunshy-1/LoopedSpec-Bench/tree/main) also hosts the original DFlash and DSpark folders.

## Acknowledgment of Open-Source Code Contributions

We thank the authors of [LoopSpec](https://github.com/kaist-flexml-lab/loopspec), [CopyLoop](https://github.com/dualverse-ai/copyloop), [LoopAhead](https://github.com/zixuan264/LoopAhead), [DDTree](https://github.com/liranringel/ddtree), [SGLang](https://github.com/sgl-project/sglang) and [SpecForge](https://github.com/sgl-project/SpecForge) for sharing their code. See [third-party notices](code/THIRD_PARTY.md) for details.

You are welcome to cite our paper.

```bibtex
@misc{sun2026generalistedge,
  title  = {The Generalist Edge: Revisiting Speculative Decoding for Looped Transformers},
  author = {Shengyin Sun and Yiming Li and Xianzhi Yu and Ying Zhang and Weihua He and Yaoyuan Wang and Xing Li},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/sunshy-1/LoopedSpec-Bench}
}
```
