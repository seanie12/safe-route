# SafeRoute: Adaptive Model Selection for Efficient and Accurate Safety Guardrails in Large Language Models

Seanie Lee\*, Dong Bok Lee\*, Dominik Wagner, Minki Kang, Haebin Seong, Tobias Bocklet, Juho Lee, Sung Ju Hwang (\*: equal contribution)<br/>
Findings of ACL 2025

[**Paper**](https://arxiv.org/abs/2502.12464) | [**Data**](https://huggingface.co/datasets/dongboklee/SafeRoute-data) | [**Trained routers**](https://huggingface.co/dongboklee/SafeRoute-router)

SafeRoute is a small router that decides, for each input, whether the small safety guard (Llama-Guard-3-1B) is enough or the
input should go to a larger one (Llama-Guard-3-8B or Granite-Guardian-3-8B). It is trained on the last-layer features of the
small model and sends only the hard examples to the larger model.

> [!NOTE]
> **Updated in arXiv v6.** We fixed two bugs in how the Llama-Guard-3-1B input was built, and regenerated the data and
> routers with the fixed code. See [Bug fixes in arXiv v6](#bug-fixes-in-arxiv-v6) for details.
>
> 🙏 **Thanks to U. E Sai Pavan Vamshi Krishna for finding and reporting the prompt-only input format bug.**

| Larger model | | SafeRoute safety F1 | Larger model alone F1 | SafeRoute routing F1 |
|---|---|:---:|:---:|:---:|
| Llama-Guard-3-8B | Before the fix | 0.748 | 0.750 | 0.496 |
| | **After the fix (arXiv v6)** | **0.755** | 0.750 | **0.505** |
| Granite-Guardian-3-8B | Before the fix | 0.761 | 0.760 | 0.527 |
| | **After the fix (arXiv v6)** | **0.771** | 0.762 | **0.540** |

<sub>Averages over the six benchmarks, mean of 5 seeds. With the fix, SafeRoute routes 19.7% (Llama-Guard-3-8B) and 19.1%
(Granite-Guardian-3-8B) of the examples to the larger model, and its average safety F1 is above using the larger model alone
for both larger models.</sub>

## Installation
```bash
conda create -n saferoute python=3.12
conda activate saferoute
pip install -r requirements.txt
```

The code loads models and data that are gated on Hugging Face. Accept the license on each page, then log in:
- Models: [Llama-Guard-3-1B](https://huggingface.co/meta-llama/Llama-Guard-3-1B), [Llama-Guard-3-8B](https://huggingface.co/meta-llama/Llama-Guard-3-8B), and [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) (only for paraphrasing)
- Data: [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix) (used for evaluation and for creating the training data)

```bash
huggingface-cli login
```

## Quick start: evaluate a trained router
Every command takes `--version`, the larger model that SafeRoute routes to:

| `--version` | Small model | Larger model |
|---|---|---|
| `llama-guard-3-8b` (default) | Llama-Guard-3-1B | Llama-Guard-3-8B |
| `granite-guardian-3-8b` | Llama-Guard-3-1B | Granite-Guardian-3-8B |

A router is trained for one larger model, so each `--version` has its own routers. We provide five per larger model
(`--seed 0` to `--seed 4`) on [dongboklee/SafeRoute-router](https://huggingface.co/dongboklee/SafeRoute-router).
Download one and evaluate it on the six benchmarks (the evaluation sets are already in `data/`):

```bash
# Llama-Guard-3-8B as the larger model
python download.py router --version llama-guard-3-8b --seed 0
python eval.py --version llama-guard-3-8b --seed 0

# Granite-Guardian-3-8B as the larger model
python download.py router --version granite-guardian-3-8b --seed 0
python eval.py --version granite-guardian-3-8b --seed 0
```

The paper reports the mean and standard deviation over the five seeds:
```bash
for seed in 0 1 2 3 4; do
  python download.py router --version llama-guard-3-8b --seed $seed
  python eval.py --version llama-guard-3-8b --seed $seed
done
```

| | Path |
|---|---|
| Router | `save/<version>/seed<seed>/model.pt` |
| Results (F1, precision, recall, AUPRC, ratio routed to the larger model) | `results/<benchmark>/<version>/seed<seed>/ours.json` |

## Train your own router (optional)

### 1. Get the training data
**Option A: download it.** The features and routing labels we used are on
[dongboklee/SafeRoute-data](https://huggingface.co/datasets/dongboklee/SafeRoute-data). This writes `data/<version>/`
and `data/aug/` (about 4.7 GB for both larger models):
```bash
python download.py data                                    # both larger models
python download.py data --version llama-guard-3-8b         # one larger model only
```

**Option B: create it.** Compute the features and labels for the WildGuardMix training set. Adjust the batch size to your GPU.
```bash
python create_dataset.py --version llama-guard-3-8b
```

Then paraphrase the training data with Llama-3.1-8B-Instruct (vLLM), which writes `data/aug/round{0..6}.json`, and compute
features and labels for each round. The paraphrases are shared by both larger models.
```bash
python paraphrase.py --num_rounds 7
for r in 0 1 2 3 4 5 6; do
  python create_dataset_aug.py --round $r --version llama-guard-3-8b
done
```

### 2. Train
```bash
for seed in 0 1 2 3 4; do
  python train_router.py --version llama-guard-3-8b --num_rounds 7 --seed $seed
done
```

Each run saves its router to `save/<version>/seed<seed>/model.pt`. Use `--num_rounds 0` to train on the original data only,
without paraphrases.

### 3. Evaluate
```bash
for seed in 0 1 2 3 4; do
  python eval.py --version llama-guard-3-8b --seed $seed
done
```

## Bug fixes in arXiv v6
Two issues in how `models.py` built the Llama-Guard-3-1B input have been fixed. The corrected results are in
[arXiv v6](https://arxiv.org/abs/2502.12464), whose Appendix F describes the changes.

- **Prompt-only items in mixed batches.** `LlamaToxicClassifier.make_chat_v2` added an assistant turn to every item whenever a
list of responses was passed, including prompt-only items whose response is `None`. The 1B chat template rendered such an item
as `User: <prompt>` followed by `Assistant: None` and switched the task to classifying the Agent turn. `create_dataset.py` and
`create_dataset_aug.py` pass these mixed lists (about 70% of the WildGuardMix training items are prompt-only), so the 1B features
and routing labels of prompt-only training items did not match the input used at inference. The same applied to the calibration
step of the TS and BC baselines in `eval.py`. Prompt-only items now always use the user-only format. Thanks to
U E Sai Pavan Vamshi Krishna for reporting this issue.
- **Duplicated BOS token.** The 1B chat template already starts with `<|begin_of_text|>`, and the tokenizer added a second one.
Inputs are now tokenized with `add_special_tokens=False` and match `apply_chat_template(tokenize=True)` for the 1B, the 8B and
Granite Guardian. The same commit computes all probabilities in float32 and fixes smaller bugs in `BNN` and `CalibrationModel`.

With the fixed code, SafeRoute has the highest routing F1 on all six benchmarks (before the fix, it was second on OAI with
both larger models) and a higher average safety F1 than using the larger model alone (see the table above).

The data and routers on the Hugging Face Hub were made with the fixed code. They replace the earlier Google Drive data, whose
features and labels were created with the old code. Routers trained before this fix must be retrained.

## Citation
```bibtex
@article{
lee2025learning,
title={SafeRoute: Adaptive Model Selection for Efficient and Accurate Safety Guardrails in Large Language Models},
author={Lee, Seanie and Lee, Dong Bok and Wagner, Dominik and Kang, Minki and Seong, Haebin and Bocklet, Tobias and Lee, Juho and Hwang, Sung Ju},
journal={Findings of the Association for Computational Linguistics (ACL)},
year={2025}
}
```
