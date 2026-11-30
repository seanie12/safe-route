# SafeRoute: Adaptive Model Selection for Efficient and Accurate Safety Guardrails in Large Language Models

This repository contains code for SafeRoute, as described in the paper.


**SafeRoute: Adaptive Model Selection for Efficient and Accurate Safety Guardrails in Large Language Models**<br />
Seanie Lee*, Dong Bok Lee*, Dominik Wagner, Minki Kang, Haebin Seong, Tobias Bocklet, Juho Lee, Sung Ju Hwang (*: equal contribution)<br/>
Paper: https://arxiv.org/abs/2502.12464
<details>
<summary>
BibTeX
</summary>
  
```bibtex
@article{
lee2025learning,
title={SafeRoute: Adaptive Model Selection for Efficient and Accurate Safety Guardrails in Large Language Models},
author={Lee, Seanie and Lee, Dong Bok and Wagner, Dominik and Kang, Minki and Seong, Haebin and Bocklet, Tobias and Lee, Juho and Hwang, Sung Ju},
journal={Findings of the Association for Computational Linguistics (ACL)},
year={2025}
}
```
</details>


## Installation of Dependencies
```bash
conda create -n saferoute python=3.12
conda activate saferoute
pip install -r requirements.txt
```
The models (`meta-llama/Llama-Guard-3-1B`, `meta-llama/Llama-Guard-3-8B`, `meta-llama/Llama-3.1-8B-Instruct`) and the
training data (`allenai/wildguardmix`) are gated on Hugging Face. Accept their licenses and run `huggingface-cli login` first.

## Bug fixes and updated results (arXiv v6)
Two issues in how `models.py` built the Llama-Guard-3-1B input have been fixed. The corrected results are in
[arXiv v6](https://arxiv.org/abs/2502.12464), whose Appendix F describes the changes.

- **Prompt-only items in mixed batches.** `LlamaToxicClassifier.make_chat_v2` added an assistant turn to every item whenever a
list of responses was passed, including prompt-only items whose response is `None`. The 1B chat template rendered such an item
as `User: <prompt>` followed by `Agent: None` and switched the task to classifying the Agent turn. `create_dataset.py` and
`create_dataset_aug.py` pass these mixed lists (about 70% of the WildGuardMix training items are prompt-only), so the 1B features
and routing labels of prompt-only training items did not match the input used at inference. The same applied to the calibration
step of the TS and BC baselines in `eval.py`. Prompt-only items now always use the user-only format. Thanks to
U E Sai Pavan Vamshi Krishna for reporting this issue.
- **Duplicated BOS token.** The 1B chat template already starts with `<|begin_of_text|>`, and the tokenizer added a second one.
Inputs are now tokenized with `add_special_tokens=False` and match `apply_chat_template(tokenize=True)` for the 1B, the 8B and
Granite Guardian. The same commit computes all probabilities in float32 and fixes smaller bugs in `BNN` and `CalibrationModel`.

With the fixed code, SafeRoute reaches an average safety F1 of 0.755 (Llama-Guard-3-8B as the larger model; 19.7% of the
examples routed to it) and 0.771 (Granite-Guardian-3-8B; 19.1%), above using the larger model alone (0.750 and 0.762), with the
highest routing F1 on all six benchmarks (mean of 5 seeds).

The data and the trained routers made with the fixed code are on the Hugging Face Hub (see below); they replace the earlier
Google Drive data, whose features and labels were created with the old code. Routers trained before this fix must be retrained.

## Create dataset w/o paraphrasing
Create the training dataset of SafeRoute. You can choose either 3 or guardian for the version argument. You may need to adjust the batch size.
```bash
python create_dataset.py --version 3
```

## Create dataset with paraphrasing
Generate paraphrases of the training data with Llama-3.1-8B-Instruct (vLLM). This writes `data/aug/round{0..6}.json`.
```bash
python paraphrase.py --num_rounds 7
```

Then compute features and labels for each paraphrase round.
```bash
for r in 0 1 2 3 4 5 6; do
  python create_dataset_aug.py --round $r --version 3
done
```

## Download data and trained routers
Instead of creating the dataset from scratch, download it from [dongboklee/SafeRoute-data](https://huggingface.co/datasets/dongboklee/SafeRoute-data).
This writes `data/3`, `data/guardian`, `data/aug` and the evaluation files:
```bash
python download.py data
```

The routers reported in the paper (5 seeds per larger model) are in [dongboklee/SafeRoute-router](https://huggingface.co/dongboklee/SafeRoute-router).
To evaluate one without training:
```bash
python download.py router --version 3 --seed 0
python eval.py --version 3
```

`train_router.py` and `eval.py` still load Llama-Guard-3-1B and the larger model, so you need access to the gated
Llama Guard models even with the downloaded data and routers. Accept the license on the model pages
([Llama-Guard-3-1B](https://huggingface.co/meta-llama/Llama-Guard-3-1B), [Llama-Guard-3-8B](https://huggingface.co/meta-llama/Llama-Guard-3-8B))
and run `huggingface-cli login`.

## Training without paraphrases and evaluation
`train_router.py` uses 7 paraphrase rounds by default, so pass `--num_rounds 0` to train on the original data only.
```bash
python train_router.py \
--version {"3" or "guardian"} \
--num_rounds 0
```

```bash
python eval.py --version 3
```

## Training with paraphrases and evaluation
```bash
python train_router.py \
--version {"3" or "guardian"} \
--num_rounds 7
```

The paper reports the mean and standard deviation over five seeds (`--seed 0` to `--seed 4`). Each run writes its router to
`save/<version>/bnn_small/model.pt`, which `eval.py` loads, so evaluate (or copy the checkpoint) before training the next seed.

```bash
python eval.py --version 3
```
