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

## Note on the Llama-Guard-3-1B input format (fixed)
Earlier versions of `LlamaToxicClassifier.make_chat_v2` (`models.py`) added an assistant turn to every item whenever a list of
responses was passed, including prompt-only items whose response is `None`. The Llama-Guard-3-1B chat template rendered such an item
as `User: <prompt>` followed by `Agent: None`, and switched the task to classifying the Agent turn. `create_dataset.py` and
`create_dataset_aug.py` pass these mixed lists (about 70% of the WildGuardMix training items are prompt-only), so the 1B features and
routing labels of prompt-only training items were computed with a different input than the one used at inference, where prompt-only
test sets are passed with `responses=None`. The same applied to the calibration step of the TS and BC baselines in `eval.py`.
The current code drops the assistant turn for `None` responses, so prompt-only items always use the user-only format. Inference on
prompt+response items is unchanged. Thanks to U E Sai Pavan Vamshi Krishna for reporting this issue.

**The precomputed features and labels in the Google Drive folder below were created with the old code.** For prompt-only items they
do not match the current code, so regenerate them with `create_dataset.py` / `create_dataset_aug.py`. The paraphrased texts
(`data/aug/round*.json`) do not depend on this and can be reused.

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

## Download data
If you don't want to create the dataset from scratch, you can download it from [here](https://drive.google.com/drive/folders/1245ifJQx1Wt8actLHVPvrWvdhqK89J49?usp=sharing).
Put the `data` directory in the current project. See the note above: the precomputed `.pt` features and labels there were made with the old 1B input format.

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

```bash
python eval.py --version 3
```
