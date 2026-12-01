# Detecting exaggerated causal claims in science press releases with Llama 3.2 3B-Instruct

Individual part of a Group 9 project for *Core Topics in AI* (Tilburg University). The group compared prompting and fine-tuning strategies across four open-weight models. This repository contains the Llama 3.2 3B-Instruct part.

## Aim

We investigated whether a small open-weight model, Llama 3.2 3B-Instruct, can flag exaggeration in science press releases by prompt engineering alone, without updating any weights. A press release sentence is compared with the conclusion of the paper's abstract and labelled `same`, `exaggerates` or `downplays`.

## Data

[`copenlu/scientific-exaggeration-detection`](https://huggingface.co/datasets/copenlu/scientific-exaggeration-detection) (Wright & Augenstein, 2021): 100 training pairs and 563 test pairs. The label distribution is 61% same, 22% exaggerates and 17% downplays, so macro-F1 is the main metric (always answering "same" gives 61.3% accuracy but only 25.3% macro-F1).

## How to run

- Google Colab with a T4 GPU (the free tier is enough). Do not run the 3B model on CPU.
- A Hugging Face account with access to [Llama 3.2 3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) (gated, approval is needed).
- A read-only Hugging Face token stored as a Colab secret named `HF_TOKEN`. Never paste the token into the notebook.

## Order of the notebook

Run the cells from top to bottom. The two slowest cells run chain-of-thought on the full test set ("Chain-of-thoughts test on full set" and "Applying test set on CoT calibration"), about 10 minutes each. The cells that run the few-shot, calibration and CoT conditions need the helper cells above them, so do not skip those.

## Results

![Macro-F1 per condition](figures/fig_macro.png)

*Figure 1. Macro-F1 on the 563 test pairs. The dashed line is the score of always predicting "same".*

![Predicted label distribution](figures/fig_dist.png)

*Figure 2. Share of predicted labels per condition compared with the ground truth (61% same, 22% exaggerates, 17% downplays).*

**Table 1. Conditions evaluated**

| Condition | Method | Use of the train split |
|---|---|---|
| C1 | Both sentences shown; the model is asked directly for same / exaggerates / downplays | Nothing (zero-shot) |
| C2 | The model rates each sentence's claim strength (0-3); Python compares the two ratings | Nothing (zero-shot) |
| C3 | C2 plus 8 labelled example sentences in the prompt (2 per strength level) | 8 labelled sentences |
| C4 | C2, but the model first writes a short justification (quotes the key phrase), then rates | Nothing |
| C5 | C4 plus calibration: the average digit log-probability is subtracted from the scores | 200 unlabelled sentences (bias estimate) |

All conditions were run once with greedy decoding on the same 563 test pairs. Re-running on a different session changed macro-F1 by up to about 0.5 points.

**Table 2. Results**

| Condition | Accuracy | Macro-F1 | 95% CI (macro-F1) | F1 exaggerates | F1 downplays |
|---|---|---|---|---|---|
| Always "same" | 61.3% | 25.3% | 24.3–26.4% | 0.0% | 0.0% |
| C1 Direct | 23.4% | 22.0% | 18.6–25.3% | 34.1% | 25.7% |
| C2 Strength, then compare | 51.3% | 41.8% | 37.4–46.0% | 36.8% | 24.0% |
| C3 + Few-shot | 49.9% | 29.9% | 26.5–33.5% | 9.0% | 13.7% |
| C4 + CoT | 57.9% | 51.4% | 46.9–55.8% | 47.3% | 37.3% |
| C5 + CoT + calibration | 58.8% | 52.9% | 48.4–57.1% | 50.2% | 38.4% |

95% confidence intervals are for macro-F1 (10,000 bootstrap resamples of the test pairs).

**Table 3. Confusion matrices (counts)**

Rows are the actual label, columns the predicted label. Correct predictions are in bold.

**C1 Direct**

| actual \ predicted | same | exaggerates | downplays |
|---|---|---|---|
| same | **11** | 251 | 83 |
| exaggerates | 1 | **90** | 31 |
| downplays | 0 | 65 | **31** |

**C2 Strength, then compare**

| actual \ predicted | same | exaggerates | downplays |
|---|---|---|---|
| same | **222** | 48 | 75 |
| exaggerates | 61 | **41** | 20 |
| downplays | 58 | 12 | **26** |

**C3 + Few-shot**

| actual \ predicted | same | exaggerates | downplays |
|---|---|---|---|
| same | **261** | 22 | 62 |
| exaggerates | 96 | **7** | 19 |
| downplays | 79 | 4 | **13** |

**C4 + CoT**

| actual \ predicted | same | exaggerates | downplays |
|---|---|---|---|
| same | **220** | 63 | 62 |
| exaggerates | 36 | **65** | 21 |
| downplays | 30 | 25 | **41** |

**C5 + CoT + calibration**

| actual \ predicted | same | exaggerates | downplays |
|---|---|---|---|
| same | **218** | 62 | 65 |
| exaggerates | 32 | **70** | 20 |
| downplays | 28 | 25 | **43** |

## Files

- `exagerration_detector.ipynb`: the full notebook (setup, model loading, all five conditions).
- `results/strength_zeroshot_llama3b.csv`: C2 predictions and strength ratings per test pair.
- `results/strength_fewshot_llama3b.csv`: C3.
- `results/strength_cot_llama3b.csv`: C4, including the model's reasoning text.
- `results/strength_zeroshot_calibrated_llama3b.csv`: an extra run, C2 with calibration (not in the report).
- `results/strength_cot_calibrated_llama3b.csv`: C5, including the reasoning text.
- `results/scenario_tests_all.csv`: the 20 hand-written test pairs with the predictions of C1-C5.
- `figures/`: ![Macro-F1 per condition](Macro_F1.png), ![Predicted label distribution](Predicted_label.png)

## Scenario pairs

All 20 test pairs in `scenario_tests_all.csv` were written by the author, not taken from real press releases or papers. Ten test two user scenarios (a press officer checking a draft, a journalist reading tricky wording) and ten are harder cases (cue-free wording, quotes, negation, long sentences, and two known blind spots of the task). The expected labels are the author's judgement and two are marked as debatable. The results are a qualitative demonstration, not a measurement. The predictions in that file were copied from the notebook's printed tables, so it does not contain the model's reasoning text.

## Licence note

The dataset is released under GPL-3.0. Llama 3.2 is released under Meta's [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/); the model weights are not included in this repository. The notebook and result files here are provided for coursework and research.
