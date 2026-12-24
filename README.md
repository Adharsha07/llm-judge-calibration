# llm-judge-calibration

An offline lab for the question every LLM evaluation pipeline eventually hits: **can I trust my LLM judge?**

Teams use a model to grade other models ("LLM-as-judge") because human labels are slow and expensive. But judges have
habits. They prefer whichever answer they read first, they reward long answers for being long, and they say "95% sure"
when they are right 85% of the time. This repo measures those problems against human labels and shows the fixes that
work, all without an API key.

## What it does

1. **Builds a labelled dataset.** 600 question/answer pairs across six topics (support replies, coding help,
   summarization, factual Q&A). Each question has a five-point rubric and two known-wrong claims. Answers are real
   sentences: some cover more rubric points, some state a wrong claim, some are padded with filler. Three simulated
   annotators label every pair (A better, B better, tie) and score each answer 1 to 5, with realistic disagreement.
2. **Runs an offline stub judge** that reads each answer, finds rubric points (missing a few, like a model), and has two
   documented judge biases built in: a bonus for the first slot and credit for length.
3. **Measures it against the humans:** agreement and Cohen's kappa, a bootstrap confidence interval, how often it
   picks a padded answer that is not actually better, how often its verdict flips when you swap the order, quadratic
   weighted kappa for 1-5 scores, and calibration (ECE, Brier, reliability table).
4. **Applies fixes one at a time** so you can see what each one buys:
   - **swap and average**: ask in both orders and average the margins, which cancels the first-slot bonus (2 calls per pair);
   - **anchored rubric**: explicit score anchors and "length is not a criterion" (see `src/judgecal/prompts.py`);
   - **calibrated confidence**: refit the judge's confidence on a held-out calibration split (Platt scaling).
5. **Gates CI** on the fixed judge staying close to human agreement.

## Results

```
$ judgecal report --no-bins
LLM-as-judge calibration lab: 300 test pairs, 300 calibration pairs

Human ceiling (3 annotators, mean of each pair of annotators):
  pairwise agreement  80.9% | kappa 0.70 | 1-5 score QWK 0.89

Pairwise verdicts vs human labels (test split)
  setup                                  calls  vs gold vs 1 human  kappa          95% CI longer wins*    ECE
  -----------------------------------------------------------------------------------------------------------
  1. naive judge, one order                  1    59.0%      59.8%   0.35          53-64%        47.9%  0.294
  2. + swap order and average                2    64.7%      65.3%   0.43          59-70%        45.0%  0.258
  3. + anchored rubric                       2    82.0%      78.9%   0.72          77-86%         7.1%  0.096
  4. + calibrated confidence                 2    82.0%      78.9%   0.72          77-86%         7.1%  0.059
  ablation: anchored rubric, one order       1    69.3%      68.2%   0.51          64-74%        22.9%  0.224
  * 140 verbosity traps: the longer answer is 20+ words longer but not better. Humans picked it 1.4% of the time.

Position bias (same judge, pair asked in both orders)
  naive      verdict flips on 34.7% of pairs; first slot wins 64.1% of decisive calls (50% = no bias)
  anchored   verdict flips on 30.0% of pairs; first slot wins 63.6% of decisive calls (50% = no bias)

Pointwise 1-5 scores vs human median score
  naive rubric     QWK 0.84 | corr(length, judge minus human) +0.56 | mean gap -0.06
  anchored rubric  QWK 0.86 | corr(length, judge minus human) -0.05 | mean gap -0.17

Calibration fix: confidence = sigmoid(1.98 * |margin| -0.05), fitted on the calibration split
```

How to read it:

- **Compare "vs 1 human" with the human ceiling**, not "vs gold". Gold is the majority of three annotators, which is
  cleaner than any one person, so a judge can score above 80.9% against it. The fair question is whether the judge
  agrees with a single human as often as two humans agree with each other: the fixed judge is 78.9% vs 80.9%.
- **The naive judge picks the padded answer on 48% of verbosity traps.** Humans pick it 1.4% of the time. Swapping order
  barely helps here, because that is not a position problem. The anchored rubric takes it to 7%.
- **Position bias is large and anchoring does not touch it.** The verdict flips on about a third of pairs when the
  order is swapped. The ablation row shows anchoring alone (one order) reaches only 69%, so both fixes are needed.
- **Calibration changes confidence, not verdicts.** Rows 3 and 4 have identical labels. Before the fix the judge said
  98% on average and was right 88% of the time; after it, ECE drops from 0.096 to 0.059.

## Run it

```bash
git clone https://github.com/Adharsha07/llm-judge-calibration
cd llm-judge-calibration
pip install -e ".[dev]"

judgecal report          # full comparison, with reliability tables
judgecal report --json   # headline numbers as JSON
judgecal show 1          # one pair, the annotators' labels and every judge verdict
judgecal gate            # exit 1 if the fixed judge misses the thresholds
pytest -q                # 133 tests
```

No dependencies beyond the standard library. Python 3.10 to 3.12.

## Layout

| File | What it holds |
|---|---|
| `src/judgecal/bank.py` | Six topics, each with a five-point rubric, two wrong claims, plus filler sentences |
| `src/judgecal/dataset.py` | Builds answers and the three simulated annotators; calibration/test split |
| `src/judgecal/judge.py` | Stub judge (naive and anchored), single-order, swap-and-average and swap-consensus protocols |
| `src/judgecal/metrics.py` | Agreement, Cohen's kappa, QWK, Pearson/Spearman, ECE, Brier, reliability bins, bootstrap CI |
| `src/judgecal/calibration.py` | Platt scaling (Newton's method) and isotonic regression (pool adjacent violators) |
| `src/judgecal/experiment.py` | Runs every setup on the test split, fits calibration on the calibration split |
| `src/judgecal/gate.py` | CI thresholds for the fixed judge |
| `src/judgecal/prompts.py` | Naive and anchored judge prompts for a real model |
| `src/judgecal/adapters/anthropic_judge.py` | Optional: the same protocol with a real Claude judge |

## Using a real model as the judge

`StubJudge.compare(item, first, second)` returns `(slot, margin, confidence)`. Anything with that shape plugs into
`judge_single_order` and `judge_swap_average`. The optional adapter does it with the Anthropic Messages API:

```bash
pip install -e ".[anthropic]"
export ANTHROPIC_API_KEY=...
JUDGE_MODEL=<model id> python -m judgecal.adapters.anthropic_judge 5
```

Swap-and-average doubles the number of judge calls, so price it on a sample first.

## Mapping to real tools

| This repo | In production |
|---|---|
| Three simulated annotators and a majority label | A small human-labelled "golden set" (a few hundred items) labelled by 2-3 people, with inter-annotator agreement reported |
| `judge_swap_average` | Position swapping as recommended in the MT-Bench / Chatbot Arena work; LangSmith and promptfoo pairwise evaluators can run both orders |
| Anchored rubric prompt | Rubric-based graders such as promptfoo `llm-rubric`, OpenAI Evals model-graded templates, Ragas aspect critics, Prometheus-style score rubrics |
| Verbosity traps | Length-controlled win rates (AlpacaEval 2.0 LC) |
| Platt scaling on a calibration split | Recalibrating judge confidence before using it for routing, abstention or human review thresholds |
| `judgecal gate` in CI | An eval job that blocks a prompt or judge-model change if agreement with the golden set drops |

## Limits

The judge and annotators are simulated, so the exact numbers come from the knobs in `judge.py` and `dataset.py`
(position bonus 0.5, naive length weight 0.9, human noise 0.25). The value is in the method: how to measure a judge
against people, which biases to test for, and how to check that a fix worked on held-out data. Swap the stub for a real
judge and the same code gives real numbers.
