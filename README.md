# Topic classification of Kazakh and Russian product reviews

CSCI1409 final project, Option C.

**Question:** does a fine-tuned multilingual Transformer classify real product
reviews better than an LSTM trained from scratch?

Input: one product review in Kazakh, Russian or a mix. Output: one of 5 topics.

**Answer:** yes. On 150 reviews from kaspi.kz, DistilBERT reaches a macro-F1 of
0.477 ± 0.033 and the LSTM 0.392 ± 0.009 (mean and standard deviation of 3 seeds).
Both do much worse than on validation data, see [Results](#results).

[Report](report/report.pdf) · [Slides](report/slides.pdf) · [Demo](demo.ipynb) · [Trained weights](https://github.com/Conqueror321/kazakh-russian-review-topics/releases/tag/v1.0) · [Error analysis](results/error_analysis.md) · [All runs](results/experiments.csv)

## Labeling rules

Written before labeling started. The last nine unclear cases were added or
refined while the training labels were checked, before any test review was
labeled. The examples in this section are invented to illustrate the rules; they
are not part of any split.

### Categories

| Label | Use when the main point of the review is | Example |
|---|---|---|
| `delivery` | late, lost or damaged in transit, courier or pickup problems, never arrived | «Заказ шёл три недели» |
| `quality` | the right item, but it is broken, weak, badly made, smells, or runs small | «Сапасы нашар, екі күнде сынып қалды» |
| `wrong_item` | not what was ordered: other colour, size or model, missing parts, counterfeit | «Заказала чёрный, келгені ақ» |
| `price` | too expensive, cheaper elsewhere, not worth the money | «Бағасы тым қымбат» |
| `positive` | the customer is satisfied overall | «Өте жақсы, всем советую» |

### How to decide

Apply the steps in order and stop at the first one that fits.

1. **Satisfied overall?** Label `positive`, even if a small complaint is
   mentioned. «Отличный чайник, только шнур короткий» is `positive`. Exception:
   if the product is good but the delivery was late, label `delivery`. Accepting
   a bad item only because it is cheap does not count as satisfied.
2. **One complaint?** Label its topic.
3. **Several complaints?** Choose the one the author presents as the main reason
   for being unhappy: it comes first, is stressed, or takes up most of the text.
4. **Still tied?** Use this order: `wrong_item`, `quality`, `delivery`, `price`.
5. **No topic fits?** Label `exclude`. This covers reviews with no reason given
   («Ужас»), neutral remarks, questions, complaints only about seller service, and
   reviews in other languages, such as English.

18 of the 1022 training candidates were excluded. The test set has no excluded
reviews.

### Unclear cases

| Case | Label | Reason |
|---|---|---|
| «Размер маломерит» | `quality` | the ordered size arrived, but it fits badly |
| «Заказала M, пришёл S» | `wrong_item` | another size arrived |
| «Это не оригинал, подделка» | `wrong_item` | the customer ordered an original |
| «Коробка пустая» | `wrong_item` | the ordered item is missing |
| «Пришёл разбитый, коробка мятая» | `delivery` | the text points to transit damage |
| «Пришёл и не включается» | `quality` | nothing points to transit damage |
| «За такую цену супер» | `positive` | price is praised |
| «Дорого для такого качества» | `price` | the complaint is about value for money |
| «Тонкая ткань, не стоит своих денег» | `price` | the material is only described, the conclusion is about money |
| «Качество плохое, не стоит своих денег» | `quality` | bad quality is named directly as the reason |
| «Швы кривые, нитки торчат, дырка, не стоит своих денег» | `quality` | concrete defects are the reason for the conclusion |
| «Мой размер, но утонула в нём, своих денег не стоит» | `quality` | the bad fit is a concrete problem, and no other size was sent |
| «Не соответствует фото: другой фасон» | `wrong_item` | the product differs from what was shown |
| «Крема только половина» | `quality` | the right item arrived, but it is underfilled; a missing part or an empty box is `wrong_item` |
| «Не соответствует фото: ткань тонкая, швы кривые» | `quality` | the named differences are defects, not another product |
| «Доставка платная, а я думал, бесплатная» | `price` | the complaint is about the cost, not about the delivery itself |
| «Тауар жақсы, бірақ жеткізу 3 күнге кешікті» | `delivery` | the delay is the only problem to act on |

Judge by the text only. The star rating never decides the label.

### Language

| Value | Rule |
|---|---|
| `kk` | Kazakh words only |
| `ru` | Russian words only |
| `mixed` | words from both languages, for example «Доставка өте тез болды» |

Brand names, model names, units and words used in both languages (телефон,
размер, магазин) do not make a review mixed. Neither do names of products and
their parts (зарядка, флешка, сверло).

## Training and validation data

| Source | Language | License | Version |
|---|---|---|---|
| [ai-forever/ru-reviews-classification](https://huggingface.co/datasets/ai-forever/ru-reviews-classification), train file | Russian | Apache-2.0 | `0f67d91` |
| [datascience2201/kaspi_reviews1](https://huggingface.co/datasets/datascience2201/kaspi_reviews1) | Kazakh, Russian, mixed | Apache-2.0 | `adff345` |
| [issai/kazsandra](https://huggingface.co/datasets/issai/kazsandra) (Yeshpanov and Varol, 2024), `full/full.csv`, `market` domain | Kazakh, mixed | CC BY 4.0 | SHA-256 `496035dd` |

`src/build_candidates.py` selects the candidates with a fixed seed. Complaints
are found by keywords, so reviews that describe a problem in unusual words are
underrepresented.

The source datasets have no topic labels. Topics and languages were added for this
project by the rules above. They are in `data/train/train_review.xlsx`, where
`input` is the review and `target` is its topic. `train.csv` and `val.csv` are
made from this table by `src/split.py`.

The sources do not name review authors, so reviews by one author cannot be
grouped. Exact and near-exact duplicates are removed.

## Test set

`data/test/test.csv` has 150 reviews from public product pages on
[kaspi.kz](https://kaspi.kz), collected on 18 December 2026. They cover 67
products in 14 categories, with 50 reviews each in Kazakh, Russian and mixed
language. The author labeled them by the rules above. The file was pushed before
any model was trained and is not changed afterwards.

- None of the training reviews come from this collection. Products that appear in
  `kaspi_reviews1` are not used: Axis-Y serum, iPhone, cotton pads, the bicycle
  and Omega-3.
- `src/check_test.py` rejects any test review that also appears among the training
  candidates. `src/split.py` also stops on near-copies.
- Personal data is removed, spelling mistakes are kept.
- There are 30 reviews per topic on purpose, so the topic shares in the test set
  do not show how often each problem occurs on the site.
- The collection table with links and dates is not published. It is available at
  the defense.

## Models

| | LSTM (baseline) | DistilBERT |
|---|---|---|
| Start | random weights | `distilbert-base-multilingual-cased` |
| Tokens | whole words seen at least twice in training | subwords |
| Architecture | embedding 128, bidirectional LSTM 128, dropout 0.5, linear layer | 6 Transformer layers and a new classification head |
| Learning rate | 1e-3 | 3e-5 |
| Epochs | 30 | 8 |

Both use batches of 16, AdamW and cross-entropy loss with class weights, so that
rare topics count more. The epoch with the best validation macro-F1 is kept. The
models differ in architecture, tokenization and pretraining, so they are compared
as two complete solutions.

## Results

| Model | Seeds | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| LSTM | 3 | 0.632 ± 0.019 | 0.392 ± 0.009 | 0.424 ± 0.014 |
| DistilBERT | 3 | 0.675 ± 0.018 | **0.477 ± 0.033** | **0.498 ± 0.027** |
| DistilBERT, pretrained layers frozen | 1 | 0.476 | 0.407 | 0.433 |

DistilBERT minus LSTM: 95% bootstrap interval from 0.015 to 0.150 macro-F1.

| Test macro-F1 | Kazakh (50 reviews) | Russian (50) | Mixed (50) |
|---|---|---|---|
| LSTM | 0.398 ± 0.048 | 0.203 ± 0.015 | 0.455 ± 0.049 |
| DistilBERT | 0.437 ± 0.057 | 0.438 ± 0.009 | 0.482 ± 0.055 |

![Loss curves](results/figures/loss_curves.png)

![Confusion matrices](results/figures/confusion_matrices.png)

- **Why the test score is lower.** The test set comes from another source and
  contains other problems. In training, delivery complaints are mostly about
  delays. In the test set 17 of 30 are about items damaged on the way, and
  DistilBERT finds only 8% of those. Half of the training reviews are `quality`,
  and both models fall back on it.
- **What did not work: freezing the pretrained layers.** Validation macro-F1 fell
  from 0.675 to 0.476. Only the new head is trained then, and the general
  features of DistilBERT are not enough to separate these topics.
- **Overfitting.** Validation loss starts to rise after about 4 epochs for
  DistilBERT and 7 for the LSTM, while training loss goes to zero.

Learning rates were chosen on validation data with seed 1:

| Model | Lower | Used | Higher |
|---|---|---|---|
| LSTM | 3e-4: 0.570 | 1e-3: **0.652** | 3e-3: 0.629 |
| DistilBERT | 2e-5: 0.620 | 3e-5: **0.659** | 5e-5: 0.637 |

```
.venv/bin/python src/train.py --model lstm --seed 1 --device cpu --lr 3e-4        # and 3e-3
.venv/bin/python src/train.py --model distilbert --seed 1 --lr 2e-5               # and 5e-5
```

## Run

Python 3.12, Apple M4 with 16 GB. The LSTM was trained on the CPU and DistilBERT
on the GPU (MPS). The code also supports CUDA.

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python src/split.py
.venv/bin/python src/train.py --model lstm --seed 1
.venv/bin/python src/train.py --model distilbert --seed 1
.venv/bin/python src/train.py --model distilbert-frozen --seed 1
```

The main comparison runs `lstm` and `distilbert` with seeds 1, 2 and 3. Add
`--device cpu` to repeat the LSTM numbers exactly. `train.py` refuses to start
until `data/test/test.csv` is on GitHub.

```
.venv/bin/python src/evaluate.py results/models/<run>.pt   # test predictions
.venv/bin/python src/metrics.py                            # every number in Results
.venv/bin/python src/plots.py                              # both figures
```

`metrics.py` needs only the saved files in `results/test_predictions`, not a model.
Its output is in `results/metrics.txt`. `src/error_stats.py` computes the numbers
used in the error analysis, its output is in `results/error_stats.txt`.

To try a new review, run the single code cell in `demo.ipynb`. It downloads the
weights (541 MB) on the first run:

```
.venv/bin/jupyter notebook demo.ipynb
```

- `split.py` holds out 15% for validation with the same topic shares, seed 42.
  Training reviews that share at least 80% of their words with a validation
  review are removed. It stops if a test review has such a copy in either part.
- `train.py` keeps the epoch with the best validation macro-F1. Every run,
  including failed ones, is added to `results/experiments.csv`.
- `build_candidates.py` needs the source datasets in `data/raw`. They are not in
  the repository, but its result, `data/train/candidates.csv`, is.
- On a GPU the same seed can give slightly different results because of rounding.
