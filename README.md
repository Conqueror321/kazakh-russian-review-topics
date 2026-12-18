# Topic classification of Kazakh and Russian product reviews

CSCI1409 final project, Option C.

**Question:** does a fine-tuned multilingual Transformer classify real product
reviews better than an LSTM trained from scratch?

Input: one product review in Kazakh, Russian or a mix. Output: one of 5 topics.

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

## Run

Python 3.12, Apple M4 (MPS). The code also runs on CUDA and on a CPU.

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python src/split.py
.venv/bin/python src/train.py --model lstm --seed 1
.venv/bin/python src/train.py --model distilbert --seed 1
.venv/bin/python src/train.py --model distilbert-frozen --seed 1
```

The main comparison runs `lstm` and `distilbert` with seeds 1, 2 and 3.
`train.py` refuses to start until `data/test/test.csv` is on GitHub.

- `split.py` holds out 15% for validation with the same topic shares, seed 42.
  Training reviews that share at least 80% of their words with a validation
  review are removed. It stops if a test review has such a copy in either part.
- `train.py` keeps the epoch with the best validation macro-F1. Every run,
  including failed ones, is added to `results/experiments.csv`.
- The same seed gives identical results with `--device cpu`. On a GPU the loss can
  differ slightly because of rounding.
