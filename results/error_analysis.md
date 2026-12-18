# Error analysis

Errors of the fine-tuned DistilBERT on the test set. All 15 reviews below were
classified wrongly by all three seeds. The predicted column lists seeds 1, 2 and 3.

**Measured:** 17 of the 30 delivery complaints in the test set are about items that
were broken, spilled, wet or crushed on the way. DistilBERT finds 8% of them and 46%
of the other delivery complaints. Both figures are averages over three seeds. A keyword
search finds only 3 such reviews among the 96 delivery complaints in training.
These numbers come from `src/error_stats.py`.

The causes in the tables are explanations from reading the reviews. They were not
tested by separate experiments.

## Kazakh

| Id | Review | True | Predicted | Cause | Explanation |
|---|---|---|---|---|---|
| t070 | Өзі 6 шт оның 1 еуі сынып келдідұрыс оралмаған, енді орнын кім толтырады. | `delivery` | quality, quality, quality | Damage in transit | One glass arrived broken. Training has almost no such delivery reviews. |
| t164 | Қағаздың шеті мыжылып келді. | `delivery` | quality, quality, positive | Damage in transit | The paper edge is creased on arrival. The text never mentions a courier or a delay. |
| t086 | Иісі жақсы, бірақ мен алғансоң бағасы төмендеп кетті. | `price` | quality, quality, quality | Price in other words | The price dropped after the purchase. There is no word for “expensive”. |
| t169 | А4 бумаганы әкелді, бірақ ашылған. Ашып ішінен алған. Ішінде жартысы жоқ. | `wrong_item` | quality, quality, quality | Missing items | Half of the pack is missing. The model sees a defect, not an incomplete order. |
| t019 | Өте ыңғайсыз, табаны жұмсақ. | `quality` | positive, positive, positive | Misleading word | “Жұмсақ” (soft) is usually praise, here it explains why the shoes are uncomfortable. |

## Russian

| Id | Review | True | Predicted | Cause | Explanation |
|---|---|---|---|---|---|
| t110 | Портрет намок при доставке, материал потерял упругость стал болтаться, изображение без яркости. | `delivery` | quality, quality, quality | Damage in transit | The portrait got wet on the way, but most words describe the damaged material. |
| t106 | Не берите их, они и 3000 не стоят. | `price` | quality, quality, quality | Price in other words | “Не стоят 3000” names no defect, so the rules give `price`. The case is debatable: a person could also read it as a complaint about quality. |
| t125 | Шоколад вкусный, но очень дорого, поэтому 3 звезды. | `price` | positive, quality, quality | Praise, then complaint | “Вкусный, но очень дорого”: two seeds choose quality, one follows the praise. |
| t050 | Разочарована. Банки маленькие, совсем не 1000 мл. Вместо обещанных 119 наклеек для круп и специй пришло всего 56, и только для круп. Описание не … | `wrong_item` | quality, quality, quality | Differs from the description | Volume and number of stickers differ. Training examples are mostly about clothes: colour, size, style. |
| t034 | Все пришло в полном порядке, за такие деньги хорошая вещь. Брала то, что на диете нельзя — жареное и жирное. Запекаю все в аэрогриле, мясо … | `positive` | quality, quality, quality | Praise with a remark | A long positive review with one small remark about the heating. |

## Mixed

| Id | Review | True | Predicted | Cause | Explanation |
|---|---|---|---|---|---|
| t072 | Стакандардың сапасы өте жақсы қалың. Бірақ біреуі сынып келді сол үшін 3 звезды. | `delivery` | quality, quality, quality | Damage in transit | The quality is praised, one glass arrived broken. |
| t102 | Басқа бокал келген, үлкеніне заказ бергенмін, бірақ дәл соның кішкентайы келді. | `wrong_item` | quality, quality, quality | Differs from the order | A smaller glass was sent. The phrase “заказ бергенмін” mixes both languages. |
| t053 | Иісі жаман. 1 литр деп жазылған, на самом деле 0.5. Еще наклейка толық емес. | `wrong_item` | price, quality, quality | Differs from the description | 0.5 l instead of 1 l, but the review starts with a bad smell. |
| t083 | Кешіктіріп жеткізілді. Сапасы онша емес. Жеткізуіне бөлек 7000т сурады, хотя тегин жеткизу деп турган. | `price` | quality, delivery, delivery | Several complaints | Late delivery, quality and a delivery fee in one review. The boundary is hard for people too. |
| t042 | Китайский өтрк екені корнп тұр. | `wrong_item` | quality, quality, quality | Spelling | “Өтрк екені корнп тұр” drops the vowels, so the key word “өтірік” is not recognised. |
