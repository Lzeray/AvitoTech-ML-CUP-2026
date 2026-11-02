# Исследование: как поднять NDCG с 0.379 до 0.41

## Краткий вывод

Главная гипотеза: ограничение текущего решения может быть не в архитектуре трансформера, а в том, как используется большой biased train относительно небольшого randomized набора.

В данных есть:
- 247 млн кандидатов из observational train;
- небольшой randomized validation/test;
- временной сдвиг;
- 35% unseen candidates в val и 46% в test;
- около 1.5–1.7 позитивов на feed.

Приоритетные направления:

| Приоритет | Направление | Ожидаемый прирост NDCG* |
|---|---|---:|
| 1 | AutoDebias / meta-learning на randomized data | +0.003–0.012 |
| 2 | KDCRec: feature/label distillation | +0.002–0.010 |
| 3 | Cold-start expert и искусственное скрытие item ID | +0.002–0.008 |
| 4 | Contrastive self-supervised pretraining | +0.002–0.006 |
| 5 | PRS: коррекция pairwise-сравнений некликов | +0.001–0.005 |
| 6 | Doubly robust learning | +0.001–0.005 |
| 7 | LambdaLoss / оптимизация NDCG | +0.001–0.004 |
| 8 | Domain adaptation / density ratio | +0.001–0.005 |

\* Это экспертные оценки потенциала для данной задачи, а не цифры из публикаций. Интервалы перекрываются, их нельзя складывать.

Важная оговорка: рандомизирована позиция показа, но не действие пользователя. Поэтому целевая величина — вероятность клика, усреднённая по случайной позиции, а не обязательно «истинная релевантность» объявления.

---

# 1. AutoDebias: использовать randomized data как meta-supervision

**Приоритет: максимальный.**

Источник: Chen et al., *AutoDebias: Learning to Debias for Recommendation*, SIGIR 2021.

- Статья: https://doi.org/10.1145/3404835.3462919
- PDF: https://jiawei-chen.github.io/paper/final-autodebias.pdf
- Репозиторий: https://github.com/donghande/autodebias

## Идея

Есть большой biased dataset \(D_T\) и маленький uniform dataset \(D_U\). Основная модель обучается на biased data, а randomized data используется для настройки того, как именно обучать основную модель.

Упрощённая bilevel-схема:

\[
\theta' = \theta - \eta \nabla_\theta L_T(\theta;\phi)
\]

\[
\phi \leftarrow \phi - \eta_\phi \nabla_\phi L_U(\theta')
\]

\(\phi\) управляет весами или коррекциями обучающих примеров.

В оригинальной работе рассматриваются:
1. Взвешивание обучающих примеров.
2. Импутация отсутствующих оценок.
3. Коррекция с учётом типа обратной связи.

## Почему подходит

У вас 247 млн biased-кандидатов и лишь 14.4k randomized feeds. При обычном смешивании randomized-сигнал может потеряться из-за масштаба train.

Meta-learning позволяет использовать randomized data не как конкурирующую выборку, а как сигнал о том, какие параметры обучения на biased data дают перенос на целевое распределение.

## Цифры из статьи

На Yahoo!R3 авторы сообщают NDCG@5:

| Метод | NDCG@5 |
|---|---:|
| MF biased | 0.550 |
| MF uniform | 0.449 |
| MF combined | 0.554 |
| IPS | 0.549 |
| DR | 0.552 |
| CausE | 0.551 |
| KD-Label | 0.645 |
| AutoDebias | 0.645 |

Авторы также сообщают об улучшении NDCG@5 на 11.2% относительно MF на Yahoo!R3. Цифры относятся к их протоколу и не переносятся напрямую на marketplace reranking.

## Самый дешёвый эксперимент

Не воспроизводить всю статью. Добавить компактную метамодель весов:

\[
w_i = \sigma(f_\phi(pos_i, category_i, item_i, history_i))
\]

Начать с небольшого числа факторов: позиция, категория, несколько характеристик кандидата. Отдельно попробовать веса позитивов и негативов.

Сравнить:
- обычный fine-tuning на randomized data;
- фиксированное смешивание biased/unbiased;
- обучаемые веса, настраиваемые по randomized folds.

Использовать существующую 5-fold инфраструктуру по пользователям.

**Ожидаемый прирост:** +0.003–0.012.  
**Уверенность:** средняя.  
**Риск:** переобучение метамодели на малом числе feeds.

---

# 2. KDCRec: distillation знаний из uniform data

**Приоритет: очень высокий.**

Источник: Liu et al., *KDCRec: Knowledge Distillation for Counterfactual Recommendation via Uniform Data*, IEEE TKDE 2023.

- Статья: https://dgliu.github.io/pubs/TKDE_2023_KDCRec.pdf
- Репозиторий: https://github.com/dgliu/TKDE_KDCRec

## Идея

KDCRec исследует четыре направления:
1. Label-based distillation.
2. Feature-based distillation.
3. Sample-based distillation.
4. Model structure-based distillation.

Для данной задачи особенно интересны feature distillation и label distillation.

### Feature distillation

Обучить teacher на randomized data и использовать его представления как сигнал для основной модели:

\[
L = L_{\text{rank}} +
\lambda \|z_{\text{student}}-z_{\text{teacher}}\|^2
\]

Необязательно выравнивать все hidden layers. Начать с user/item/history representations или отдельного projection head.

### Label distillation

Получить out-of-fold soft predictions teacher и использовать их как дополнительный target для student. Не считать эти вероятности истинными без проверки калибровки.

## Цифры из статьи

В эксперименте Product авторы использовали около:
- 29.3 млн biased-примеров;
- 20 751 uniform-пример;
- 1.57% позитивов в uniform;
- 373 522 test-примера.

В их эксперименте с neural network сообщались относительные улучшения NDCG:
- простое объединение: +42.71%;
- PFS: +57.79%;
- IFS: +78.89%.

Это относительные улучшения в их экспериментальном протоколе, не процентные пункты и не прогноз для данной задачи.

## Самый дешёвый эксперимент

1. Обучить небольшой teacher на randomized folds.
2. Получить OOF embeddings и predictions.
3. Заморозить teacher.
4. Добавить к текущей модели projection head и feature alignment loss.
5. Отдельно проверить soft-label distillation.

**Ожидаемый прирост:** +0.002–0.010.  
**Уверенность:** средняя.  
**Риск:** teacher на 14.4k feeds может плохо обобщать; in-fold teacher predictions дадут утечку/переобучение.

---

# 3. Cold-start expert

**Приоритет: высокий.**

В val 35% кандидатов не встречались в train, в test — 46%. Это достаточно большая доля, чтобы проверить отдельный путь для cold-start.

## Идея

Сделать два эксперта:

\[
s(x)=g(n_i)s_{\text{warm}}(x)+(1-g(n_i))s_{\text{cold}}(x)
\]

- warm expert использует item ID и все доступные признаки;
- cold expert не использует item ID, а использует item embedding, категорию, f1–f5 и user/history representations;
- gate зависит от числа появлений объявления и других доступных на момент feed статистик.

Дополнительно обучать warm-модель с искусственно скрытым item ID у части train-объявлений.

## Связанные решения соревнований

RecSys Challenge 2024:
- FeatureSalad: https://recsys.eb.dk/assets/pdf/papers/Alari.pdf
- BlackPearl, 2nd place: https://github.com/BlackPearl-Lab/RecSys-Challenge-2024-2nd-Solution

BlackPearl сообщали offline GAUC:
- DIN: 0.856;
- CatBoost Pair Rank: 0.860;
- CatBoost Query Loss: 0.866;
- ensemble: 0.8678.

Прирост ансамбля относительно лучшей одиночной модели — 0.0018 GAUC. Это не NDCG и не прямое подтверждение cold-expert, но полезный пример гибридизации моделей.

## Самый дешёвый эксперимент

Сделать три среза:
- warm;
- настоящий cold;
- artificial cold (ID скрыт при обучении/инференсе).

Проверить качество текущей модели на artificial cold, затем обучить небольшой ID-free expert и смешать его с текущей моделью.

**Ожидаемый прирост:** +0.002–0.008.  
**Уверенность:** средняя.  
**Риск:** текущий трансформер уже может достаточно хорошо использовать embedding и контентные признаки; отдельный эксперт может дублировать его.

---

# 4. Contrastive self-supervised pretraining

**Приоритет: высокий.**

Источник: Lu, Volkovs, *Robust User Engagement Modeling With Transformers and Self Supervision*, RecSys Challenge 2023.

PDF: https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf

## Идея

Использовать большой train для обучения устойчивых представлений, не полагаясь полностью на noisy supervised labels.

Авторы использовали:
1. Feature corruption.
2. Embedding perturbation.
3. Model perturbation / dropout views.

Для двух представлений одного объекта минимизировалась contrastive loss:

\[
L_{\text{con}}=
-\log
\frac{\exp(sim(z_i^1,z_i^2)/\tau)}
{\sum_j\exp(sim(z_i^1,z_j^2)/\tau)}
\]

Совместный objective:

\[
L=\alpha L_{\text{sup}}+(1-\alpha)L_{\text{con}}
\]

## Цифры из работы

В опубликованном эксперименте validation log loss:
- supervised: 0.3471;
- supervised + augmentation: 0.3448;
- joint supervised + contrastive: 0.3297.

Это примерно 5% относительного улучшения log loss против supervised baseline, не NDCG.

## Самый дешёвый эксперимент

1. Оставить текущую архитектуру.
2. Добавить небольшой projection head к представлению кандидата.
3. Создавать два augmentation views.
4. Положительной парой считать два представления одного кандидата в одном контексте.
5. Выполнить pretraining на большом train.
6. Fine-tune на supervised objective с randomized data.

Не считать разные объявления одной категории положительной парой без отдельного обоснования.

**Ожидаемый прирост:** +0.002–0.006.  
**Уверенность:** средняя.  
**Риск:** augmentation может удалить признаки, реально важные для клика.

---

# 5. PRS: коррекция pairwise-сравнений некликов

**Приоритет: средний–высокий.**

Источник: Wang et al., *Non-Clicks Mean Irrelevant? Propensity Ratio Scoring As a Correction*, WSDM 2021.

Страница Google Research:  
https://research.google/pubs/non-clicks-mean-irrelevant-propensity-ratio-scoring-as-a-correction/

## Идея

Обычный pairwise ranking трактует каждый неклик как негатив и создаёт сравнение:

\[
clicked\ item > nonclicked\ item
\]

Но отсутствие клика не означает нерелевантность: пользователь мог не заметить объект.

При примерно 2.2% позитивов в train на один позитив приходится около 44 кандидатов. Негативы сильно неоднородны.

PRS корректирует информативность позитивов и негативов, чтобы избегать лишних сравнений между потенциально релевантными объектами.

## Самый дешёвый эксперимент

На одинаковой модели и train-сэмплах сравнить:
1. Pairwise logistic.
2. Pairwise с IPS.
3. PRS.
4. PRS с clipping максимального веса.

Для propensity использовать отдельную click model с позицией; проверить чувствительность к её калибровке.

Это не то же самое, что просто исключать негативы ниже последнего клика.

**Ожидаемый прирост:** +0.001–0.005.  
**Уверенность:** средняя.  
**Риск:** ошибки propensity estimation; исходная работа использует иной механизм сбора кликов.

---

# 6. Doubly Robust Learning

**Приоритет: средний.**

Источник: Oosterhuis, *Doubly Robust Estimation for Correcting Position-Bias in Click Feedback for Unbiased Learning to Rank*, TOIS 2023.

Статья: https://harrieo.github.io/publication/2023-doubly-robust

Связанная работа:
Agarwal et al., *Addressing Trust Bias for Unbiased Learning-to-Rank*, WWW 2019:  
https://research.google/pubs/addressing-trust-bias-for-unbiased-learning-to-rank/

## Идея

Объединить:
- IPS: correction через вероятность наблюдения;
- Direct Method: модель предсказывает релевантность;
- residual correction: исправляет ошибки модели через propensity weighting.

Упрощённая интуиция:

\[
\hat R_{\text{DR}} =
\hat R_{\text{model}}+
\frac{O}{p(O)}(R-\hat R_{\text{model}})
\]

Это иллюстрация принципа, а не точная формула оригинального estimator.

Для вашей задачи click model должна учитывать не только examination, но и trust bias: вероятность клика на нерелевантный объект может зависеть от позиции.

## Применение

1. Обучить relevance model.
2. Отдельно обучить click model с позицией.
3. Сравнить обычный supervised training, IPS и DR.
4. Не восстанавливать неизвестные позиции val/test: целевой randomized metric уже усреднён по случайным позициям.

**Ожидаемый прирост:** +0.001–0.005.  
**Уверенность:** низкая–средняя.  
**Риск:** misspecification click model и propensity; DR не устраняет автоматически все selection biases.

---

# 7. LambdaLoss вместо ListMLE

**Приоритет: средний; дешёвый эксперимент.**

Источник: Wang et al., *The LambdaLoss Framework for Ranking Metric Optimization*, CIKM 2018.

Статья: https://research.google/pubs/the-lambdaloss-framework-for-ranking-metric-optimization/

## Идея

ListMLE оптимизирует вероятность правильной перестановки списка, но не оптимизирует непосредственно NDCG.

LambdaLoss / LambdaRank взвешивает pairwise gradients изменением метрики при перестановке пары:

\[
\lambda_{ij}\propto
\frac{|\Delta NDCG_{ij}|}
{1+\exp(s_i-s_j)}
\]

Это концентрирует обучение на ошибках, сильнее влияющих на NDCG.

## Что сравнить

- текущий ListMLE;
- LambdaLoss / LambdaRank;
- differentiable Soft NDCG.

Точно воспроизвести метрику соревнования: полный NDCG или NDCG@K, нормализацию по feed и tie-breaking. Не использовать другую реализацию метрики.

**Ожидаемый прирост:** +0.001–0.004.  
**Уверенность:** средняя–низкая.  
**Риск:** более прямая оптимизация NDCG может усилить переобучение на шумных кликах.

---

# 8. Domain adaptation через density ratio

**Приоритет: средний.**

## Идея

Оценить, насколько train отличается от randomized validation, обучив классификатор отличать:
- biased train;
- randomized validation.

Затем оценить density ratio:

\[
w(x)=\frac{p_{\text{val}}(x)}{p_{\text{train}}(x)}
\]

При одинаковых априорных вероятностях доменов:

\[
w(x)=\frac{P(D=val|x)}{P(D=train|x)}
\]

Если размеры доменных выборок отличаются, добавить поправку на prior odds.

Использовать веса для переобучения на train.

## Важные ограничения

- Не включать pos и target label в domain classifier.
- Использовать только признаки, доступные на момент feed.
- Clipping весов обязателен.
- Разделить randomized feeds на часть для адаптации и независимую часть для оценки.
- Следить, чтобы классификатор не просто запоминал item ID.

**Ожидаемый прирост:** +0.001–0.005.  
**Уверенность:** низкая–средняя.  
**Риск:** классификатор может выучить случайные различия между небольшими выборками; density ratio имеет высокую дисперсию.

---

# 9. Источники дополнительных сигналов

## 9.1. Раздельные пользовательские профили по типу и источнику события

История содержит event_type и event_source. Не сводить всю историю слишком рано к одному вектору.

Для каждой пары типа и источника:

\[
u_{t,s}=\operatorname{Pool}\{e_j:type_j=t,source_j=s\}
\]

Затем вычислять совместимость кандидата с каждым профилем и обучать объединение.

Поскольку в текущей модели уже есть похожие агрегаты, проверять не количество новых признаков, а сохранение раздельных представлений до cross-attention.

Оценка потенциала: +0.001–0.004; уверенность низкая.

## 9.2. Временная структура

Проверить:
- час суток и день недели;
- взаимодействие категории с временем feed;
- изменение распределений по дням train;
- динамику истории через порядковые позиции событий.

Не восстанавливать неизвестные временные метки истории и не использовать будущую статистику.

Оценка потенциала: +0.001–0.004; уверенность низкая–средняя.

## 9.3. Контекстная нормализация model scores

Отдельно проверить нормирование выходов моделей внутри feed, категории, user и item. Это не эквивалентно нормализации исходных признаков.

Не строить большой stacking layer: начать с rank и z-score преобразований OOF scores.

## 9.4. Lifecycle объявлений

RecSys Challenge 2024:
- FeatureSalad: https://recsys.eb.dk/assets/pdf/papers/Alari.pdf
- BlackPearl: https://github.com/BlackPearl-Lab/RecSys-Challenge-2024-2nd-Solution

Работы подчёркивают полезность временных характеристик и статистик жизненного цикла контента. В данной задаче такие статистики должны быть рассчитаны строго по данным, доступным до времени feed.

---

# 10. Разборы соревнований

## RecSys Challenge 2023 — Layer 6

Работа: https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf

Победители использовали Transformer и contrastive self-supervision. В опубликованном эксперименте validation log loss изменился с 0.3471 до 0.3297. Авторы также отмечали раннее переобучение supervised Transformer.

Практический вывод: исследовать objective и self-supervised обучение раньше, чем увеличивать модель.

## RecSys Challenge 2023 — Gabibboost

Работа: https://re.public.polimi.it/handle/11311/1259711

Интересны ансамбли boosting-моделей и correction for distribution shift. Для текущей задачи полезно проверять адаптацию отдельно для warm/cold сегментов, а не повторять общий stacking, который уже проверялся.

## RecSys Challenge 2024 — BlackPearl

Репозиторий: https://github.com/BlackPearl-Lab/RecSys-Challenge-2024-2nd-Solution

Offline GAUC:
- DIN: 0.856;
- CatBoost Pair Rank: 0.860;
- CatBoost Query Loss: 0.866;
- ensemble: 0.8678.

Прирост ensemble относительно лучшей одиночной модели: 0.0018 GAUC. Это другая метрика, поэтому цифры нельзя переносить на NDCG.

## RecSys Challenge 2024 — FeatureSalad

Статья: https://recsys.eb.dk/assets/pdf/papers/Alari.pdf

Интересны contextual normalization, lifecycle признаки и ensemble boosting-моделей с нейросетями. Полноценный stacking в текущей задаче уже проверялся и ухудшил результат, поэтому имеет смысл исследовать только конкретные нормализации OOF scores.

## SIGIR eCom Challenge 2021 — NVIDIA

Обзор: https://recommender-systems.com/news/2021/07/16/sigir-ecommerce-recsys-challenge-nvidia/

Архив: https://sigir-ecom.github.io/ecom2021/data-task.html

Использовались Transformer-XL, XLNet, autoregressive/autoencoding objectives и data augmentation. Практический перенос — self-supervised objectives, а не обязательное увеличение архитектуры.

---

# 11. Оценка верхнего предела NDCG

## Почему NDCG = 1 не является полезным потолком

Нужно различать:
1. Идеальную сортировку по уже реализованным бинарным меткам.
2. Сортировку по истинным вероятностям клика.

Даже модель, знающая истинные вероятности, не может устранить случайность пользовательских действий.

Пусть:

\[
p_i=P(y_i=1\mid x_i,feed)
\]

Тогда полезная оценка потолка — ожидаемый NDCG сортировки по \(p_i\), при случайной генерации бинарных меток.

## Monte Carlo процедура

1. Получить OOF predictions по user folds.
2. Откалибровать вероятности на отдельной части OOF.
3. Для каждого feed генерировать бинарные метки из вероятностей.
4. Учитывать, что feeds с нулём позитивов отфильтрованы.
5. Учитывать распределение количества позитивов на feed; независимые Bernoulli могут недооценивать зависимость между кликами.
6. Сортировать по \(p_i\) и считать NDCG.
7. Повторить 1000 раз.

Получится оценка:

\[
E[NDCG(y,\operatorname{sort}(p))]
\]

Это не строгая математическая верхняя граница: OOF-модель сама может быть недостаточно хорошей. Но это практичная оценка потолка при имеющихся признаках и выбранной модели вероятностей.

## Реалистичность цели 0.41

Цель амбициозная, но не заведомо невозможная.

От текущих 0.379 требуется +0.031, то есть около 8.2% относительно текущего результата. Одной сменой loss function такой прирост маловероятен.

Нужен либо сильный новый источник сигнала, либо существенное улучшение переноса с biased train на randomized distribution, либо оба фактора.

---

# 12. План экспериментов на месяц

| № | Эксперимент | Ориентировочное время | Потенциал |
|---|---|---:|---|
| 1 | LambdaLoss вместо ListMLE | 1–2 дня | Низкий–средний |
| 2 | Artificial cold-start + cold expert | 2–3 дня | Средний–высокий |
| 3 | PRS вместо обычного pairwise | 2–4 дня | Средний |
| 4 | Contrastive pretraining | 4–7 дней | Средний–высокий |
| 5 | KDCRec feature distillation | 4–7 дней | Высокий |
| 6 | AutoDebias meta-learning | 5–10 дней | Высокий |
| 7 | Domain adaptation | 2–4 дня | Средний |

Время ориентировочное и предполагает готовый training pipeline.

Для каждого эксперимента сохранять:
1. Средний NDCG.
2. Разброс по сидам.
3. Парную разницу на одинаковых feeds.
4. NDCG на warm/cold.
5. NDCG по количеству позитивов.
6. NDCG по длине списка.

При шуме около 0.002 оценивать парную разницу на одних и тех же feeds, а не только разницу средних. Маленькие улучшения могут быть статистически различимы при высокой корреляции предсказаний, но требуют аккуратного анализа.

---

# 13. Итоговый приоритет

Если есть месяц, я бы распределил усилия так:

1. **AutoDebias** — наиболее прямое соответствие постановке.
2. **KDCRec feature distillation** — использовать randomized data для устойчивых представлений.
3. **Cold-start expert** — проверить отдельно 46% unseen items в test.
4. **Contrastive self-supervision** — использовать большой train без полной зависимости от шумных меток.
5. **PRS** — исправить сомнительные pairwise-сравнения некликов.
6. **LambdaLoss** — дешёвый эксперимент, но не ожидать от него +0.031.
7. **Domain adaptation и DR** — перспективны, но требуют аккуратных предположений о механизме сбора данных.

## Ключевой диагностический эксперимент

Сравнить на одинаковых randomized folds:

| Модель | Обучение |
|---|---|
| A | Только biased train |
| B | Только randomized train |
| C | Простое объединение |
| D | AutoDebias |
| E | KDCRec feature distillation |

Если D/E заметно превосходят C, проблема действительно в способе использования biased data.

Если D/E не превосходят C, а B сопоставима с A, вероятно, ограничение связано с недостатком информации о предпочтениях и шумностью пользовательского действия, а не только с bias.

**Главная рекомендация:** прежде чем менять архитектуру, экспериментально измерить, сколько полезной информации 247 млн biased-примеров дают на randomized distribution и какие методы позволяют извлечь её без переноса позиционного смещения.

---

## Примечание о проверке источников

Приведённые выше результаты публикаций относятся к их собственным датасетам, метрикам и протоколам. Значения NDCG, GAUC и log loss между работами напрямую не сопоставимы. Прогнозы прироста для текущей задачи являются гипотезами для проверки, а не обещанными результатами.

Перед использованием сторонних реализаций необходимо отдельно проверить актуальные LICENSE-файлы репозиториев и лицензии зависимостей. Наличие открытого GitHub-репозитория само по себе не означает разрешение на бесплатное коммерческое использование.
