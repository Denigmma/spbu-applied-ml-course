# Прикладные задачи машинного обучения: домашние задания

Мурадян Денис Степанович, 4 курс бакалавриата ИИНД СПбГУ

## ДЗ 1. CUB-200-2011

Классификация 200 видов птиц. Сравнить три архитектуры и проверить, как на качество влияют итеративная разморозка, аугментация и псевдолейблинг.

[Ноутбук ДЗ 1](https://github.com/Denigmma/spbu-applied-ml-course/blob/7b82875f2c100eb5d358fc8e30d819ccf2170d98/hw1_iterative_training/hw1_cub200.ipynb) · [PR с решением](https://github.com/Denigmma/spbu-applied-ml-course/pull/1)

## ДЗ 2. Агрегация асессорских оценок

Сгенерировать или найти датасет асессорских оценок, посчитать по нему разные статистики и описать, почему они похожи на реальные данные. Применить Majority Vote, Weighted Majority Vote и Dawid-Skene. Замерить качество и сделать выводы.

[Ноутбук ДЗ 2](https://github.com/Denigmma/spbu-applied-ml-course/blob/36cc7ac0eb59c4934eff9300b1d1d261a85884b5/hw2_crowd_label_aggregation/hw2_toloka.ipynb) · [PR с решением](https://github.com/Denigmma/spbu-applied-ml-course/pull/2)

## ДЗ 3. Квантизация векторов

Взять набор случайных векторов, набор эмбеддингов слов или текстов с выраженными кластерами и искусственный набор из случайных центров с добавленным шумом. Применить к каждому набору Product, Additive и Tree, посчитать ошибку представления и сделать выводы.

[Ноутбук ДЗ 3](https://github.com/Denigmma/spbu-applied-ml-course/blob/510c2ddf50b4bc67aa15f8c403151e49d529bcdb/hw3_vector_quantization/hw3_quantization.ipynb) · [PR с решением](https://github.com/Denigmma/spbu-applied-ml-course/pull/3)

## ДЗ 4. Разметка отзывов с помощью LLM

Выбрать задачу разметки данных с помощью LLM. На небольшом бенчмарке с ручной разметкой сравнить русский и английский промпты, обвязки для экономии токенов, разные модели и автоподбор промпта с GEPA. Проверить влияние времени запуска. Для каждого варианта оценить качество, время и расход токенов, сравнить стоимость и сделать выводы.

Для каждого отзыва из RuReviews определял основную причину жалобы покупателя. Сравнил шесть моделей на 100 отзывах. Первичные метки получил с помощью Terra, все тестовые метки проверил вручную. Дополнительно сравнил размеры батча, форматы ответа и два способа отбора отзывов для разметки.

[Ноутбук ДЗ 4 с результатами](hw4_llm_annotation/hw4_llm_annotation.ipynb) · [Данные и код экспериментов](hw4_llm_annotation/data/README.md)

## Запуск ДЗ 4

Проверено на Python 3.12. Из корня репозитория в виртуальном окружении выполните

```bash
python -m pip install -r hw4_llm_annotation/data/requirements.txt
jupyter lab hw4_llm_annotation/hw4_llm_annotation.ipynb
```

В Jupyter выберите Run All. Все ответы моделей сохранены в репозитории. Для пересчёта метрик и графиков достаточно CPU, ключ OpenRouter и доступ к Kaggle не нужны.

Проверочный запуск из терминала сохраняет результат в отдельный файл.

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=300 --output hw4_check.ipynb hw4_llm_annotation/hw4_llm_annotation.ipynb
```

Для повторной отправки платных запросов к моделям есть отдельная [инструкция](hw4_llm_annotation/data/README.md#повтор-запросов-к-моделям).
