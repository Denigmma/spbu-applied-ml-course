# Прикладные задачи машинного обучения: домашние задания

Мурадян Денис Степанович, 4 курс бакалавриата ИИНД СПбГУ

## ДЗ 1. CUB-200-2011

Классификация 200 видов птиц на датасете [CUB-200-2011](https://www.kaggle.com/datasets/coolerextreme/cub-200-2011).

Обучены три архитектуры: ResNet-50, EfficientNet-B7 и EfficientNetV2-S. Для каждой проверены итеративная разморозка слоёв с адаптивным lr, итеративная аугментация и псевдолейблинг. Техники добавляются по очереди: baseline, unfreeze, augment, pseudo. Каждый режим обучен на трёх сидах, результаты усреднены.

[Решение](hw1_iterative_training/hw1_cub200.ipynb)

### Запуск ДЗ 1

Python 3.12

```bash
pip install -r requirements.txt
```

```bash
jupyter lab hw1_iterative_training/hw1_cub200.ipynb
```

Датасет скачивается внутри ноутбука через `kagglehub`. На Kaggle ноутбук берёт его из `/kaggle/input`, если он подключён как input.

## ДЗ 2. Агрегация асессорских оценок

Сгенерировать или найти датасет асессорских оценок, посчитать по нему разные статистики и описать, почему они похожи на реальные данные. Применить Majority Vote, Weighted Majority Vote и Dawid-Skene. Замерить качество и сделать выводы.

В Toloka Relevance 5 асессоры оценивали релевантность документа запросу по шкале от 1 до 5. Сравнил три метода на 23 702 тестовых заданиях. Для документов с двумя допустимыми оценками засчитывал попадание в любую из них. Отдельно разобрал, чем контроль отличается от остальных заданий, какие градации путают асессоры и на каких классах ошибается каждый метод.

[Ноутбук ДЗ 2 с результатами](hw2_crowd_label_aggregation/hw2_toloka.ipynb) · [Датасет на Kaggle](https://www.kaggle.com/datasets/edsukhodolskaya/toloka-aggregation-relevance-5)

### Запуск ДЗ 2

На Kaggle импортируйте ноутбук, подключите датасет **Toloka Aggregation Relevance 5** через **Add Input** и запустите все ячейки по порядку. Достаточно CPU. Таблицы и графики последнего прогона также доступны в ноутбуке на GitHub.

Для запуска в Jupyter из корня репозитория понадобится Python 3.12. При первом запуске с доступом в интернет ноутбук скачает данные через `kagglehub`.

```bash
python -m pip install -r hw2_crowd_label_aggregation/requirements.txt
jupyter lab hw2_crowd_label_aggregation/hw2_toloka.ipynb
```

Чтобы повторить расчёт из командной строки и сохранить выводы в отдельном файле:

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --output hw2_check.ipynb hw2_crowd_label_aggregation/hw2_toloka.ipynb
```

## ДЗ 3. Квантизация векторов

Взять набор случайных векторов, набор эмбеддингов слов или текстов с выраженными кластерами и искусственный набор из случайных центров с добавленным шумом. Применить к каждому набору Product, Additive и Tree, посчитать ошибку представления и сделать выводы.

Для текстов взял запросы CLINC150 и получил эмбеддинги с помощью all-MiniLM-L6-v2. Для Tree сравнил дерево кластеров и дерево связанных словарей. Каждый метод обучен при 3, 6 и 9 битах на вектор с тремя разными инициализациями. В ноутбуке сохранены ошибки на отложенных данных, объёмы словарей и примеры того, как сжатие влияет на распознавание намерения запроса.

[Ноутбук ДЗ 3 с результатами](hw3_vector_quantization/hw3_quantization.ipynb)

### Запуск ДЗ 3

На Kaggle импортируйте ноутбук, через **Add Input** подключите оба источника и выберите **Run All**. Достаточно CPU. Полный прогон занял около шести минут. [Запросы CLINC150](https://www.kaggle.com/datasets/hongtrung/clinc150-dataset) · [Веса all-MiniLM-L6-v2](https://www.kaggle.com/datasets/thomasgamet/st-all-minilm-l6-v2-aimo)

Для запуска в Jupyter используйте Python 3.13 и выполните команды из корня репозитория в виртуальном окружении. При первом запуске понадобится доступ в интернет для скачивания корпуса и весов через `kagglehub`.

```bash
python -m pip install -r hw3_vector_quantization/requirements.txt
jupyter lab hw3_vector_quantization/hw3_quantization.ipynb
```

Проверочный запуск из командной строки сохраняет результат в отдельный ноутбук.

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --output hw3_check.ipynb hw3_vector_quantization/hw3_quantization.ipynb
```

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
