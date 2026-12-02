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
