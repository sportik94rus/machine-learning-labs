# Лабораторные работы по машинному обучению

Ильин Кирилл Романович, группа ИВТиибд-33, УлГТУ. Вариант 10.
Проверяющий: Хайруллин Имиль Дамирович, старший преподаватель кафедры «Вычислительная техника».

| Работа | Содержание | Данные |
|---|---|---|
| [1](lab1) | Анализ таблиц pandas | Titanic |
| [2](lab2) | CSV, статистики и графики | y = x₂ / (1 + exp(−x₁)) |
| [3](lab3) | Линейная регрессия, полиномы, Ridge, Lasso | UCI YearPredictionMSD |
| [4](lab4) | Perceptron и MLPClassifier | UCI Image Segmentation |
| [5](lab5) | K-Means, Agglomerative, GMM | UCI HAR Using Smartphones |
| [6](lab6) | MobileNetV2 и дообучение в Keras | 10 Monkey Species |

Шесть оформленных Word-отчётов находятся в [reports](reports).
В results сохранены результаты выполненных экспериментов и графики. Теория, конспекты для защиты и отдельные пояснялки в репозиторий не включены.

## Окружение

Работы 1–5 проверялись на Python 3.14.7; версии библиотек записаны в results/environment.txt работ 4 и 5.
Для них из корня репозитория:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Перейдите в папку нужной работы перед запуском. Лабораторная 6 использует отдельное окружение с Keras и PyTorch; команды приведены ниже. Данные берутся из папки соответствующей работы, без абсолютных путей к компьютеру автора.

## Лабораторная 1

Открыть `lab1/Lab01.ipynb` в VS Code с Jupyter или JupyterLab, выбрать Python с установленными pandas, NumPy и Matplotlib, выполнить все ячейки сверху вниз. Для JupyterLab при необходимости: `python -m pip install jupyterlab`.
Файл `titanic_train.csv` включён. Авторство и лицензия учебного блокнота сохранены в последней ячейке.

## Лабораторная 2

```powershell
cd lab2
python p1_generate.py
python p2_graph_y_x1.py
python p2_graph_y_x2.py
python p3_stats.py
python p4_filter.py
python p5_graph3D.py
```

Программы с графиками открывают окна Matplotlib; закройте окно для завершения программы. Исходные 500 и отобранные 250 строк включены в CSV.

## Лабораторная 3

Большой исходный файл YearPredictionMSD (около 449 МБ без сжатия) и его кэш в Git не включены. Скачайте его из [UCI](https://archive.ics.uci.edu/dataset/203/yearpredictionmsd), распакуйте `YearPredictionMSD.txt` в `lab3`. Для удобства добавлен загрузчик из официального архива:

```powershell
cd lab3
python download_data.py
python p1_split.py
python p2_train_linear.py
python p3_test_linear.py
python p4_polynomial.py
python p5_ridge.py
python p5_lasso.py
```

Первое чтение создаёт локальный кэш. Полиномы и регуляризация используют 12 признаков, 3000 train и 5000 test строк, чтобы ограничить вычисления; полная линейная регрессия использует 90 признаков и все объекты. Разбиение собственное, случайное 80/20, seed=42. Это отличается от официального разбиения UCI.

## Лабораторная 4

```powershell
cd lab4
python -m pip install -r requirements.txt
python run_all.py
python check_lab.py
```

Данные включены. Проверено 16 конфигураций Perceptron и 36 MLP; выбор по validation. Итоговая test accuracy MLP — 90,71%, Perceptron — 84,48%.

## Лабораторная 5

```powershell
cd lab5
python -m pip install -r requirements.txt
python run_all.py
python check_lab.py
```

Необходимые 561 готовых признаков UCI HAR включены; сырые инерциальные сигналы не нужны. `p1_scaling.py` создаёт исключённый из Git `results/X_scaled.npy`. Для проверки сохранённых результатов без повторения кластеризации сначала выполните `python p1_scaling.py`, затем `python check_lab.py`.
Сравнены 20 конфигураций. При шести группах лучший ARI — 0,4599 у Agglomerative ward. ARI не является процентом точности; метки использовались для внешнего сравнения после fit, а не для обучения кластеров.

## Лабораторная 6

```powershell
cd lab6
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe p3_predict.py examples/sample_n6.jpg
```

Либо запустите `setup.bat`, затем `predict.bat`. Сохранённая модель `results/monkeys.keras` и подготовленные изображения включены: для распознавания повторное обучение и скачивание ImageNet не нужны.

```powershell
.venv\Scripts\python.exe run_all.py
.venv\Scripts\python.exe check_lab.py
```

Тест: 260/268 верных ответов, 97,01%. Обучение нового классификатора — 10 эпох, дообучение последних 30 слоёв кроме BatchNormalization — 8 эпох. Итоговый checkpoint выбран по validation loss. Из 1369 исходных изображений в split.csv оставлены 1267 после исключения 102 точных дублей.
В исходном запуске использованы Keras 3.15.1 и PyTorch 2.11.0+cu128; время около 76 с относится к GPU исходного компьютера. На CPU и другом оборудовании время и численные оценки могут отличаться. Модель выбирает только среди десяти видов и не обучена отвергать неизвестный вид или отсутствие обезьяны.

## Источники и права

- [Image Segmentation — UCI](https://archive.ics.uci.edu/dataset/50/image+segmentation).
- [HAR Using Smartphones — UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). Оригинальное описание и атрибуция сохранены в lab5/data/README.txt.
- [YearPredictionMSD — UCI](https://archive.ics.uci.edu/dataset/203/yearpredictionmsd).
- [10 Monkey Species — Kaggle, slothkong](https://www.kaggle.com/datasets/slothkong/10-monkey-species). Источник и преобразования указаны в lab6/data/source.txt и results/data_info.json. Фотографии и сторонние материалы сохраняют права исходных авторов.
- Учебный блокнот лабораторной 1: Yury Kashnitsky, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Не распространяйте его как собственный оригинальный материал.

Единая лицензия на все сторонние данные и учебный блокнот здесь не устанавливается. Отчёты описывают фактически выполненные эксперименты; сохранённые joblib/Keras-файлы следует загружать только из доверенного источника.
