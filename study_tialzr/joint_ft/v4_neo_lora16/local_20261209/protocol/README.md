# Локальный запуск DPA4-Neo для Ti–Al–Zr

**Задача.** Воспроизвести на одном CPU или одной NVIDIA GPU серию DPA4-Neo-OMat24 с LoRA rank 16 и α = 16. Использовать 1000 шагов, batch size 1, seed 20261207, исходный checkpoint и замороженное разбиение v4. Скрипты запускаются локально без Slurm, VASP и доступа к UMT. Пакет включает исходные веса `DPA4-Neo-OMat24-v20260805.pt` из архива проекта. Контрольная сумма SHA-256 находится в `SHA256SUMS`. [Происхождение датасета и отчёт по покрытию](https://github.com/rryltsev/Ti-Al-project/tree/fab89027a2329ba679ccfcd020320ee216b1f9bd/study_tialzr/analysis/v4_gpu_coverage)

## Данные

| Файл | Кадров | Полные метки E/F/σ |
|---|---:|---:|
| `data/train.extxyz` | 190 | 74 |
| `data/validation.extxyz` | 58 | 26 |
| `data/test.extxyz` | 102 | 23 |
| `data/external.extxyz` | 8 | 8 |

У 227 октябрьских кадров в v4 используются только силы. `data/membership.jsonl` хранит идентификаторы, группы, источники и маски. Энергия задана в эВ, силы в эВ/Å, напряжения в эВ/Å³ со знаком ASE. В DeepMD вириал равен `-V × σ`. В `archive/full_union/` лежит полное объединение из 708 геометрий, включая 350 дополнительных шагов, исключённых из обучения. `archive/trajectory_archive/` содержит полные траектории двух блоков и сведения о сходимости.

## Окружение

Используйте Linux x86-64 или Ubuntu в WSL2. В WSL2 разверните архив и рабочий каталог в Linux-файловой системе. Проверка файлов `verify` доступна также в Windows с Python 3.11+. Для расчёта нужен Python 3.13, C++ компилятор и версии из `requirements.txt`. Рабочая версия на UMT использовала GCC 15. Для GPU требуется совместимый с CUDA 13 драйвер. Оперативную и видеопамять конкретной машины проверяет пробный запуск `baseline`. [DeePMD 3.2.0](https://pypi.org/project/deepmd-kit/3.2.0/) · [PyTorch CUDA 13](https://download.pytorch.org/whl/cu130/torch/)

Создайте окружение в распакованном каталоге. Для CPU используйте индекс `cpu` и сборку `torch==2.11.0+cpu` вместо `cu130` в первой команде pip. [PyTorch CPU](https://download.pytorch.org/whl/cpu/torch/)

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.11.0+cu130'
python -m pip install -r requirements.txt
python run_local.py verify
```

## Команды запуска

```sh
python run_local.py doctor --device cuda --gpu 0
python run_local.py all --device cuda --gpu 0 --threads 8 --work runs/gpu
```

Для CPU выполните `python run_local.py all --device cpu --threads 8 --work runs/cpu`. Этапы `baseline`, `train`, `evaluate` и `properties` можно запускать отдельно с теми же параметрами и каталогом `--work`. Успешно завершённое обучение проверяется по контрольным суммам. При прерывании обучения скрипт сохраняет промежуточные чекпойнты. Для чистого перезапуска укажите новый `--work`.

Сценарий `all` начинает с проверки экспорта исходной Neo. Обе модели экспортируются в `.pt2` с `DP_TRITON_INFER=2` и проверяются по энергиям, силам и напряжениям на девяти геометриях, включая 144-атомный кадр, ячейку на 256 атомов, триклинную ячейку и периодический образ. На CPU экспорт исполняется через AOTInductor. Если экспорт или численная сверка дают ошибку, этап останавливается. Для GPU и CPU используйте отдельные каталоги. Таймаут экспорта можно изменить параметром `--freeze-minutes`.

## Что принять по итогам

- `training/training-summary.json`, `lcurve.out` и `adapted.pt` подтверждают обучение. `checkpoints/model.ckpt-1000.pt` содержит состояние оптимизатора.
- `selection/*-acceptance.json` подтверждают пригодность обоих экспортов. Допуски составляют 10⁻⁵ эВ/атом, 2×10⁻⁴ эВ/Å и 10⁻⁶ эВ/Å³. `selection/selection.json` фиксирует меньшую RMSE компонент сил с равным весом каждой из 13 групп validation. После фиксации обе модели оцениваются на test и external.
- `property_results/summary.json`, `property_comparison.csv` и `gamma_comparison.json` содержат результаты 17 релаксаций, 12 упругих тензоров и шести γ-ячеек для каждой модели. Для заключения проверяйте также число сошедшихся расчётов.

Локальная комплектность и хеши проверены. Численную приёмку экспорта и полный расчёт нужно выполнить на целевой Linux-машине.
