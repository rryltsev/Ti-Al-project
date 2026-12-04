# Ti–Al–Zr. Очередь DFT на двух A100

**Первый блок — Slurm `21043708`, учётная запись `u2626`, раздел `v100`.** На 4 декабря 2026, 09:29 по Екатеринбургу, блок ожидал две A100. Slurm прогнозировал старт 5 декабря в 02:39. Сверка с CPU ожидала запуска, принято 0 из 30 производственных конфигураций. Среди 17 пересечений с CPU три задания уже считались на Apollo, 14 ожидали. Первоначальный однокарточный запрос `21043666` отменён до старта, расход 0 GPU·ч. [Снимок Slurm и состояния расчётов](submission-status_20261204.json) · [Квитанция двухкарточного блока](submission.01.receipt.json)

## Проверка с другого компьютера

В локальном клоне `rryltsev/Ti-Al-project` обновите ветку `main` командой `git pull --ff-only`. Команды ниже запускаются из корня репозитория с настроенным SSH-доступом к `u2626`. Если на компьютере создан псевдоним `umt-u2626`, его можно использовать вместо полного адреса.

**PowerShell**

```powershell
Get-Content -Raw -LiteralPath 'study_tialzr/gpu_dft_20261204/monitor/status.py' | ssh u2626@umt.imm.uran.ru 'python3 -B -'
```

**Linux и macOS**

```sh
ssh u2626@umt.imm.uran.ru 'python3 -B -' < study_tialzr/gpu_dft_20261204/monitor/status.py
```

Команда читает состояние всех отправленных блоков и печатает JSON. В `blocks` видны номера заданий, статус очереди, прогноз старта и фактически выделенные устройства. В `control.qualification` появятся `passed` и расхождения с CPU по энергии, силам и напряжениям. `in_progress` показывает текущую конфигурацию, `accepted_production` — сколько расчётов прошло научную проверку, `cpu_jobs` — судьбу каждого исходного задания Apollo. [Код наблюдения](monitor/status.py)

## Как устроен блок

Рабочий каталог на UMT — `/misc/home6/u2626/tialzr-gpu-dft-20261204-02`. Каждая конфигурация занимает обе A100 одновременно. Сборка VASP 6.6.1 работает с двумя MPI-процессами по восемь CPU-потоков и 96 ГиБ памяти узла. В одном выделении структуры идут последовательно до 20 часов. При наличии оставшейся работы программа может запросить следующий блок с зависимостью `afterany`. Предел этой серии — пять блоков, до 200 GPU·ч. [Скрипт Slurm](block.sbatch) · [Программа обработки очереди](worker.py)

Первой считается контрольная α-SQS Ti₉₄Al₁₉Zr₁₅. Для допуска к производственным расчётам заданы пределы расхождения с принятым CPU-результатом в 1 мэВ/атом для энергии, 0,01 эВ/Å для компоненты силы и 0,10 ГПа для компоненты напряжения. После допуска GPU может забрать совпадающий SPE из очереди Apollo. Для этого программа сверяет входы, статус ожидающего задания и подтверждение отмены в Slurm. Уже начавшийся на CPU расчёт остаётся у CPU. [Эталон DFT](../recovery_holdouts/2026-12-03a/manifest.json) · [Передача с CPU на GPU](cpu_overlap.py)

В `block-<jobid>.log` на UMT записан ход блока, в `cases/<id>/state.json` — состояние конфигурации. `results.jsonl` перечисляет принятые производственные расчёты. В конце блока из принятых результатов формируется `exports/<хеш>/` с файлами EXTXYZ и журналом совпадений со старым набором. Для релаксации отбираются до четырёх кадров. [Проверка сходимости и меток](validate.py) · [Экспорт](export_labels.py)

## Порядок расчётов

В Slurm отправлен блочный скрипт. Таблица показывает его внутреннюю очередь и ID существующих заданий Apollo для совпадающих SPE. После контроля следуют 19 одноточечных расчётов и 11 релаксаций без дефектов, в том числе 18 обучающих, 2 валидационных, 8 тестовых и 2 внешних. [Обоснование выбора](selection_ru.md) · [Манифест входов и SHA-256](manifest.json)

| Порядок | Конфигурация | Метод | Выборка | Job ID на CPU | CPU на момент снимка |
|---:|---|---|---|---:|---|
| 1 | `cpu_gpu_control` | SPE | control | — | — |
| 2 | `cpu_alpha_Ti_Al26Ti83Zr19` | SPE | train | 21040904 | PENDING |
| 3 | `cpu_alpha_Ti_Al32Ti77Zr19` | SPE | train | 21040901 | PENDING |
| 4 | `liquid_redecorated_55_25_20` | SPE | train | — | — |
| 5 | `gamma_L10_Ti29Al32Zr3` | RELAX | train | — | — |
| 6 | `cpu_TiAlZr_equilibrium_1051` | SPE | train | 21040906 | PENDING |
| 7 | `cpu_alpha_Ti_Al6Ti114Zr8` | SPE | train | 21040166 | RUNNING |
| 8 | `cpu_TiAlZr_compressed_2301` | SPE | train | 21040907 | PENDING |
| 9 | `gamma_L10_Ti23Al32Zr9` | RELAX | train | — | — |
| 10 | `alpha2_D019_Ti43Al16Zr5` | RELAX | train | — | — |
| 11 | `liquid_redecorated_40_20_40` | SPE | train | — | — |
| 12 | `cpu_Ti7Al2Zr_equilibrium_3725` | SPE | train | 21040908 | PENDING |
| 13 | `cpu_Ti7Al2Zr_compressed_4090` | SPE | train | 21040909 | PENDING |
| 14 | `cpu_alpha_Ti_sqs_random_0.01_916` | SPE | train | 21040252 | RUNNING |
| 15 | `cpu_alpha_Ti_sqs_9046` | SPE | train | 21040905 | PENDING |
| 16 | `alpha2_D019_Ti38Al16Zr10` | RELAX | train | — | — |
| 17 | `alpha_hcp_Ti30Al8Zr16` | RELAX | train | — | — |
| 18 | `beta_bcc_Ti30Al8Zr16` | RELAX | train | — | — |
| 19 | `cpu_alpha_Ti_sqs_normal_-0.005_1302` | SPE | test | 21040211 | RUNNING |
| 20 | `cpu_beta_Ti_Al15Ti93Zr20` | SPE | test | 21040092 | PENDING |
| 21 | `cpu_beta_Ti_sqs_shear_0.02_1927` | SPE | test | 21040251 | PENDING |
| 22 | `cpu_beta_Ti_Al31Ti82Zr15` | SPE | test | 21040178 | PENDING |
| 23 | `cpu_beta_Ti_sqs_volume_1.04_1669` | SPE | test | 21040451 | PENDING |
| 24 | `cpu_alpha_Ti_Al19Ti97Zr12` | SPE | train | 21040902 | PENDING |
| 25 | `cpu_alpha_Ti_Al13Ti100Zr15` | SPE | validation | 21040903 | PENDING |
| 26 | `cpu_beta_Ti_Al30Ti72Zr26` | SPE | test | 21040910 | PENDING |
| 27 | `gamma_L10_Ti26Al32Zr6` | RELAX | validation | — | — |
| 28 | `alpha_hcp_Ti40Al8Zr6` | RELAX | test | — | — |
| 29 | `beta_bcc_Ti40Al8Zr6` | RELAX | test | — | — |
| 30 | `ordered_mp-1215242` | RELAX | external | — | — |
| 31 | `ordered_mp-1064892` | RELAX | external | — | — |
