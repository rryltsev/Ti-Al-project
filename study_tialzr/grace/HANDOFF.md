# Ti–Al–Zr, GRACE-2L на u3129

Все вычисления запущены планировщиком Slurm UMT. Рабочий каталог — `/home1/u3129/tialzr-20261201/grace`. Входы, фиксированное разбиение, веса, скрипты и зависимости доступны с вычислительных узлов. Локальный ПК требуется только для получения результатов.

| Этап | Job ID | Результат в рабочем каталоге |
|---|---:|---|
| Проверка исходного чекпойнта против официального SavedModel | 21035121 | `probe-results.json` |
| Исходный GRACE, train и validation | 21035124 | `predictions/pretrained/` |
| Производные на 332 train-конфигурациях | 21035128 | `features/` |
| Три регуляризации выходного слоя | 21035137 | `training.json`, `models/ridge*/checkpoint.*` |
| Валидация трёх регуляризаций | 21035224 | `predictions/ridge*/validation.jsonl.gz` |
| Native Adam, слой I2 и readout, 332 обновления, затем validation | 21035228 | `encoder-training.json`, `predictions/encoder/validation.jsonl.gz` |
| Выбор по равновзвешенным группам тройных дефектов | 21035471 | `selection.json` |
| Test и legacy test обеих моделей | 21035492 | `predictions/{pretrained,finetuned}/{test,legacy_test}.jsonl.gz` |
| Train предсказания выбранного FT | 21035473 | `predictions/finetuned/train-*.jsonl.gz` |
| 17 эталонных фаз, исходная и FT | 21035220, 21035474 | `properties/{pretrained,finetuned}-*.json` |
| Шесть γ-ячеек, исходная и FT | 21035479, 21035480 | `gamma_results/*.json` |
| Экспорт выбранной FT и проверка E/F/stress | 21035478 | `deployment/verification.json`, `deployment/Ti-Al-Zr-GRACE-finetuned.tar.gz` |

В первом запуске Adam (21035225) не хватало обязательного поля `scheduler_params`. Исправленная задача 21035228 стартовала с исходного официального чекпойнта со сдвигами энергии, вычисленными только на train. При остановке необязательного encoder-кандидата до завершения validation селектор укажет причину его исключения. Комплект train/test читают раздельные задачи. Test загружен заранее для автономного исполнения. Доступ к нему в исполняющем графе идёт только после выбора по validation.

Из корня локальной рабочей папки результаты собираются командами

```powershell
python ../MLIP-research/scripts/cluster_ssh.py "sacct -X -j 21035137,21035224,21035228,21035471,21035492,21035473,21035474,21035480,21035478 --format=JobID,State,ExitCode,Elapsed -P"
python study_tialzr/grace/collect.py all
python study_tialzr/grace/fetch_model.py
```

Коллектор проверяет SHA-256 каждого переданного файла и сохраняет их в `study_tialzr/grace/results/`. Поле `best_finetuned` в `selection.json` указывает имя каталога validation-предсказаний FT. В обобщении ошибок используются полные аналитические силы и тензоры напряжений обученной модели. Обучение трёх ridge-кандидатов использует энергию и направленные производные для координат и деформаций. Выбранная native-модель и ASE SavedModel находятся в одном архиве. В `verification.json` достаточно проверить `status=accepted` и контрольные суммы. Скрипт получения архива также проверяет хеши файлов внутри.
