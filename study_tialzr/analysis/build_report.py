"""Render the frozen dataset, phase references and measured predictions as an offline report."""
import csv
from collections import defaultdict
from html import escape
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
def read_csv(p):
    return list(csv.DictReader(p.open(encoding="utf-8-sig",newline=""))) if p.is_file() else []
def table(columns,rows):
    trs="".join("<tr>"+"".join("<td>"+escape(str(c))+"</td>" for c in row)+"</tr>" for row in rows)
    return '<div class="scroll"><table><thead><tr>'+"".join("<th>"+escape(c)+"</th>" for c in columns)+"</tr></thead><tbody>"+trs+"</tbody></table></div>"
def num(x,n=3):
    return "—" if x is None or x=="" else f"{float(x):.{n}f}".replace(".",",")
def link(url,title):
    return '<a href="'+escape(url,quote=True)+'">'+escape(title)+'</a>'
def paragraph(s):
    return "<p>"+s+"</p>"
def figure(filename,caption):
    path=root/"analysis/figures"/filename
    if path.is_file():
        return '<figure><img src="'+path.relative_to(root).as_posix()+'" alt="'+escape(caption,quote=True)+'"><figcaption>'+escape(caption)+'</figcaption></figure>'
    return ""

parts=['''<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ti–Al–Zr · GRACE-2L и DPA4-neo</title><style>
*{box-sizing:border-box}body{margin:0;color:#20333f;font:16px/1.55 system-ui,"Segoe UI",sans-serif;background:#fff}main{max-width:1220px;padding:30px 4.5vw 64px;margin:auto}
h1,h2,h3{line-height:1.2;margin:1.35em 0 .45em}h1{font-size:clamp(1.9rem,3.4vw,3.1rem);margin:.2em 0 .55em}h2{font-size:1.4rem;border-bottom:1px solid #d5e1e6;padding-bottom:.25em}h3{font-size:1.08rem}a{color:#125d7b}p{margin:.7em 0}.meta,small{color:#536d79}
th,td{border-bottom:1px solid #dce4e8;padding:.42em .65em;text-align:right}td:first-child,th:first-child{text-align:left}th{font-size:.88em;background:#edf3f6;vertical-align:bottom}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:.91em}.scroll{overflow-x:auto}code{font-size:.93em}.lead{border-left:4px solid #18738a;padding:.35em 1em;background:#f3f7f8}details{margin:1em 0}summary{cursor:pointer;font-weight:600}section{margin:1.5em 0}
figure{margin:1.5em 0}figure img{display:block;height:auto;max-width:100%}figcaption{font-size:.91em;color:#536d79}
@media print{main{padding:0}table,figure{break-inside:avoid}h2,h3{break-after:avoid}}</style></head><body><main>
<p class="meta">UMT · u3129 · серия от 1 декабря 2026</p><h1>Точность GRACE-2L и DPA4-neo для Ti–Al–Zr</h1>''']
interpret=root/"analysis/interpretation.html"
if interpret.exists():
    parts.append(interpret.read_text(encoding="utf-8"))
downloads=[
    ("Ti-Al-Zr-dataset.zip","DFT-датасет с разбиением"),
    ("analysis/remote_post/collected/Ti-Al-Zr-comparison.zip","Сводные таблицы и графики"),
    ("dpa4/collected/21035122/adapted.pt2","Дообученная DPA4-neo, проверенный .pt2"),
    ("grace/results/deployment/Ti-Al-Zr-GRACE-finetuned.tar.gz","Дообученная GRACE-2L, SavedModel и чекпойнт"),
]
parts.append(paragraph(" · ".join(link(path,title) for path,title in downloads if (root/path).is_file())))
validation_files=[
    ("grace/results/selection.json","Выбор GRACE"),
    ("dpa4/collected/21035122/results/selection.json","Выбор DPA4"),
    ("dpa4/collected/21035122/results/finetuned-acceptance.json","Проверка экспорта DPA4 по E, F и σ"),
    ("analysis/prediction_scores/paired_parents.csv","Парные изменения по родительским группам"),
]
parts.append(paragraph(" · ".join(link(path,title) for path,title in validation_files if (root/path).is_file())))
parts.append("<h2>Данные и границы проверки</h2>")
parts.append(paragraph("1771 пригодная DFT-геометрия происходит из 208 исходных каталогов. Тройные метки дают 21 каталог точечных дефектов и 95 геометрий с 0,46–11,72 ат.% Zr. Остальное покрытие составляют Ti, Al и Ti–Al. Прямых тройных меток для объёмных SQS, упругих деформаций или жидкостей на момент фиксации выборки не было. Внешний тест на упорядоченных тройных кристаллах измеряет перенос на другую структурную область."))
parts.append(table(["Часть","Кадры","Тройные кадры","Тройные исходные каталоги","Атомы Zr по кадрам*","Семейства"],[
["Обучение",332,18,9,92,"α-Ti, α₂-Ti₃Al, Al₃Ti, Al"],
["Выбор модели",91,21,6,22,"γ-TiAl"],
["Тест",91,6,6,43,"β-Ti, Al₂Ti"],
["Внешний тест Ti–Al",49,0,0,0,"24 жидкости, 8 α, 9 β, 8 γ"]]))
parts.append(paragraph("<small>* Сумма числа атомов Zr по кадрам, включая связанные шаги релаксации. Из одного исходного каталога выбран максимум из четырёх кадров. В обучении 92 атома Zr приходятся на 63 543 атомные позиции. Дополнительные данные из предыдущего проекта Ti–Al сохраняют прежнюю тестовую роль. Их DFT протокол использует ENCUT 550 эВ, ISMEAR 1 и SIGMA 0,1 эВ. В основном наборе это 520 эВ, 0 и 0,05 эВ.</small>"))
parts.append(paragraph(link("Ti-Al-Zr-dataset.zip","Скачать датасет и разбиение")+' · '+link("data/membership.csv","Происхождение 1771 кадра")+' · '+link("data/legacy_test_protocol.json","Проверка 49 внешних структур")))
parts.append(paragraph("В тройных обучающих конфигурациях доля Zr составляет 0,69–11,72 ат.%, на валидации γ-TiAl — 0,78–1,54 ат.%, в основном тесте — 0,46–11,54 ат.%. У двух упорядоченных тройных эталонов MP содержание Zr составляет 25 и 50 ат.%. Ошибка на них характеризует экстраполяцию как по химическому составу, так и по типу структуры."))
parts.append(paragraph("Энергии, силы и напряжения основной выборки получены в VASP. Для подготовки исходных геометрий использовался конвейер релаксаций с GRACE-2L-OMAT-large-ft-AM. Поэтому внутреннее сравнение моделей характеризует выборку, частично сформированную с помощью GRACE. Контрольная сумма исторических весов отсутствует в заголовках старых траекторий. "+link("../audit/status_2026-12-01/model_identity.json","Происхождение исходных геометрий")))
coverage_path=root.parent/"audit/status_2026-12-01/coverage_and_core.csv"
domain_names={"basic":"Базовые кристаллы","basic_displacement":"Смещения в кристаллах","basic_md":"Снимки MD кристаллов","defect":"Точечные дефекты","sqs_mod":"Объёмные SQS","sqs_md":"Снимки MD на основе SQS","liquid":"Жидкости","strain":"Деформации","planar_defect":"Планарные дефекты"}
if coverage_path.is_file():
    counts=defaultdict(lambda:[0,0,0,0,0,0])
    for r in read_csv(coverage_path):
        if r["TiAlZr_role"]=="outside":
            continue
        n=int(r["distinct_geometries"] or 0)
        ternary=all(int(r[e])>0 for e in ("Al","Ti","Zr"))
        c=counts[r["domain"]]
        c[0]+=1
        c[1]+=int(n>0)
        c[2]+=n
        if ternary:
            c[3]+=1
            c[4]+=int(n>0)
            c[5]+=n
    parts.append("<h3>Покрытие на момент фиксации обучающего набора</h3>")
    parts.append(table(["Домен","Все каталоги*","С метками","Геометрии","Тройные каталоги","Тройные с метками","Тройные геометрии"],[[domain_names[k],*counts[k]] for k in domain_names]))
    parts.append(paragraph("<small>* Каталоги чистых, бинарных и тройных структур в исходном проекте, совместимые с выбранной химией. В жидкостях все 32 пригодные структуры относятся к чистому Al. Среди 95 тройных геометрий — 46 замещений, 22 междоузельных, 21 комплекс дефектов, по три вакансии и антисайт-дефекта. Входные файлы уже подготовлены для 50 тройных объёмных SQS, 29 снимков MD на основе SQS, 63 жидких и четырёх деформированных тройных ячеек. </small>"+link("../audit/status_2026-12-01/coverage_and_core.csv","Каталоги и источники меток")))
priority_path=root/"data_status/DFT_priority_20261201.md"
if priority_path.is_file():
    parts.append(paragraph("Для следующей версии набора выделены четыре пары 128-атомных SQS с одинаковым расположением Ti, Al и Zr до и после деформации. Две пары относятся к α-Ti и две к β-Ti. Исходные составы содержат 6,25–15,625 ат.% Zr. Полученные по таким парам энергии и напряжения дадут четыре направленных отклика. Для полного упругого тензора каждой фазы требуются дополнительные моды и амплитуды обоих знаков. "+link(priority_path.relative_to(root).as_posix(),"Каталоги, составы и проверка пар")))
queue_receipt=root/"data_status/status_20261201_1959.json"
if queue_receipt.is_file():
    parts.append(paragraph("1 декабря в 19:59 все восемь выбранных CPU-заданий ещё ожидали запуска на u2626. Номера SQS — 21037058–21037061, их деформированных пар — 21037062–21037065. Диспетчер поддерживал штатный лимит 100. При повторной проверке 175 тройных каталогов новых пригодных геометрий не появилось. Завершившийся с ошибкой интерстициал Al₁₄Ti₁₀₄Zr₁₂ не дал электронной сходимости ни на одном из 13 полных ионных шагов. "+link(queue_receipt.relative_to(root).as_posix(),"Снимок очереди и проверка сходимости")))
scores=read_csv(root/"analysis/prediction_scores/scores.csv")
parts.append("<h2>Энергии, силы и напряжения на удержанных структурах</h2>")
parts.append(paragraph("Для выбора модели используется ошибка компонент сил на строго тройной части валидации с равным весом каждой родительской группы. В таблице RMSE объединяет декартовы компоненты атомов выбранной подвыборки. Зависимость ошибки энергии от элементных нулей показана двумя способами. Колонка OLS использует сдвиги Ti, Al и Zr, подобранные отдельно для каждого варианта исключительно на его обучающей части. Силы и напряжения от такого сдвига не зависят."))
sc_rows=[]
for r in scores:
    if r["group_type"]!="cohort" or (r["split"],r["group"]) not in {("test","strict_ternary"),("test","all"),("legacy","legacy_49"),("legacy_test","legacy_49")}:
        continue
    group="Ti–Al–Zr" if r["group"]=="strict_ternary" else ("Внешний Ti–Al" if r["group"]=="legacy_49" else "Основной тест")
    sc_rows.append([r["family"],r["model"],group,r["n_frames"],num(r["E_raw_MAE_meV_atom"],2),num(r["E_OLS_MAE_meV_atom"],2),num(r["F_RMSE_eV_A"],4),num(r["ZrF_RMSE_eV_A"],4),num(r["S_RMSE_GPa"],3)])
if sc_rows:
    parts.append(table(["Модель","Веса","Выборка","Кадры","E MAE, мэВ/ат.","E OLS MAE, мэВ/ат.","F RMSE, эВ/Å","F Zr RMSE, эВ/Å","σ RMSE, ГПа"],sc_rows))
parts.append(paragraph(link("analysis/prediction_scores/scores.csv","Все выборки и домены")+' · '+link("analysis/prediction_scores/frame_errors.csv","Покадровые ошибки")+' · '+link("analysis/prediction_scores/protocol.json","Метрики и сдвиги энергии")))
spec=json.loads((root/"references/benchmark.json").read_text(encoding="utf-8-sig"))
parts.append("<h2>Энергии образования, равновесный объём и упругость</h2>")
parts.append(paragraph("Для 17 кристаллов задан единый протокол. Ячейки и атомы релаксируются при нулевом внешнем напряжении. Тензор определяется центральными разностями напряжений при деформации ±0,5 и ±1% по шести модам со свободной релаксацией атомов. Упругая часть имеет 12 эталонов. Для K и G приводятся усреднения Фойгта–Ройсса–Хилла. Для сравнения энергий образования элементные структуры релаксируются каждым потенциалом."))
parts.append(paragraph("Для MP/PBE и базы OptB88vdW JARVIS элементные нули соответствуют fcc-Al, ω-Ti и hcp-Zr. Для низколегированных γ-ячеек из CASTEP/PBE используется hcp-Ti. Выбор полиморфа меняет энергию образования Ti-содержащих сплавов. Результаты сгруппированы по DFT-источнику. Возможное присутствие опубликованных прототипов в предобучении FM исключить нельзя."))
parts.append(paragraph("При сопоставлении с JARVIS расхождение включает разницу OptB88vdW и обучающего PBE. Для TiAlZr₂ в сравнение входят отдельные записи MP и JARVIS с собственными кристаллическими структурами и расчётными протоколами. Их энергии не объединяются в общий эталон для состава."))
parts.append(paragraph("В использованном срезе Materials Project даны энергии обеих тройных фаз. Доступные сопоставимые тензоры MP относятся к семи чистым и бинарным контрольным структурам. Тройная проверка компонент упругости опирается на пять записей JARVIS с собственными осями."))
ti_reference=next(p for p in spec["phases"] if p["id"]=="mp-46")
ti_rows=[]
for backend,family in [("grace","GRACE-2L"),("dpa4","DPA4-neo")]:
    for r in read_csv(root/"analysis"/backend/"properties_by_phase.csv"):
        if r["id"]=="mp-46" and r.get("Hf_eV_atom"):
            ti_rows.append([family,r["model"],num(1000*ti_reference["formation_eV_atom"],2),num(1000*float(r["Hf_eV_atom"]),2)])
if ti_rows:
    parts.append("<details><summary>Проверка элементного нуля Ti по двум полиморфам</summary>")
    parts.append(paragraph("Разность E(hcp-Ti) − E(ω-Ti) в архивном MP/PBE положительна. Исходная DPA4 воспроизводит её знак, после дообучения разность меняется с +1,56 до −33,20 мэВ/атом. Обе версии GRACE тоже дают отрицательное значение. Для сравнения энергий образования каждая модель использует полиморф соответствующего DFT-эталона."))
    parts.append(table(["Модель","Веса","MP/PBE, мэВ/атом","Расчёт, мэВ/атом"],ti_rows))
    parts.append("</details>")
for backend in ["grace","dpa4"]:
    folder=root/"analysis"/backend
    summary=read_csv(folder/"property_comparison.csv")
    if summary:
        parts.append("<h3>"+("GRACE-2L" if backend=="grace" else "DPA4-neo")+"</h3>")
        names={"Hf_error_meV_atom":"Энергия образования, мэВ/атом","V_error_pct":"Объём, %","C_RMSE_GPa":"Тензор C, ГПа","K_VRH_GPa_error":"K, ГПа","G_VRH_GPa_error":"G, ГПа"}
        rr=[[r["source"],names[r["metric"]],r["paired_n"],num(r["pre_mean_abs"],2),num(r["ft_mean_abs"],2),r["improved"]] for r in summary if r["cohort"]=="ternary"]
        parts.append(table(["Строго тройные фазы","Свойство","Пар","Pretrained","Fine-tuned","Улучшилось фаз"],rr))
        parts.append(paragraph(link("analysis/"+backend+"/properties_by_phase.csv","Прогнозы и отклонения для каждой фазы")))
        component_indices=[(1,1),(1,2),(1,3),(3,3),(4,4),(6,6)]
        phase_outputs=read_csv(folder/"properties_by_phase.csv")
        elastic_rows=[]
        for phase in spec["phases"]:
            if phase["role"]!="ternary" or not phase.get("Cij_GPa"):
                continue
            elastic_rows.append([phase["formula"],phase["id"],"DFT"]+[num(phase["Cij_GPa"][i-1][j-1],1) for i,j in component_indices])
            for record in phase_outputs:
                if record["id"]==phase["id"] and record.get("C_RMSE_GPa"):
                    elastic_rows.append([phase["formula"],phase["id"],record["model"]]+[num(record[f"C{i}{j}_GPa"],1) for i,j in component_indices])
        if elastic_rows:
            parts.append("<details><summary>Компоненты упругости тройных кристаллов, ГПа</summary>")
            parts.append(table(["Фаза","JARVIS","Метод"]+[f"C{i}{j}" for i,j in component_indices],elastic_rows))
            parts.append("</details>")
parts.append(paragraph("<small>Для энергии образования, объёма и модулей приведена средняя абсолютная ошибка. Для тензора C сначала берётся RMSE 21 верхнетреугольной компоненты в каждой фазе, затем среднее по фазам. Сравнение парное. В таблицу входят лишь результаты, прошедшие проверку релаксации у обоих вариантов. Для модулей требуется положительная определённость упругой матрицы.</small>"))
parts.append(figure("formation_errors.png","Знак показывает, завышает ли модель энергию образования относительно собственного эталона каждой фазы. Положительное отклонение означает более слабое связывание относительно чистых элементов."))
site_ids=("APS2016-gamma-Zr-on-Ti","APS2016-gamma-Zr-on-Al")
site_refs={p["id"]:p for p in spec["phases"] if p["id"] in site_ids}
if len(site_refs)==2:
    nsite=sum(site_refs[site_ids[0]]["composition"].values())
    site_dft=nsite*(site_refs[site_ids[1]]["formation_eV_atom"]-site_refs[site_ids[0]]["formation_eV_atom"])
    site_rows=[]
    for backend,family in [("grace","GRACE-2L"),("dpa4","DPA4-neo")]:
        values={(r["id"],r["model"]):float(r["Hf_eV_atom"]) for r in read_csv(root/"analysis"/backend/"properties_by_phase.csv") if r["id"] in site_ids and r.get("Hf_eV_atom")}
        for model in ("pretrained","finetuned"):
            if all((i,model) in values for i in site_ids):
                delta=nsite*(values[site_ids[1],model]-values[site_ids[0],model])
                site_rows.append([family,model,num(site_dft,4),num(delta,4),num(1000*(delta-site_dft),1)])
    if site_rows:
        parts.append("<h3>Энергия обмена для двух позиций Zr в γ-TiAl</h3>")
        parts.append(paragraph("В 16-атомных ячейках с одним Zr можно сравнить положения Zr на подрешётках Ti и Al с учётом разного состава. Уравновешенная по атомам реакция Ti₇Al₈Zr + Ti(hcp) → Ti₈Al₇Zr + Al(fcc) даёт разность энергий образования двух ячеек. Положительный знак означает, что переход Zr с позиции Ti на позицию Al при выбранных элементных резервуарах требует энергии. "+link("https://doi.org/10.7498/aps.65.046102","CASTEP/PBE, табл. 2")))
        parts.append(table(["Модель","Веса","DFT, эВ/замещение","Прогноз, эВ/замещение","Ошибка, мэВ/замещение"],site_rows))
parts.append("<h3>Сравнение с экспериментом для γ-TiAl с добавлением Zr</h3>")
parts.append(paragraph("Составы воспроизводят три экспериментальные точки, содержащие 4,8, 9,7 и 13,7 ат.% Zr. На состав взяты две химические декорации 256-атомной ячейки L1₀. В расчёте Zr занимает подрешётку Ti. Состояние модели при 0 K с фиксированными заселённостями сравнивается с дифракцией при комнатной температуре после 200 ч при 1100 °C и закалки. Для каждой ячейки a определяется из площади основания, c — из высоты между базальными плоскостями."))
gamma_result=root/"gamma_lattice/results/comparison.json"
if not gamma_result.is_file():
    gamma_result=root/"gamma_lattice/results/GRACE.json"
if gamma_result.is_file():
    g=json.loads(gamma_result.read_text(encoding="utf-8-sig"))
    rows=[];trend_rows=[]
    for m in g["models"]:
        for c in m["compositions"]:
            if not c["all_decorations_accepted"]:
                continue
            p=c["properties"]
            rows.append([m["model"],c["alloy"],num(c["composition_model_at_pct"]["Zr"],2),num(p["a_A"]["experiment"],4),num(p["a_A"]["mean"],4),num(p["c_A"]["experiment"],4),num(p["c_A"]["mean"],4),num(p["c_over_a"]["mean"],5)])
        for k,t in m.get("trends",{}).items():
            trend_rows.append([m["model"],k,num(t["measured_slope_per_at_pct_Zr"],6),num(t["model_slope_per_at_pct_Zr"],6),num(t["three_composition_MAE"],5)])
    parts.append(figure("gamma_lattice.png","Точки моделей показывают среднее по двум вариантам заселения ячейки, вертикальные отрезки — диапазон между ними. Экспериментальные точки нанесены при измеренном составе γ-фазы."))
    parts.append(table(["Модель","Сплав","Zr в ячейке, ат.%","a эксп., Å","a расч., Å","c эксп., Å","c расч., Å","c/a расч."],rows))
    if trend_rows:
        parts.append(table(["Модель","Величина","Наклон, эксперимент","Наклон, расчёт","MAE на трёх составах"],trend_rows))
    parts.append(paragraph("Наклоны a и c даны в Å на один атомный процент Zr, наклон c/a — на один атомный процент. В таблице представлены составы, для которых обе декорации прошли проверку. "+link(gamma_result.relative_to(root).as_posix(),"Результаты и разброс по декорациям")+' · '+link("https://doi.org/10.3390/cryst12091184","Измерения γ-фазы, таблица 4")))
parts.append("<details><summary>Исходные численные эталоны</summary>")
parts.append(table(["Фаза","Состав","Источник","ΔE, эВ/атом","V, Å³/атом","K, ГПа","G, ГПа"],
    [[p["id"],p["formula"],p["source"],num(p.get("formation_eV_atom"),4),num(p.get("volume_A3_atom"),3),num(p.get("K_VRH_GPa"),2),num(p.get("G_VRH_GPa"),2)] for p in spec["phases"]]))
parts.append("</details>"+paragraph(link("references/benchmark.json","Структуры, тензоры и гиперссылки по фазам")+' · '+link("references/sources.json","Версии и хеши источников")+' · '+link("properties/elastic_operator_check.json","Проверка оператора упругости на аналитической модели")))
parts.append(paragraph(link("https://docs.materialsproject.org/downloading-data/aws-opendata","Materials Project Open Data")+' · '+link("https://docs.materialsproject.org/methodology/materials-methodology/elasticity","Методика MP для упругости")+' · '+link("https://doi.org/10.6084/m9.figshare.6815699.v11","База JARVIS-DFT")+' · '+link("https://doi.org/10.7498/aps.65.046102","Zr в γ-TiAl, CASTEP/PBE")+' · '+link("https://doi.org/10.3390/cryst12091184","Экспериментальные параметры γ-фазы")))
parts.append("</main></body></html>")
(root/"report.html").write_text("\n".join(parts),encoding="utf-8")
