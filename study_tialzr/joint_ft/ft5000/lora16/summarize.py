"""Gather the locked decision, test, and all hashes for the selected LoRA learning horizon."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
JOINT=HERE.parents[1]


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_bytes())


def fmt(value,digits=5):
    return f"{float(value):.{digits}f}".replace(".",",")


def report():
    v=HERE/"validation"
    t=HERE/"test"
    choice=load(v/"collected/selection.json")
    tested=load(t/"collected/receipt.json")
    chosen=choice["winner"]
    assert tested["winner"]==chosen
    val=read_csv(v/"scores/metrics.csv")
    val_all={int(r["model"].removeprefix("step")):r for r in val if r["dimension"]=="all"}
    test=read_csv(t/"scores/metrics.csv")
    result=next(r for r in test if r["dimension"]=="all")
    assert len(val_all)==11 and result["model"]==f"step{chosen['step']:04d}"
    prev=read_csv(JOINT/"lora16_air/scores/validation/metrics.csv")
    prev1000=next(r for r in prev if r["dimension"]=="all" and r["model"]=="lora16")
    prior=read_csv(JOINT/"lora16_air/scores/test/metrics.csv")
    controls={r["model"]:r for r in prior if r["dimension"]=="all"}
    lines=["# Длительность обучения LoRA16","",
        f"Минимальная валидационная RMSE сил по группам достигнута на шаге {chosen['step']} "
        f"и составила {fmt(chosen['F_group_RMSE_eV_A'])} эВ/Å. На шаге 5000 показатель составил "
        f"{fmt(val_all[5000]['F_group_RMSE_eV_A'])} эВ/Å, у исходной Air — {fmt(val_all[0]['F_group_RMSE_eV_A'])} эВ/Å. "
        "[Зафиксированный выбор](validation/collected/selection.json)","",
        "| Шаг | Валидация, RMSE по 11 группам | Валидация, RMSE по компонентам | Валидация, RMSE по атомам Zr |",
        "|---:|---:|---:|---:|"]
    for step,r in sorted(val_all.items()):
        cells=[str(step)]+[fmt(r[k]) for k in ("F_group_RMSE_eV_A","F_RMSE_eV_A","F_Zr_RMSE_eV_A")]
        lines.append("| "+" | ".join(cells)+" |")
    lines.extend(["","Все величины в эВ/Å. Валидационная панель содержит 51 кадр. "
        f"В отдельном 1000-шаговом запуске конечная ошибка по группам была {fmt(prev1000['F_group_RMSE_eV_A'])} эВ/Å. "
        f"На шаге 1000 растянутого до 5000 расписания она составила {fmt(val_all[1000]['F_group_RMSE_eV_A'])} эВ/Å. "
        "Оптимизатор в длинной серии запущен заново с исходных весов. [Все валидационные срезы](validation/scores/metrics.csv)","",
        "## Один тест после выбора","",
        "| Модель | Тест, RMSE по 24 группам | Тест, RMSE по компонентам | Тест, RMSE по атомам Zr |","|---|---:|---:|---:|"])
    for name,r in [("Исходная Air",controls["pretrained"]),("Полное дообучение, 1000",controls["full_finetuned"]),
                   ("LoRA16, предыдущее обучение 1000",controls["lora16"]),(f"Победитель длинной серии, шаг {chosen['step']}",result)]:
        lines.append("| "+" | ".join([name,*[fmt(r[k]) for k in ("F_group_RMSE_eV_A","F_RMSE_eV_A","F_Zr_RMSE_eV_A")]])+" |")
    lines.extend(["","Новая тестовая оценка проведена на 87 структурах однократно для заранее выбранного состояния. "
        "Три контрольных значения взяты из независимо сохранённой короткой серии. "
        "[Тестовые срезы](test/scores/metrics.csv) · [SHA-256 и файлы модели](winner.json)"])
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    artifacts=dict(selection=chosen,all_validation_scores=choice["candidates"],
        selection_sha256=load(v/"collected/receipt.json")["files"]["selection.json"],
        test_predictions_sha256=tested["files"]["test.jsonl"],test_metrics=result,
        final_training_job=load(HERE/"submission.json")["job"],validation_job=load(v/"collected/receipt.json")["job"],test_job=tested["job"])
    step=chosen["step"]
    if step:
        tag=f"{step:04d}"
        native=load(HERE/f"collected/milestones/{tag}/milestone.json")
        artifacts["model_files"]={f"collected/checkpoints/model.ckpt-{step}.pt":native["raw_sha256"],
            f"collected/milestones/{tag}/merged.pt":native["merged_sha256"],f"collected/milestones/{tag}/adapter.pt":native["adapter_sha256"],
            f"validation/collected/{tag}/adapted.pt2":chosen["model_sha256"]}
    else:
        artifacts["model_files"]={"../../dpa4_air/collected/pretrained.pt2":chosen["model_sha256"]}
    (HERE/"winner.json").write_text(json.dumps(artifacts,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
