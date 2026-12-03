#!/bin/bash -l

# =============================================================================
# DFT BATCHER - ФЕНИКС
# =============================================================================
# Самовосстанавливающийся батчер для DFT расчетов
# Поддерживает пул задач, проверяет статусы через SLURM, пишет .status файлы
# =============================================================================

#SBATCH --job-name=dft_batcher_fast
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:25:00
#SBATCH --mem=4G
#SBATCH --partition=debug
#SBATCH --output=logs/batcher_fast/slurm_out/dft_batcher_fast_%j.out
#SBATCH --error=logs/batcher_fast/slurm_out/dft_batcher_fast_%j.err

# =============================================================================
# КОНФИГУРАЦИЯ
# =============================================================================

BASE_DIR=$(pwd)                                    # Директория запуска
DFT_CALC_DIR="${BASE_DIR}/dft_pipline_stage/dft_calculations_fast"
LOG_DIR="${BASE_DIR}/logs"                         # Логи батчера
BATCHER_LOG="${LOG_DIR}/batcher_fast/dft_batcher_fast.log"   # Файл лога

MAX_JOBS=100                                        # Максимум задач в очереди
SLEEP_INTERVAL=120                                  # Интервал проверки в секундах
RESTART_BEFORE_SEC=300                             # За 5 минут до конца рестарт
TOTAL_SECONDS=$(((1*60 + 25) * 60))                # 1 час 25 минут в секундах

# Единая лесенка параметров для всех структур
# Формат: KPAR:NCORE:NTASKS:MEM
PARAMS_STEPS=(
    "1:2:16:4"
    "1:2:16:5"
    "1:2:16:6"
    "1:4:16:6"
    "1:8:16:6"
    "1:2:16:8"
    "1:4:16:8"
    "1:8:16:8"
)

# Создаем директории
mkdir -p "${LOG_DIR}/batcher_fast"
mkdir -p "${LOG_DIR}/batcher_fast/slurm_out"

# =============================================================================
# ФУНКЦИЯ: Логирование
# =============================================================================
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "${BATCHER_LOG}"
}

# =============================================================================
# ФУНКЦИЯ: Определить режим расчета по run_vasp.sh
# Возвращает: GPU или CPU
# =============================================================================
get_run_mode() {
    local folder=$1
    local runvasp="${folder}/run_vasp.sh"

    if grep -Eq '^[[:space:]]*#SBATCH[[:space:]]+--gres([=[:space:]])gpu([:[:space:]]|$)' "${runvasp}"; then
        echo "GPU"
    else
        echo "CPU"
    fi
}

# =============================================================================
# ФУНКЦИЯ: Получить текущие параметры из INCAR и run_vasp.sh
# Возвращает: KPAR NCORE NTASKS MEM_PER_CORE
# =============================================================================
get_current_params() {
    local folder=$1
    local incar="${folder}/INCAR"
    local runvasp="${folder}/run_vasp.sh"
    
    local kpar=""
    local ncore=""
    local ntasks=""
    local mem=""
    
    # Читаем KPAR из INCAR
    if [ -f "${incar}" ]; then
        kpar=$(sed -n 's/^KPAR\s*=\s*\([0-9]\+\)/\1/p' "${incar}" | head -1)
        ncore=$(sed -n 's/^NCORE\s*=\s*\([0-9]\+\)/\1/p' "${incar}" | head -1)
    fi
    
    # Читаем ntasks из run_vasp.sh
    if [ -f "${runvasp}" ]; then
        # Ищем #SBATCH -n N
        ntasks=$(sed -n 's/^#SBATCH\s+-n\s\+\([0-9]\+\)/\1/p' "${runvasp}" | head -1)
        if [ -z "${ntasks}" ]; then
            ntasks=$(sed -n 's/^#SBATCH\s+--ntasks=\([0-9]\+\)/\1/p' "${runvasp}" | head -1)
        fi
        if [ -z "${ntasks}" ]; then
            ntasks=$(sed -n 's/.*srun\s\+--ntasks=\([0-9]\+\).*/\1/p' "${runvasp}" | head -1)
        fi
        
        # Читаем mem из run_vasp.sh (простой способ)
        mem=$(grep "^#SBATCH --mem-per-cpu" "${runvasp}" 2>/dev/null | head -1 | grep -o '[0-9]\+' | head -1)
        if [ -z "${mem}" ]; then
            mem=$(grep "srun.*--mem-per-cpu" "${runvasp}" 2>/dev/null | head -1 | grep -o '[0-9]\+' | head -1)
        fi
    fi
    
    echo "${kpar:-0} ${ncore:-0} ${ntasks:-0} ${mem:-0}"
}

# =============================================================================
# ФУНКЦИЯ: Определить следующие параметры при OOM
# Возвращает: KPAR:NCORE:NTASKS:MEM или "FAILED"
# =============================================================================
get_next_params() {
    local current_kpar=$1
    local current_ncore=$2
    local current_ntasks=$3
    local current_mem=$4
    
    local current_str="${current_kpar}:${current_ncore}:${current_ntasks}:${current_mem}"
    
    for i in "${!PARAMS_STEPS[@]}"; do
        if [ "${PARAMS_STEPS[$i]}" == "${current_str}" ]; then
            if [ $((i+1)) -lt ${#PARAMS_STEPS[@]} ]; then
                echo "${PARAMS_STEPS[$((i+1))]}"
            else
                echo "FAILED"
            fi
            return
        fi
    done
    
    # Если текущие параметры не найдены в лесенке (например первый запуск)
    # возвращаем первый шаг
    echo "${PARAMS_STEPS[0]}"
}

# =============================================================================
# ФУНКЦИЯ: Обновить INCAR (NCORE и KPAR)
# =============================================================================
update_incar() {
    local folder=$1
    local new_kpar=$2
    local new_ncore=$3
    local incar="${folder}/INCAR"
    
    if [ ! -f "${incar}" ]; then
        log "    [ERROR] INCAR not found in ${folder}"
        return 1
    fi
    
    # Обновляем KPAR
    if grep -q "^KPAR" "${incar}"; then
        sed -i -E "s/^KPAR\s*=\s*[0-9]+/KPAR = ${new_kpar}/" "${incar}"
    else
        echo "KPAR = ${new_kpar}" >> "${incar}"
    fi
    
    # Обновляем NCORE
    if grep -q "^NCORE" "${incar}"; then
        sed -i -E "s/^NCORE\s*=\s*[0-9]+/NCORE = ${new_ncore}/" "${incar}"
    else
        echo "NCORE = ${new_ncore}" >> "${incar}"
    fi
    
    log "    📝 Updated INCAR: KPAR=${new_kpar}, NCORE=${new_ncore}"
    return 0
}

# =============================================================================
# ФУНКЦИЯ: Обновить run_vasp.sh (ntasks и mem-per-cpu)
# =============================================================================
update_run_vasp() {
    local folder=$1
    local new_ntasks=$2
    local new_mem=$3
    local runvasp="${folder}/run_vasp.sh"
    
    if [ ! -f "${runvasp}" ]; then
        log "    [ERROR] run_vasp.sh not found in ${folder}"
        return 1
    fi
    
    # Обновляем #SBATCH -n
    if grep -q "^#SBATCH -n" "${runvasp}"; then
        sed -i -E "s/^#SBATCH -n [0-9]+/#SBATCH -n ${new_ntasks}/" "${runvasp}"
    elif grep -q "^#SBATCH --ntasks" "${runvasp}"; then
        sed -i -E "s/^#SBATCH --ntasks=[0-9]+/#SBATCH --ntasks=${new_ntasks}/" "${runvasp}"
    else
        sed -i "1i#SBATCH -n ${new_ntasks}" "${runvasp}"
    fi
    
    # Обновляем #SBATCH --mem-per-cpu
    if grep -q "^#SBATCH --mem-per-cpu" "${runvasp}"; then
        sed -i -E "s/^#SBATCH --mem-per-cpu=[0-9]+g/#SBATCH --mem-per-cpu=${new_mem}g/" "${runvasp}"
    else
        sed -i "1i#SBATCH --mem-per-cpu=${new_mem}g" "${runvasp}"
    fi
    
    # Обновляем srun строку    
    if grep -q "srun.*--ntasks" "${runvasp}"; then        
        sed -i -E "s/srun --ntasks=[0-9]+ --cpus-per-task=1 --mem-per-cpu=[0-9]+G/srun --ntasks=${new_ntasks} --cpus-per-task=1 --mem-per-cpu=${new_mem}G/" "${runvasp}"
    fi
    
    log "    📝 Updated run_vasp.sh: ntasks=${new_ntasks}, mem-per-cpu=${new_mem}G"
    return 0
}

# =============================================================================
# ФУНКЦИЯ: Проверить OOM/TimeLimit и перезапустить с новыми параметрами
# Возвращает: 0 если обработано (OOM/TimeLimit), 1 если ничего не делали
# =============================================================================
check_oom_and_retry() {
    local folder=$1
    local job_id=$2
    local rel_path="${folder#${DFT_CALC_DIR}/}"
    
    local slurm_log="${folder}/slurm-${job_id}.out"
    if [ ! -f "${slurm_log}" ]; then
        slurm_log="${LOG_DIR}/slurm_out/slurm-${job_id}.out"
    fi
    
    if [ ! -f "${slurm_log}" ]; then
        return 1
    fi
    
    # Проверка TIME LIMIT (приоритет выше)
    if grep -q "DUE TO TIME LIMIT" "${slurm_log}"; then
        log "  ⏰ TIME LIMIT: ${rel_path} (job ${job_id}) - partial completion"
        echo "PARTIAL" > "${folder}/.status"
        return 0
    fi
    
    # Проверка OOM
    if ! grep -qi "oom_kill\|out of memory" "${slurm_log}"; then
        return 1
    fi
    
    log "  🔴 OOM DETECTED: ${rel_path} (job ${job_id})"

    # Определяем режим расчета
    run_mode=$(get_run_mode "${folder}")

    # GPU OOM: без повторного запуска и изменения файлов
    if [ "${run_mode}" == "GPU" ]; then
        log "  ❌ GPU OOM: ${rel_path} (job ${job_id}) - no retry, marking as FAILED"
        echo "FAILED" > "${folder}/.status"
        return 0
    fi
    
    # Получаем текущие параметры
    read -r cur_kpar cur_ncore cur_ntasks cur_mem <<< $(get_current_params "${folder}")
    
    # Получаем следующие параметры (без nkpts)
    local next_params=$(get_next_params "${cur_kpar}" "${cur_ncore}" "${cur_ntasks}" "${cur_mem}")
    
    log "    [DEBUG] Current params: ${cur_kpar}:${cur_ncore}:${cur_ntasks}:${cur_mem}"
    
    if [ "${next_params}" == "FAILED" ]; then
        log "  ❌ No more retry options for ${rel_path}, marking as FAILED"
        echo "FAILED" > "${folder}/.status"
        return 0
    fi
    
    IFS=':' read -r new_kpar new_ncore new_ntasks new_mem <<< "${next_params}"
    
    log "  🔄 RETRY: ${rel_path} with KPAR=${new_kpar}, NCORE=${new_ncore}, ntasks=${new_ntasks}, mem=${new_mem}G"
    
    if [ -z "${new_kpar}" ] || [ -z "${new_ncore}" ] || [ -z "${new_ntasks}" ] || [ -z "${new_mem}" ]; then
        log "  [ERROR] Failed to parse next_params: '${next_params}'"
        echo "FAILED" > "${folder}/.status"
        return 0
    fi
    
    clean_vasp_files "${folder}"
    update_incar "${folder}" "${new_kpar}" "${new_ncore}"
    update_run_vasp "${folder}" "${new_ntasks}" "${new_mem}"
    echo "RETRY" > "${folder}/.status"
    
    return 0
}

# =============================================================================
# ФУНКЦИЯ: Очистить файлы VASP перед перезапуском
# =============================================================================
clean_vasp_files() {
    local folder=$1
    
    log "    🧹 Cleaning VASP files in ${folder}"
    
    # Список файлов для удаления
    local files_to_clean=(
        "CHG"        
        #"CONTCAR"
        "OSZICAR"
        "OUTCAR"
        "WAVECAR"
        #"CHGCAR"
        "DOSCAR"
        "EIGENVAL"
        "XDATCAR"
        "PROCAR"
        "PCDAT"
        "REPORT"
        "IBZKPT"
        "vasprun.xml"
    )
    
    for file in "${files_to_clean[@]}"; do
        if [ -f "${folder}/${file}" ]; then
            rm -f "${folder}/${file}"
            log "      Removed: ${file}"
        fi
    done
    
    # Удаляем старые SLURM логи (опционально)
    if [ -f "${folder}/slurm-${job_id}.out" ]; then
        rm -f "${folder}/slurm-${job_id}.out"
    fi
    
    log "    🧹 Cleanup complete"
}

# =============================================================================
# ФУНКЦИЯ: Получить статусы задач из SLURM в виде ассоциативного массива
# Возвращает строки вида "job_id:STATUS"
# =============================================================================
#get_slurm_status() {
#    squeue -u ${USER} -h -o "%i %T" --partition=apollo 2>/dev/null
#}

get_slurm_status() {
    squeue -u "${USER}" -h -o "%i %T" -p apollo,v100 2>/dev/null
}

# =============================================================================
# ФУНКЦИЯ: Запустить новый DFT расчет в папке
# =============================================================================
submit_dft_job() {
    local folder=$1
    local rel_path="${folder#${DFT_CALC_DIR}/}"
    
    cd "${folder}" || return 1
    
    # Запускаем задачу
    local sbatch_out=$(sbatch run_vasp.sh 2>&1)
    if [ $? -eq 0 ]; then
        local job_id=$(echo "${sbatch_out}" | grep -oE '[0-9]+' | head -1)
        # Пишем статус PENDING с job_id
        echo "PENDING ${job_id}" > .status
        log "  ✅ SUBMITTED: ${rel_path} -> job ${job_id} (PENDING)"
        cd - > /dev/null || true
        return 0
    else
        log "  ❌ FAILED SUBMIT: ${rel_path} - ${sbatch_out}"
        cd - > /dev/null || true
        return 1
    fi
}

# =============================================================================
# ФУНКЦИЯ: Проверить завершенную задачу по OUTCAR
# =============================================================================
check_completed_job() {
    local folder=$1
    local rel_path="${folder#${DFT_CALC_DIR}/}"
    
    if [ -f "${folder}/OUTCAR" ]; then
        if grep -q "Voluntary context switches:" "${folder}/OUTCAR"; then
            echo "DONE" > "${folder}/.status"
            log "  🎉 DONE: ${rel_path} - successful calculation"
            return 0
        else
            echo "FAILED" > "${folder}/.status"
            log "  💀 FAILED: ${rel_path} - OUTCAR without success flag"
            return 1
        fi
    else
        echo "FAILED" > "${folder}/.status"
        log "  💀 FAILED: ${rel_path} - no OUTCAR found"
        return 1
    fi
}

# =============================================================================
# ФУНКЦИЯ: Запустить нового себя (саморестарт)
# =============================================================================
restart_self() {
    log "🔄 RESTART: Launching new batcher instance"
    local script_path="/misc/home6/u2626/sacred_anchor_dataset/logs/tialzr_priority_20261201/dft_batcher_tialzr.sh"
    local new_job
    new_job=$(sbatch "${script_path}" 2>&1)
    if [ $? -eq 0 ]; then
        local new_id=$(echo "${new_job}" | grep -oE '[0-9]+' | head -1)
        log "✅ New batcher submitted: ${new_id}"
        exit 0  # Старый батчер завершается, новый продолжает работу
    else
        log "❌ Failed to restart: ${new_job}"
    fi
}

# =============================================================================
# ФУНКЦИЯ: Проверить, не пора ли перезапускаться
# =============================================================================
check_restart_timer() {
    if [ -z "${SLURM_JOB_ID}" ]; then
        return 1
    fi
    
    local runtime=$(scontrol show job ${SLURM_JOB_ID} 2>/dev/null | grep -oP 'RunTime=\K[0-9:]+' | head -1)
    if [ -n "${runtime}" ]; then
        local hours=$(echo ${runtime} | cut -d: -f1)
        local minutes=$(echo ${runtime} | cut -d: -f2)
        local seconds=$(echo ${runtime} | cut -d: -f3)
        local elapsed=$((10#${hours}*3600 + 10#${minutes}*60 + 10#${seconds}))
        local time_left=$((TOTAL_SECONDS - elapsed))
        
        if [ ${time_left} -lt ${RESTART_BEFORE_SEC} ] && [ ${time_left} -gt 0 ]; then
            log "⏰ Time left: ${time_left}s, initiating self-restart"
            restart_self
            return 0
        fi
    fi
    return 1
}


# =============================================================================
# ОСНОВНАЯ ЛОГИКА
# =============================================================================

log "=========================================="
log "🔥 DFT BATCHER (PHOENIX MODE) STARTED"
log "=========================================="
log "Base dir: ${BASE_DIR}"
log "DFT calc dir: ${DFT_CALC_DIR}"
log "Max concurrent jobs: ${MAX_JOBS}"
log "Sleep interval: ${SLEEP_INTERVAL}s"
log "Self-restart before: ${RESTART_BEFORE_SEC}s"
log "SLURM Job ID: ${SLURM_JOB_ID:-local}"
log "=========================================="

# Собираем все папки с run_vasp.sh
mapfile -t ALL_FOLDERS < <(find "${DFT_CALC_DIR}" -type f -name "run_vasp.sh" -exec dirname {} \; | sort)
TOTAL=${#ALL_FOLDERS[@]}
log "Found ${TOTAL} folders with run_vasp.sh"
log "=========================================="

if [ ${TOTAL} -eq 0 ]; then
    log "ERROR: No run_vasp.sh found!"
    exit 1
fi

# =============================================================================
# ОСНОВНОЙ ЦИКЛ
# =============================================================================

while true; do
    # Проверяем, не пора ли перезапустить батчер
    check_restart_timer
    if [ -f "/misc/home6/u2626/sacred_anchor_dataset/logs/tialzr_priority_20261201/nice_applied.json" ] && [ ! -f "/misc/home6/u2626/sacred_anchor_dataset/logs/tialzr_priority_20261201/nice_restored.json" ]; then
        python3 -B "/misc/home6/u2626/sacred_anchor_dataset/logs/tialzr_priority_20261201/priority_cpu.py" restore || log "Ti-Al-Zr nice restore deferred"
    fi
    
    # Получаем статусы из SLURM
    unset slurm_status
    declare -A slurm_status
    while read -r job_id state; do
        if [ -n "${job_id}" ]; then
            slurm_status[${job_id}]="${state}"
        fi
    done < <(get_slurm_status)
    
    # Считаем активные задачи
    running_count=0
    pending_count=0
    
    # Проходим по всем папкам и обновляем статусы
    for folder in "${ALL_FOLDERS[@]}"; do
        rel_path="${folder#${DFT_CALC_DIR}/}"
        status_file="${folder}/.status"
        
        # Если нет статуса - пропускаем (будет запущен позже)
        if [ ! -f "${status_file}" ]; then
            continue
        fi
        
        # Читаем текущий статус и job_id
        read -r status job_id < "${status_file}"
        job_id=$(echo "${job_id}" | grep -oE '[0-9]+' | head -1)

        case "${status}" in
            PENDING)
                # Проверяем статус в SLURM
                if [ -n "${job_id}" ] && [ -n "${slurm_status[${job_id}]}" ]; then
                    if [ "${slurm_status[${job_id}]}" == "RUNNING" ]; then
                        # Задача запустилась в SLURM
                        echo "RUNNING ${job_id}" > "${status_file}"
                        log "  🔄 STATUS CHANGE: ${rel_path} PENDING -> RUNNING (job ${job_id})"
                        ((running_count++))
                    elif [ "${slurm_status[${job_id}]}" == "PENDING" ]; then
                        # Еще в очереди
                        ((pending_count++))
                    fi
                elif [ -n "${job_id}" ]; then
                    # Задачи нет в SLURM - значит завершилась
                    log "  🔍 CHECK: ${rel_path} job ${job_id} disappeared from queue"
                    if check_completed_job "${folder}"; then
                        # DONE уже записан в check_completed_job
                        :
                    fi
                fi
                ;;
            RUNNING)
                # ДЕБАГ
                #log "  [DEBUG] ${rel_path}: job_id=${job_id}, slurm_status='${slurm_status[${job_id}]}'"
                if [ -n "${job_id}" ]; then
                    if [ -n "${slurm_status[${job_id}]}" ]; then
                        if [ "${slurm_status[${job_id}]}" == "RUNNING" ]; then
                            # Проверяем логи на OOM или TIME LIMIT для запущенных задач
                            slurm_log="${folder}/slurm-${job_id}.out"
                            if [ -f "${slurm_log}" ] && (grep -qi "oom_kill\|out of memory" "${slurm_log}" || grep -q "DUE TO TIME LIMIT" "${slurm_log}"); then
                                log "  🔴 FAILURE DETECTED: ${rel_path} (job ${job_id}) - handling"
                                scancel ${job_id} 2>/dev/null
                                check_oom_and_retry "${folder}" "${job_id}"
                            else
                                ((running_count++))
                            fi
                        elif [ "${slurm_status[${job_id}]}" == "PENDING" ]; then
                            ((pending_count++))
                        fi
                    else
                        # Задача пропала из очереди
                        log "  🔍 CHECK: ${rel_path} job ${job_id} finished"
                        if ! check_oom_and_retry "${folder}" "${job_id}"; then
                            check_completed_job "${folder}"
                        fi
                        #check_oom_and_retry "${folder}" "${job_id}" || check_completed_job "${folder}"
                    fi
                fi
                ;;
            DONE|FAILED|PARTIAL)
                # Пропускаем уже завершенные
                ;;
        esac
    done
    
    log "📊 Queue: ${running_count} RUNNING, ${pending_count} PENDING (limit ${MAX_JOBS})"
    
    # Запускаем новые задачи если есть место
    available=$((MAX_JOBS - running_count - pending_count))
    if [ ${available} -gt 0 ]; then
        log "🚀 Launching up to ${available} new jobs..."
        launched=0
        
        for folder in "${ALL_FOLDERS[@]}"; do
            if [ ${launched} -ge ${available} ]; then
                break
            fi
            
            status_file="${folder}/.status"
            rel_path="${folder#${DFT_CALC_DIR}/}"
            
            # Проверяем статус RETRY
            if [ -f "${status_file}" ]; then
                read -r status _ < "${status_file}"
                if [ "${status}" == "RETRY" ]; then
                    log "  🔄 RETRY LAUNCH: ${rel_path} (using existing params)"
                    if submit_dft_job "${folder}"; then
                        ((launched++))
                    fi
                    continue
                fi
            fi

            # Запускаем только если нет статуса (не запускали никогда)
            if [ ! -f "${status_file}" ]; then

                run_mode=$(get_run_mode "${folder}")
                log "  🔧 INITIAL LAUNCH: ${rel_path} (mode=${run_mode})"

                if [ "${run_mode}" == "CPU" ]; then
                    clean_vasp_files "${folder}"

                    # Берем первый шаг из PARAMS_STEPS
                    first_params="${PARAMS_STEPS[0]}"
                    IFS=':' read -r new_kpar new_ncore new_ntasks new_mem <<< "${first_params}"
                    update_incar "${folder}" "${new_kpar}" "${new_ncore}"
                    update_run_vasp "${folder}" "${new_ntasks}" "${new_mem}"

                else
                    log "    GPU mode: keeping original INCAR and run_vasp.sh"
                fi

                if submit_dft_job "${folder}"; then
                    ((launched++))
                fi
            fi
        done
        log "✅ Launched ${launched} new jobs"
    fi
    
    # Проверяем, не все ли уже сделано
    done_done=0
    done_failed=0
    done_partial=0
    for folder in "${ALL_FOLDERS[@]}"; do
        if [ -f "${folder}/.status" ]; then
            read -r status _ < "${folder}/.status"
            case "${status}" in
                DONE)
                    ((done_done++))
                    ;;
                FAILED)
                    ((done_failed++))
                    ;;
                PARTIAL)
                    ((done_partial++))
                    ;;
            esac
        fi
    done
    total_done=$((done_done + done_failed + done_partial))
    
    log "📈 DONE: ${done_done} | FAILED: ${done_failed} | PARTIAL: ${done_partial} | Total done: ${total_done}/${TOTAL}"
    
    # Если все сделано - выходим
    if [ ${total_done} -eq ${TOTAL} ]; then
        log "🎉 ALL TASKS PROCESSED! Shutting down."
        log "=========================================="
        exit 0
    fi
    
    log "💤 Sleeping for ${SLEEP_INTERVAL} seconds..."
    sleep ${SLEEP_INTERVAL}
done