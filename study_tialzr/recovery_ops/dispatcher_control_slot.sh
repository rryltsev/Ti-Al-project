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

BASE_DIR="/misc/home6/u2626/sacred_anchor_dataset"                                    # Директория запуска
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
RECOVERY="$BASE_DIR/logs/tialzr_recovery_20261202"
if [[ $(pwd -P) != "$BASE_DIR" || $(id -un) != u2626 || ! -d "$RECOVERY" || -z "$SLURM_JOB_ID" ]]; then
    echo "Wrong dispatcher workdir, account or Slurm allocation" >&2
    exit 2
fi
OWNER_DIR="$RECOVERY/dispatcher.owner"
acquire_owner() {
    local prev queue accounting id usr name path state end terminal=0 reclaim
    if ! mkdir -- "$OWNER_DIR" 2>/dev/null; then
        [[ -r "$OWNER_DIR/job" ]] || return 1
        read -r prev < "$OWNER_DIR/job" || return 1
        [[ $prev =~ ^[0-9]+$ && $prev != "$SLURM_JOB_ID" ]] || return 1
        queue=$(squeue -h -u u2626 -o '%i') || return 1
        if grep -Fxq "$prev" <<< "$queue"; then return 1; fi
        accounting=$(sacct -nPX -j "$prev" -o 'JobIDRaw,User,JobName%64,WorkDir%500,State%40,End') || return 1
        while IFS='|' read -r id usr name path state end _; do
            [[ $id == "$prev" && $usr == u2626 && $name == dft_batcher_fast && $path == "$BASE_DIR" &&
               $end =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}$ ]] || continue
            case "$state" in COMPLETED|CANCELLED*|FAILED|TIMEOUT|PREEMPTED|NODE_FAIL|BOOT_FAIL|OUT_OF_MEMORY|DEADLINE|REVOKED) terminal=1 ;; esac
        done <<< "$accounting"
        (( terminal == 1 )) || return 1
        # Only one process may retire this particular previous owner's directory.
        reclaim="$RECOVERY/reclaim.$prev"
        mkdir -- "$reclaim" || return 1
        [[ $(cat "$OWNER_DIR/job") == "$prev" ]] || return 1
        mv -T -- "$OWNER_DIR" "$reclaim/previous-owner" || return 1
        mkdir -- "$OWNER_DIR" || return 1
    fi
    printf '%s\n' "$SLURM_JOB_ID" > "$OWNER_DIR/job" || return 1
}
release_owner() {
    if [[ -f "$OWNER_DIR/job" && $(cat "$OWNER_DIR/job") == "$SLURM_JOB_ID" ]]; then
        mv -T -- "$OWNER_DIR" "$RECOVERY/dispatcher.closed.$SLURM_JOB_ID" || echo "Owner retirement deferred" >&2
    fi
}
acquire_owner || { echo "Cannot establish a single recovery dispatcher" >&2; exit 2; }
trap release_owner EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export SLURM_EXPORT_ENV=ALL
unset SBATCH_EXPORT SBATCH_EXPORT_FILE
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
        write_atomic "${folder}/.status" "PARTIAL" || exit 2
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
        write_atomic "${folder}/.status" "FAILED" || exit 2
        return 0
    fi
    
    # Получаем текущие параметры
    read -r cur_kpar cur_ncore cur_ntasks cur_mem <<< $(get_current_params "${folder}")
    
    # Получаем следующие параметры (без nkpts)
    local next_params=$(get_next_params "${cur_kpar}" "${cur_ncore}" "${cur_ntasks}" "${cur_mem}")
    
    log "    [DEBUG] Current params: ${cur_kpar}:${cur_ncore}:${cur_ntasks}:${cur_mem}"
    
    if [ "${next_params}" == "FAILED" ]; then
        log "  ❌ No more retry options for ${rel_path}, marking as FAILED"
        write_atomic "${folder}/.status" "FAILED" || exit 2
        return 0
    fi
    
    IFS=':' read -r new_kpar new_ncore new_ntasks new_mem <<< "${next_params}"
    
    log "  🔄 RETRY: ${rel_path} with KPAR=${new_kpar}, NCORE=${new_ncore}, ntasks=${new_ntasks}, mem=${new_mem}G"
    
    if [ -z "${new_kpar}" ] || [ -z "${new_ncore}" ] || [ -z "${new_ntasks}" ] || [ -z "${new_mem}" ]; then
        log "  [ERROR] Failed to parse next_params: '${next_params}'"
        write_atomic "${folder}/.status" "FAILED" || exit 2
        return 0
    fi
    
    clean_vasp_files "${folder}"
    update_incar "${folder}" "${new_kpar}" "${new_ncore}"
    update_run_vasp "${folder}" "${new_ntasks}" "${new_mem}"
    write_atomic "${folder}/.status" "RETRY" || exit 2
    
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

target_folders=(
    'sqs_mod/alpha_Ti_Al19Ti94Zr15'
    'sqs_mod/beta_Ti_Al15Ti93Zr20'
    'sqs_mod/alpha_Ti_Al6Ti114Zr8'
    'sqs_mod/beta_Ti_Al31Ti82Zr15'
    'strain/alpha_Ti_sqs_normal_-0.005_1302'
    'strain/beta_Ti_sqs_shear_0.02_1927'
    'strain/alpha_Ti_sqs_random_0.01_916'
    'strain/beta_Ti_sqs_volume_1.04_1669'
)
declare -A old_id=(
    ['sqs_mod/alpha_Ti_Al19Ti94Zr15']=21037058
    ['sqs_mod/beta_Ti_Al15Ti93Zr20']=21037059
    ['sqs_mod/alpha_Ti_Al6Ti114Zr8']=21037060
    ['sqs_mod/beta_Ti_Al31Ti82Zr15']=21037061
    ['strain/alpha_Ti_sqs_normal_-0.005_1302']=21037062
    ['strain/beta_Ti_sqs_shear_0.02_1927']=21037063
    ['strain/alpha_Ti_sqs_random_0.01_916']=21037064
    ['strain/beta_Ti_sqs_volume_1.04_1669']=21037065
)
canary=21037058

write_atomic() {
    local dest=$1 value=$2 tmp mode
    tmp=$(mktemp "${dest}.XXXXXX") || return 1
    if [[ ${dest##*/} == .status ]]; then
        if [[ -e $dest ]]; then
            chmod --reference="$dest" -- "$tmp" || { rm -f -- "$tmp"; return 1; }
        else
            mode=$(printf '%03o' "$((0666 & ~$(umask)))")
            chmod "$mode" -- "$tmp" || { rm -f -- "$tmp"; return 1; }
        fi
    fi
    if printf '%s\n' "$value" > "$tmp" && mv -f -- "$tmp" "$dest"; then
        return 0
    fi
    rm -f -- "$tmp"
    return 1
}

check_target_inputs() (
    cd "$1" || exit 1
    case "$2" in
        21037058) sha256sum --check --status <<'EXPECTED'
899ea42ace1ac078d0c7bd5cb38aa480ada16a00b72063862add8f2a559ecdae  INCAR
e16470b33d9301d71414ebfbbc61604c6f42da45a872cfa271d053a69fc851ea  KPOINTS
edba75937af52188af1a22767fa11caa202d19993baeccb81f426393ceaa6dc2  POSCAR
3863189095c28c36c81592658df4f441992bd2cd9c266541c2d6872e92bd86f2  POTCAR
0c3c2fb2acfdbe604045393810bf8395617db8cead0229dd8a1f0658fdc6031b  run_vasp.sh
EXPECTED
            ;;
        21037059) sha256sum --check --status <<'EXPECTED'
899ea42ace1ac078d0c7bd5cb38aa480ada16a00b72063862add8f2a559ecdae  INCAR
37b72376ef21184c2dc6971cbdfc254e72a7738a4cba1d4cd007204ee5143d12  KPOINTS
7d8f422a72197bd12c5a1f98d9452d69832224e253bbc45f844286dfbccc4828  POSCAR
3863189095c28c36c81592658df4f441992bd2cd9c266541c2d6872e92bd86f2  POTCAR
0c3c2fb2acfdbe604045393810bf8395617db8cead0229dd8a1f0658fdc6031b  run_vasp.sh
EXPECTED
            ;;
        21037060) sha256sum --check --status <<'EXPECTED'
899ea42ace1ac078d0c7bd5cb38aa480ada16a00b72063862add8f2a559ecdae  INCAR
e16470b33d9301d71414ebfbbc61604c6f42da45a872cfa271d053a69fc851ea  KPOINTS
990196973729bd38681f6b2226477cc9d195d3fc68c15dc9508940df6ce1e332  POSCAR
3863189095c28c36c81592658df4f441992bd2cd9c266541c2d6872e92bd86f2  POTCAR
0c3c2fb2acfdbe604045393810bf8395617db8cead0229dd8a1f0658fdc6031b  run_vasp.sh
EXPECTED
            ;;
        21037061) sha256sum --check --status <<'EXPECTED'
899ea42ace1ac078d0c7bd5cb38aa480ada16a00b72063862add8f2a559ecdae  INCAR
4ad52c3f2014450ce87e5ef6f1a96a9795ac6016145c5d1126abc35b248c3d30  KPOINTS
623bdaa3daa6a4a633a55a051f0377e3030c52961553747d314881a47010ee01  POSCAR
3863189095c28c36c81592658df4f441992bd2cd9c266541c2d6872e92bd86f2  POTCAR
0c3c2fb2acfdbe604045393810bf8395617db8cead0229dd8a1f0658fdc6031b  run_vasp.sh
EXPECTED
            ;;
        21037062) sha256sum --check --status <<'EXPECTED'
899ea42ace1ac078d0c7bd5cb38aa480ada16a00b72063862add8f2a559ecdae  INCAR
aba6e4689d6ae37b72d4c06969a0a38c4a29904bd5a5c024ed0093c98c7275a1  KPOINTS
f91f59a73c82596574363d1ab08e68e47977285cd6e04f5f47a25c8a8dd6e51c  POSCAR
3863189095c28c36c81592658df4f441992bd2cd9c266541c2d6872e92bd86f2  POTCAR
0c3c2fb2acfdbe604045393810bf8395617db8cead0229dd8a1f0658fdc6031b  run_vasp.sh
EXPECTED
            ;;
        21037063) sha256sum --check --status <<'EXPECTED'
899ea42ace1ac078d0c7bd5cb38aa480ada16a00b72063862add8f2a559ecdae  INCAR
86129bac191dab67d54bb1ad208cdd39f9355906d46ed35243c8a6d34fa6756b  KPOINTS
5f89b32128d98dac07163ed052cce7732fadcb7565159611de9a2150337922bc  POSCAR
3863189095c28c36c81592658df4f441992bd2cd9c266541c2d6872e92bd86f2  POTCAR
0c3c2fb2acfdbe604045393810bf8395617db8cead0229dd8a1f0658fdc6031b  run_vasp.sh
EXPECTED
            ;;
        21037064) sha256sum --check --status <<'EXPECTED'
899ea42ace1ac078d0c7bd5cb38aa480ada16a00b72063862add8f2a559ecdae  INCAR
7f10153dd5453ec42bf2453990571c09c2ba3feea4af33a5370adcde090541f7  KPOINTS
b2863f3e553731f6f5dc91f7b3e7efe0bbcea7ef815718840651a03f6e1b1152  POSCAR
3863189095c28c36c81592658df4f441992bd2cd9c266541c2d6872e92bd86f2  POTCAR
0c3c2fb2acfdbe604045393810bf8395617db8cead0229dd8a1f0658fdc6031b  run_vasp.sh
EXPECTED
            ;;
        21037065) sha256sum --check --status <<'EXPECTED'
899ea42ace1ac078d0c7bd5cb38aa480ada16a00b72063862add8f2a559ecdae  INCAR
1873a80e841f3e12195968c2a14589f2ea03ad757a2641556da465e843a46b0f  KPOINTS
2598034476b9f3280da9f0e35985c11f6fdb41e6ec95f5843e47a019f10e62f5  POSCAR
3863189095c28c36c81592658df4f441992bd2cd9c266541c2d6872e92bd86f2  POTCAR
0c3c2fb2acfdbe604045393810bf8395617db8cead0229dd8a1f0658fdc6031b  run_vasp.sh
EXPECTED
            ;;
        *) exit 1 ;;
    esac
)

verify_runtime() (
    cd "$DFT_CALC_DIR/${target_folders[0]}" || exit 1
    case ":${LOADEDMODULES:-}:" in *:intelmpi/intel64:*) ;; *) exit 1 ;; esac
    case ":${LOADEDMODULES:-}:" in *:gpu/cuda:*) ;; *) exit 1 ;; esac
    # Environment statements from the audited CPU wrapper.
    export PATH=/opt/intel/compilers_and_libraries_2020.0.166/linux/bin/intel64:$PATH || exit 1
    export LD_LIBRARY_PATH=/opt/intel/compilers_and_libraries_2020.0.166/linux/mkl/lib/intel64:$LD_LIBRARY_PATH || exit 1
    export I_MPI_F90=ifort || exit 1
    source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_project_grace_upd || exit 1
    TF_LIB_PATH=/home/u2626/.conda/envs/ase_project_grace_upd/lib/python3.11/site-packages/tensorflow || exit 1
    HDF5_LIB_PATH=/home/u2626/_scratch2/home4/SOFT/hdf5/lib || exit 1
    export LD_LIBRARY_PATH=$TF_LIB_PATH:$HDF5_LIB_PATH:$LD_LIBRARY_PATH || exit 1
    local deps binary=/misc/home4/u2626/SOFT/vasp.6.6.1_grace/bin/vasp_std
    deps=$(LC_ALL=C ldd "$binary") || exit 1
    printf '%s\n' "$deps"
    [[ "$deps" != *'not found'* && "$deps" == *'libifport.so.5 => /opt/intel/compilers_and_libraries_2020.0.166/linux/compiler/lib/intel64_lin/'* ]]
)

submit_dft_job() {
    local folder=$1 rel_path=${1#"$DFT_CALC_DIR"/} sbatch_out new_id key
    key=${old_id[$rel_path]:-}
    if [[ -n $key ]]; then
        [[ ! -e "$RECOVERY/intent.$key" && ! -e "$RECOVERY/receipt.$key" ]] || return 1
        write_atomic "$RECOVERY/intent.$key" "$(date '+%Y-%m-%dT%H:%M:%S')" || exit 2
    fi
    if ! sbatch_out=$(cd "$folder" && sbatch run_vasp.sh 2>&1); then
        log "FAILED SUBMIT: $rel_path - $sbatch_out"
        uncertain_submission=1
        return 1
    fi
    new_id=$(printf '%s\n' "$sbatch_out" | sed -nE 's/^Submitted batch job ([0-9]+)$/\1/p')
    if [[ ! $new_id =~ ^[0-9]+$ ]]; then
        log "Cannot identify Slurm receipt for $rel_path: $sbatch_out"
        uncertain_submission=1
        return 1
    fi
    if [[ -n $key ]]; then
        write_atomic "$RECOVERY/receipt.$key" "$new_id" || exit 2
    fi
    write_atomic "$folder/.status" "PENDING $new_id" || exit 2
    log "  ✅ SUBMITTED: $rel_path -> job $new_id (PENDING)"
}

snapshot_queue() {
    local snapshot id state path unused normalized
    snapshot=$(squeue -h -u u2626 -p apollo,v100 -t all -o '%i|%T|%Z') || return 1
    unset slurm_status live_work
    declare -gA slurm_status live_work
    live_total=0
    while IFS='|' read -r id state path unused; do
        [[ -n $id ]] || continue
        [[ -n $state && -n $path && -z $unused ]] || return 1
        case "$path" in
            "$DFT_CALC_DIR"/*) normalized=$path ;;
            /home/u2626/_scratch2/sacred_anchor_dataset/dft_pipline_stage/dft_calculations_fast/*) normalized="$DFT_CALC_DIR/${path#*dft_calculations_fast/}" ;;
            *) continue ;;
        esac
        [[ $id =~ ^[0-9]+$ ]] || return 1
        case "$state" in COMPLETED|CANCELLED|FAILED|TIMEOUT|OUT_OF_MEMORY|PREEMPTED|NODE_FAIL|BOOT_FAIL|DEADLINE|REVOKED) continue ;; esac
        [[ -z ${live_work[$normalized]:-} ]] || { log "Multiple active IDs for $normalized"; return 1; }
        slurm_status[$id]=$state
        live_work[$normalized]=$id
        ((live_total++))
    done <<< "$snapshot"
    return 0
}

recover_target_receipt() {
    local folder=$1 key=$2 ts rows id sub path normalized candidate=
    [[ -f "$RECOVERY/intent.$key" && ! -f "$RECOVERY/receipt.$key" ]] || return 0
    ts=$(cat "$RECOVERY/intent.$key") || return 1
    [[ $ts =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}$ ]] || return 1
    rows=$(sacct -nPX -u u2626 -S "$ts" -o JobIDRaw,Submit,WorkDir%500) || return 1
    while IFS='|' read -r id sub path _; do
        [[ $id =~ ^[0-9]+$ && $id != "$key" && -n $path && ! $sub < $ts ]] || continue
        normalized=${path/#\/home\/u2626\/_scratch2\/sacred_anchor_dataset/$BASE_DIR}
        [[ $normalized == "$folder" ]] || continue
        [[ -z $candidate || $candidate == "$id" ]] || return 1
        candidate=$id
    done <<< "$rows"
    [[ -n $candidate ]] || return 1
    [[ -z ${live_work[$folder]:-} || ${live_work[$folder]} == "$candidate" ]] || return 1
    write_atomic "$RECOVERY/receipt.$key" "$candidate" || exit 2
    log "Recovered sbatch receipt $key -> $candidate for $folder"
}

update_target_status() {
    local folder=$1 key=$2 id status='' state alloc='' step='' row code verdict job
    [[ -f "$RECOVERY/receipt.$key" && ! -e "$RECOVERY/outcome.$key" ]] || return 0
    id=$(cat "$RECOVERY/receipt.$key") || return 1
    [[ $id =~ ^[0-9]+$ ]] || return 1
    [[ ! -r "$folder/.status" ]] || status=$(cat "$folder/.status")
    case "${slurm_status[$id]:-}" in
        PENDING|CONFIGURING) verdict="PENDING $id" ;;
        RUNNING|COMPLETING|SUSPENDED) verdict="RUNNING $id" ;;
        '')
            row=$(sacct -nP -j "$id" -o JobIDRaw,State,ExitCode) || return 1
            while IFS='|' read -r job state code _; do
                [[ $job != "$id" ]] || alloc=$state
                [[ $job != "$id.0" ]] || step="$state/$code"
            done <<< "$row"
            case "$alloc" in
                COMPLETED)
                    [[ -n $step ]] || return 1
                    verdict=FAILED
                    if [[ $step == COMPLETED/0:0 && "$folder/OUTCAR" -nt "$RECOVERY/intent.$key" ]] &&
                       grep -q 'Voluntary context switches:' "$folder/OUTCAR"; then
                        verdict=DONE
                    fi ;;
                FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|PREEMPTED*|DEADLINE*|BOOT_FAIL*|REVOKED*) verdict=FAILED ;;
                *) return 1 ;;
            esac ;;
        *) return 1 ;;
    esac
    if [[ $verdict != "$status" ]]; then
        write_atomic "$folder/.status" "$verdict" || exit 2
        log "Recovery $key job $id: $status -> $verdict"
    fi
    case "$verdict" in DONE|FAILED) write_atomic "$RECOVERY/outcome.$key" "$verdict $id" || exit 2 ;; esac
    return 0
}

canary_validated() {
    [[ -f "$RECOVERY/canary.validated" && -f "$RECOVERY/receipt.$canary" && -f "$RECOVERY/outcome.$canary" ]] &&
    [[ $(cat "$RECOVERY/canary.validated") == "$(cat "$RECOVERY/receipt.$canary")" &&
       $(cat "$RECOVERY/outcome.$canary") == "DONE $(cat "$RECOVERY/receipt.$canary")" ]]
}

# =============================================================================
# ФУНКЦИЯ: Проверить завершенную задачу по OUTCAR
# =============================================================================
check_completed_job() {
    local folder=$1
    local rel_path="${folder#${DFT_CALC_DIR}/}"
    
    if [ -f "${folder}/OUTCAR" ]; then
        if grep -q "Voluntary context switches:" "${folder}/OUTCAR"; then
            write_atomic "${folder}/.status" "DONE" || exit 2
            log "  🎉 DONE: ${rel_path} - successful calculation"
            return 0
        else
            write_atomic "${folder}/.status" "FAILED" || exit 2
            log "  💀 FAILED: ${rel_path} - OUTCAR without success flag"
            return 1
        fi
    else
        write_atomic "${folder}/.status" "FAILED" || exit 2
        log "  💀 FAILED: ${rel_path} - no OUTCAR found"
        return 1
    fi
}

# =============================================================================
# ФУНКЦИЯ: Запустить нового себя (саморестарт)
# =============================================================================
restart_self() {
    log "🔄 RESTART: Launching new batcher instance"
    local script_path="/misc/home6/u2626/sacred_anchor_dataset/logs/tialzr_recovery_20261202/dispatcher.sh"
    local new_job
    new_job=$(sbatch --export=ALL --dependency="afterany:$SLURM_JOB_ID" "${script_path}" 2>&1)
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
    if ! snapshot_queue; then
        log "No complete Slurm snapshot, deferring status reconciliation and submissions"
        sleep "$SLEEP_INTERVAL"
        continue
    fi
    for rel in "${target_folders[@]}"; do
        key=${old_id[$rel]}
        recover_target_receipt "$DFT_CALC_DIR/$rel" "$key" || log "Unresolved submission intent $key"
        update_target_status "$DFT_CALC_DIR/$rel" "$key" || log "Waiting for accounting for $key"
    done
    # Считаем активные задачи
    running_count=0
    pending_count=0
    
    # Проходим по всем папкам и обновляем статусы
    for folder in "${ALL_FOLDERS[@]}"; do
        rel_path="${folder#${DFT_CALC_DIR}/}"
        status_file="${folder}/.status"
        
        [[ -z ${old_id[$rel_path]:-} ]] || continue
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
                        write_atomic "${status_file}" "RUNNING ${job_id}" || exit 2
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
    if [[ -f "$RECOVERY/receipt.$canary" && ! -f "$RECOVERY/canary.validated" &&
          $(cat "$DFT_CALC_DIR/${target_folders[0]}/.status" 2>/dev/null) == DONE ]]; then
        /usr/bin/python3 -B "$RECOVERY/accept_control.py" || log "Canary validation deferred or rejected"
    fi
    available=$((MAX_JOBS - live_total))
    if [[ $live_total == "$MAX_JOBS" && ! -e "$RECOVERY/intent.$canary" && ! -e "$RECOVERY/receipt.$canary" ]]; then
        available=1
        log "One authorized admission above 100 for control $canary only"
    fi
    if [[ ! -f "$RECOVERY/preflight.$SLURM_JOB_ID.ok" ]]; then
        if verify_runtime > "$RECOVERY/preflight.$SLURM_JOB_ID.log" 2>&1; then
            write_atomic "$RECOVERY/preflight.$SLURM_JOB_ID.ok" "$(date --iso-8601=seconds)" || exit 2
        else
            log "Library preflight failed on $(hostname), holding new submissions"
            available=0
        fi
    fi
    uncertain_submission=0
    if [ ${available} -gt 0 ]; then
        log "🚀 Launching up to ${available} new jobs..."
        launched=0
        
        submit_order=()
        for rel in "${target_folders[@]}"; do submit_order+=("$DFT_CALC_DIR/$rel"); done
        for candidate in "${ALL_FOLDERS[@]}"; do
            [[ -z ${old_id[${candidate#"$DFT_CALC_DIR"/}]:-} ]] && submit_order+=("$candidate")
        done
        for folder in "${submit_order[@]}"; do
            (( uncertain_submission == 0 )) || break
            if [ ${launched} -ge ${available} ]; then
                break
            fi
            
            status_file="${folder}/.status"
            rel_path="${folder#${DFT_CALC_DIR}/}"
            
            key=${old_id[$rel_path]:-}
            if [[ -n $key ]]; then
                [[ ! -e "$RECOVERY/receipt.$key" && ! -e "$RECOVERY/intent.$key" ]] || continue
                [[ $key == "$canary" ]] || canary_validated || continue
                [[ -z ${live_work[$folder]:-} ]] || continue
                status=$(cat "$status_file" 2>/dev/null) || status=''
                [[ $status == FAILED || $status == RETRY ]] || { log "Expected FAILED/RETRY for $rel_path, found '$status'"; continue; }
                check_target_inputs "$folder" "$key" || { log "Input fingerprint mismatch: $rel_path"; continue; }
                [[ ! -e "$folder/OUTCAR" ]] || { log "Existing output needs inspection: $rel_path"; continue; }
                write_atomic "$status_file" RETRY || exit 2
                if submit_dft_job "$folder"; then ((launched++)); fi
                continue
            fi
            [[ -f "$RECOVERY/receipt.$canary" ]] || break
            [[ -z ${live_work[$folder]:-} ]] || continue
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