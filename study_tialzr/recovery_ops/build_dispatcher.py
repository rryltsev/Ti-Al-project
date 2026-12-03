"""Build the Ti-Al-Zr recovery dispatcher from the audited running version."""
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ARCHIVE = STUDY / "data_status" / "priority_20261201"
BASE = "/misc/home6/u2626/sacred_anchor_dataset"
data = (ARCHIVE / "dft_batcher_tialzr.sh").read_bytes().replace(b"\r\n", b"\n")
assert hashlib.sha256(data).hexdigest() == "a4555948eeb764447afa2eb88a815844155f7b4b19044e4db3012e6cd690a750"
script = data.decode()
selected = json.loads((ARCHIVE / "selected.json").read_text(encoding="utf-8-sig"))
inputs = json.loads((ARCHIVE / "before.json").read_text(encoding="utf-8-sig"))["scientific_inputs"]
prelude = json.loads((STUDY / "recovery_audit" / "environment_probe.json").read_text(encoding="utf-8-sig"))["prelude"]


def replace(old, new):
    global script
    if script.count(old) != 1:
        raise ValueError(old)
    script = script.replace(old, new)


def replace_between(start, stop, new):
    global script
    first = script.index(start)
    last = script.index(stop, first)
    script = script[:first] + new + script[last:]


replace("BASE_DIR=$(pwd)", 'BASE_DIR="' + BASE + '"')
replace('mkdir -p "${LOG_DIR}/batcher_fast"', r'''RECOVERY="$BASE_DIR/logs/tialzr_recovery_20261202"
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
mkdir -p "${LOG_DIR}/batcher_fast"''')
header = "target_folders=(\n" + "\n".join("    '" + x["path"] + "'" for x in selected) + "\n)\n"
header += "declare -A old_id=(\n" + "\n".join(
    "    ['" + x["path"] + "']=" + x["id"] for x in selected
) + "\n)\ncanary=21037058\n"
hash_cases = []
for item in selected:
    hashes = inputs[item["path"]]["hashes"]
    fingerprint = "\n".join(val + "  " + key for key, val in sorted(hashes.items()))
    hash_cases.append("        " + item["id"] + ") sha256sum --check --status <<'EXPECTED'\n"
                      + fingerprint + "\nEXPECTED\n            ;;")
functions = r'''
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
HASH_CASES
        *) exit 1 ;;
    esac
)

verify_runtime() (
    cd "$DFT_CALC_DIR/${target_folders[0]}" || exit 1
    case ":${LOADEDMODULES:-}:" in *:intelmpi/intel64:*) ;; *) exit 1 ;; esac
    case ":${LOADEDMODULES:-}:" in *:gpu/cuda:*) ;; *) exit 1 ;; esac
    # Environment statements from the audited CPU wrapper.
PRELUDE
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
'''
functions = functions.replace("HASH_CASES", "\n".join(hash_cases)).replace(
    "PRELUDE", "\n".join("    " + statement + " || exit 1" for statement in prelude))
replace_between("get_slurm_status() {\n    squeue", "# =============================================================================\n# ФУНКЦИЯ: Проверить завершенную", header + functions + "\n")
replace("/logs/tialzr_priority_20261201/dft_batcher_tialzr.sh", "/logs/tialzr_recovery_20261202/dispatcher.sh")
replace('new_job=$(sbatch "${script_path}" 2>&1)', 'new_job=$(sbatch --export=ALL --dependency="afterany:$SLURM_JOB_ID" "${script_path}" 2>&1)')
replace_between('    if [ -f "/misc/home6/u2626/sacred_anchor_dataset/logs/tialzr_priority_20261201/nice_applied.json"', '    # Считаем активные задачи', r'''    if ! snapshot_queue; then
        log "No complete Slurm snapshot, deferring status reconciliation and submissions"
        sleep "$SLEEP_INTERVAL"
        continue
    fi
    for rel in "${target_folders[@]}"; do
        key=${old_id[$rel]}
        recover_target_receipt "$DFT_CALC_DIR/$rel" "$key" || log "Unresolved submission intent $key"
        update_target_status "$DFT_CALC_DIR/$rel" "$key" || log "Waiting for accounting for $key"
    done
''')
replace("        # Если нет статуса", '        [[ -z ${old_id[$rel_path]:-} ]] || continue\n        # Если нет статуса')
replace("    available=$((MAX_JOBS - running_count - pending_count))", r'''    if [[ -f "$RECOVERY/receipt.$canary" && ! -f "$RECOVERY/canary.validated" &&
          $(cat "$DFT_CALC_DIR/${target_folders[0]}/.status" 2>/dev/null) == DONE ]]; then
        /usr/bin/python3 -B "$RECOVERY/accept_control.py" || log "Canary validation deferred or rejected"
    fi
    available=$((MAX_JOBS - live_total))
    if [[ ! -f "$RECOVERY/preflight.$SLURM_JOB_ID.ok" ]]; then
        if verify_runtime > "$RECOVERY/preflight.$SLURM_JOB_ID.log" 2>&1; then
            write_atomic "$RECOVERY/preflight.$SLURM_JOB_ID.ok" "$(date --iso-8601=seconds)" || exit 2
        else
            log "Library preflight failed on $(hostname), holding new submissions"
            available=0
        fi
    fi
    uncertain_submission=0''')
replace('        for folder in "${ALL_FOLDERS[@]}"; do\n            if [ $', r'''        submit_order=()
        for rel in "${target_folders[@]}"; do submit_order+=("$DFT_CALC_DIR/$rel"); done
        for candidate in "${ALL_FOLDERS[@]}"; do
            [[ -z ${old_id[${candidate#"$DFT_CALC_DIR"/}]:-} ]] && submit_order+=("$candidate")
        done
        for folder in "${submit_order[@]}"; do
            (( uncertain_submission == 0 )) || break
            if [ $''')
replace("            # Проверяем статус RETRY", r'''            key=${old_id[$rel_path]:-}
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
            # Проверяем статус RETRY''')
script = re.sub(r'^(\s*)echo "([^"\n]*)" > "(\$\{folder\}/\.status|\$\{status_file\})"$',
                r'\1write_atomic "\3" "\2" || exit 2', script, flags=re.M)
out = HERE / "dispatcher.sh"
out.write_bytes(script.encode("utf-8"))
print(hashlib.sha256(out.read_bytes()).hexdigest(), out)

# The user granted one extra admission for the control only. A successor again
# loads dispatcher.sh, and this manager uses the normal cap once the control has an ID.
one_slot = '''    available=$((MAX_JOBS - live_total))
    if [[ $live_total == "$MAX_JOBS" && ! -e "$RECOVERY/intent.$canary" && ! -e "$RECOVERY/receipt.$canary" ]]; then
        available=1
        log "One authorized admission above 100 for control $canary only"
    fi'''
needle = "    available=$((MAX_JOBS - live_total))"
assert script.count(needle) == 1
variant = script.replace(needle, one_slot)
out = HERE / "dispatcher_control_slot.sh"
out.write_bytes(variant.encode("utf-8"))
print(hashlib.sha256(out.read_bytes()).hexdigest(), out)

