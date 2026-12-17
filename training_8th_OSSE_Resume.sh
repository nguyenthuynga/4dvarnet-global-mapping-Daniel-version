#!/bin/bash
# =============================================================================
# Continue the 1/8 degree OSSE training (UNet3DTransformer, gap-free GLORYS target, bs4, bf16)
# that was running interactively on node 211, from its last.ckpt -- in one sbatch.
#
# SUBMIT (after `ssh slurm`, from the folder where this file is):
#   first free GPU among H200 and H100 (one copy per GPU model; the first copy that starts
#   cancels the others):
#     for g in h200 h100; do sbatch --gres=gpu:$g:1 training_8th_OSSE_resume.sh; done
# FOLLOW:  squeue -u $USER
#          tail -f /Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/train_8th_osse_resume_<jobid>.log
# STOP:    scancel <jobid>
#
# What it does, with no conda / cd / salloc / copy by hand:
#   1. checks the GPU has >= 90 GB (the run used an H100 NVL with batch 4); a smaller GPU
#      exits at once and leaves the other copies waiting
#   2. one copy per GPU model: the first to start wins and cancels the others
#   3. asks Hydra which /SCRATCH files the config reads and copies the missing ones from
#      /Odyssey to this node's /SCRATCH/n23nguye; deletes them when the job ends
#   4. continues the training: python main.py xp=$XP ckpt=<last.ckpt>
#      (Lightning restores the weights, the optimizer, the learning-rate schedule and the epoch)
#   If Slurm restarts the job, it continues from the newest last.ckpt of this run.
# =============================================================================
#SBATCH --job-name=tra8thosse
#SBATCH --partition=Odyssey_GPU
#SBATCH --account=odyssey
#SBATCH --qos=low
#SBATCH --gres=gpu:h100:1                     # default model; the for-loop above overrides it
#SBATCH --exclude=sl-mee-br-211,sl-mee-br-212 # 211: being repaired; 212: broken GPU
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=21-00:00:00                    # no limit on Odyssey_GPU / qos low
#SBATCH --requeue
#SBATCH --open-mode=append                    # a restarted job keeps writing in the same log
#SBATCH --chdir=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
#SBATCH --output=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/train_8th_osse_resume_%j.log

set -o pipefail          # NOT -u: conda's activate scripts use unset variables

# ------------------------------------------------------------------ settings --
REPO=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
XP=UNet3DTransformer-osse-random-GAPFREEtarget_8th
RESUME_CKPT=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/outputs/2026-12-03/Resolution8th_UNet3DTransformer_OSSE_size384_bs4_bf16mixed-15-09-53/UNet3DTransformer-osse-random-GAPFREEtarget_8th/checkpoints/last.ckpt
MIN_GPU_MB=90000         # the run used an H100 NVL (95 GB) with batch 4
TRAIN_ENV=4dvarnet-gm
CONDA_SH=/Odyssey/private/n23nguye/envs/nga/miniconda/etc/profile.d/conda.sh

# where the original files are on /Odyssey. Each /SCRATCH file is looked up first in the
# folder with the same name as its /SCRATCH folder (1/8 and 1/4 files share file names),
# then by file name only (GLORYS)
SRC_DIRS=(
  /Odyssey/public/data_challenge_2024/preprocessed_nga/mapping_2023_2025_8th   # tracks + masks 1/8
  /Odyssey/public/data_challenge_2024/preprocessed_nga/mapping_2023_2025       # tracks + masks 1/4
  /Odyssey/public/glorys/reanalysis                                            # GLORYS targets
)

# --------------------------------------------------------------- environment --
# batch jobs have no Kerberos ticket on the compute node: keep HOME and PATH off /homes
export HOME=/Odyssey/private/n23nguye/home_batch
mkdir -p "$HOME"
export PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/homes/' | paste -sd: -)
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1

fail() { echo "!!! $*"; echo "!!! aborted $(date)"; exit 1; }
gb()   { awk -v b="$1" 'BEGIN{printf "%.1f GB", b/1e9}'; }

echo "=========================================================="
echo " job $SLURM_JOB_ID on $(hostname)   start $(date)   (restart #${SLURM_RESTART_COUNT:-0})"
echo " xp  $XP"
echo "=========================================================="

# ----------------------------------------------------------------------- GPU --
# checked BEFORE the lock: a too-small GPU leaves the other copies waiting
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)
[[ -n "$GPU_INFO" ]] || fail "no GPU visible on $(hostname)"
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "[gpu ] $GPU_INFO"
if (( GPU_MEM_MB < MIN_GPU_MB )); then
  echo "[gpu ] less than $MIN_GPU_MB MB: this run needs a GPU like the H100 NVL it used -> this copy stops"
  exit 0
fi

# ------------------------------- one copy per GPU model: the first to start wins --
LOCK="$REPO/.lock_$XP"
if ! mkdir "$LOCK" 2>/dev/null; then
  other=$(cat "$LOCK/job" 2>/dev/null)
  if [[ -n "$other" && "$other" != "$SLURM_JOB_ID" && -n "$(squeue -h -j "$other" -t RUNNING,CONFIGURING,COMPLETING 2>/dev/null)" ]]; then
    echo "[lock] job $other is already training this config -> this copy stops"
    exit 0
  fi
  [[ "$other" != "$SLURM_JOB_ID" ]] && echo "[lock] taking over a lock left by job ${other:-?} (no longer running)"
fi
echo "$SLURM_JOB_ID" > "$LOCK/job"

COPIED=()   # /SCRATCH files copied by this job: deleted when the job ends
cleanup() {
  [[ "$(cat "$LOCK/job" 2>/dev/null)" == "$SLURM_JOB_ID" ]] && rm -rf "$LOCK"
  for f in "${COPIED[@]}"; do
    if fuser -s "$f" 2>/dev/null; then echo "[clean] still used by another process, kept: $f"
    else rm -f "$f" && echo "[clean] deleted $f"; fi
  done
}
trap cleanup EXIT

waiting=$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t PENDING -o "%i" 2>/dev/null | grep -vx "$SLURM_JOB_ID" | paste -sd, -)
if [[ -n "$waiting" ]]; then
  scancel ${waiting//,/ } && echo "[lock] cancelled the copies waiting for other GPU models: $waiting"
fi

cd "$REPO" || fail "cannot cd to $REPO"
source "$CONDA_SH" || fail "cannot source $CONDA_SH"
conda activate "$TRAIN_ENV" && [[ "$CONDA_DEFAULT_ENV" == "$TRAIN_ENV" ]] || fail "conda activate $TRAIN_ENV FAILED"
echo "python: $(command -v python)"
git log -1 --format="code: %h %ad %s" --date=short 2>/dev/null

# ----------------------------------------------------------------- pre-flight --
[[ -f "config/xp/$XP.yaml" ]] || fail "config/xp/$XP.yaml not found in $REPO"
[[ -f "$RESUME_CKPT" ]] || fail "checkpoint not found: $RESUME_CKPT"

# --------------------------------------- which /SCRATCH files does the run read? --
CFG_DUMP=$(mktemp)
python main.py "xp=$XP" --cfg job > "$CFG_DUMP" 2>&1 || { cat "$CFG_DUMP"; fail "Hydra could not build config $XP"; }
XPNAME=$(awk '/^xpname:/{print $2; exit}' "$CFG_DUMP")
mapfile -t NEEDED < <(grep -o "/SCRATCH/[^ \"']*\.nc" "$CFG_DUMP" | sort -u)
rm -f "$CFG_DUMP"
echo
echo "[cfg ] xpname: $XPNAME"
echo "[data] the config reads ${#NEEDED[@]} files on /SCRATCH"

declare -A SRC
need=0; missing=0
for dst in "${NEEDED[@]}"; do
  name=$(basename "$dst"); sub=$(basename "$(dirname "$dst")"); src=""
  for d in "${SRC_DIRS[@]}"; do                      # same folder name first
    [[ "$(basename "$d")" == "$sub" && -f "$d/$name" ]] && { src="$d/$name"; break; }
  done
  [[ -z "$src" ]] && for d in "${SRC_DIRS[@]}"; do   # then by file name only (GLORYS)
    [[ -f "$d/$name" ]] && { src="$d/$name"; break; }
  done
  if [[ -z "$src" ]]; then
    if [[ -f "$dst" ]]; then echo "  [have] $dst (no source found to compare, kept as is)"; continue; fi
    echo "  NOT FOUND in SRC_DIRS: $dst"; missing=1; continue
  fi
  SRC[$dst]=$src
  if [[ ! -f "$dst" || $(stat -c %s "$src") -ne $(stat -c %s "$dst") ]]; then
    need=$(( need + $(stat -c %s "$src") ))
  fi
done
[[ $missing -eq 0 ]] || fail "add the folder holding the files above to SRC_DIRS"

if [[ $need -gt 0 ]]; then
  mkdir -p "/SCRATCH/$USER" || fail "cannot create /SCRATCH/$USER on $(hostname)"
  avail=$(df --output=avail -B1 /SCRATCH 2>/dev/null | tail -1)
  [[ "$avail" =~ ^[0-9]+$ ]] || fail "no /SCRATCH disk on $(hostname)"
  echo "[data] to copy: $(gb $need), free on /SCRATCH: $(gb $avail)"
  [[ $need -lt $(( avail - 20000000000 )) ]] || fail "not enough space on /SCRATCH of $(hostname) (keeps 20 GB free)"
fi

for dst in "${NEEDED[@]}"; do
  src=${SRC[$dst]:-}
  [[ -z "$src" ]] && continue
  if [[ -f "$dst" && $(stat -c %s "$src") -eq $(stat -c %s "$dst") ]]; then
    echo "  [have] $dst"; continue
  fi
  mkdir -p "$(dirname "$dst")" || fail "cannot create $(dirname "$dst")"
  echo "  [copy] $(gb $(stat -c %s "$src"))  $src"
  cp "$src" "$dst.part.$SLURM_JOB_ID" && mv -f "$dst.part.$SLURM_JOB_ID" "$dst" \
    || { rm -f "$dst.part.$SLURM_JOB_ID"; fail "copy failed: $src -> $dst"; }
  COPIED+=("$dst")
done
for dst in "${NEEDED[@]}"; do [[ -f "$dst" ]] || fail "still missing after copy: $dst"; done
echo "[data] all files ready   $(date)"

# ---------------------------------------------- where to continue the training --
if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then     # after a Slurm restart: newest last.ckpt of this run
  LAST=$(ls -t outputs/*/"$XPNAME"-*/*/checkpoints/last.ckpt 2>/dev/null | head -1)
  [[ -n "$LAST" ]] && RESUME_CKPT="$REPO/$LAST"
fi
echo "[ckpt] continuing from: $RESUME_CKPT"
python - "$RESUME_CKPT" <<'PY' 2>/dev/null || true
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
print(f"[ckpt] saved at epoch {ck['epoch']}, step {ck['global_step']}")
PY

# --------------------------------------------------------------------- train --
ARGS=("xp=$XP" "ckpt='$RESUME_CKPT'")
echo
echo "[run ] python main.py ${ARGS[*]}"
python main.py "${ARGS[@]}"
rc=$?

echo
echo "=========================================================="
echo " training ended with exit code $rc   $(date)"
[[ $rc -eq 137 || $rc -eq 9 ]] && echo " exit 137 = killed for lack of RAM: raise --mem (#SBATCH line)"
RUN_DIR=$(ls -td outputs/*/"$XPNAME"-* 2>/dev/null | head -1)
if [[ -n "$RUN_DIR" ]]; then
  echo " run folder : $REPO/$RUN_DIR"
  echo " to continue later: put the path of its last.ckpt in RESUME_CKPT, then sbatch again"
fi
echo "=========================================================="
exit $rc