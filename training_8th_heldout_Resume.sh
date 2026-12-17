#!/bin/bash
# =============================================================================
# Continue training UNet3D, 1/8 degree, held-out loss, OSSE + OSE mixed -- in one sbatch.
#
# SUBMIT (after `ssh slurm`, from the folder where this file is):
#   first free GPU among H200, A100, H100 (the cluster needs a GPU model per job, so one
#   copy is submitted per model; the first copy that starts cancels the others):
#     for g in h200 a100 h100; do sbatch --gres=gpu:$g:1 training_8th_heldout_mixedOSSE.sh; done
#   or one GPU model only (H200 by default, see the --gres line):
#     sbatch training_8th_heldout_mixedOSSE.sh
# FOLLOW:  squeue -u $USER
#          tail -f /Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/train_8th_mixedOSSE_heldout_<jobid>.log
#          srun --jobid=<jobid> --overlap nvidia-smi        (live GPU type, memory, usage)
# STOP:    scancel <jobid>
#
# What it does, with no conda / cd / salloc / copy by hand:
#   1. environment: conda env 4dvarnet-gm, HOME outside the Kerberos /homes
#   2. GPU with less than 60 GB (A100 40 GB): 1+1 patches per step and one weight update
#      every 2 steps -> same 2+2 patches per update and same 4000 patches per epoch
#   3. asks Hydra which /SCRATCH files the config reads, and copies the missing ones
#      (tracks, masks, GLORYS) from /Odyssey to this node's /SCRATCH
#   4. trains:  python main.py xp=$XP   (the _resume config holds the checkpoint to start from)
#   If Slurm restarts the job (preemption, node failure), it continues from the newest
#   last.ckpt of this run instead of starting again from the config's checkpoint.
# =============================================================================
#SBATCH --job-name=train8th_heldout
#SBATCH --partition=Odyssey_GPU
#SBATCH --account=odyssey
#SBATCH --qos=low
#SBATCH --gres=gpu:h100:1                             # default model; the for-loop above overrides it (a100, h100)
#SBATCH --cpus-per-task=24                            # 8 OSE + 8 OSSE data-loader workers + main process
#SBATCH --mem=200G                                    # host RAM: the 8 OSE track files (~125 GB) + 9 masks (~14 GB) are held in RAM
#SBATCH --time=21-00:00:00                            # no limit on Odyssey_GPU / qos low; the job ends with the training
#SBATCH --requeue
#SBATCH --open-mode=append                            # a restarted job keeps writing in the same log
#SBATCH --chdir=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
#SBATCH --output=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/train_8th_heldout_resume_%j.log

set -o pipefail          # NOT -u: conda's activate scripts use unset variables

# ------------------------------------------------------------------ settings --
REPO=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
XP=UNet3DTransformer-real-random_train20232025woAlg_8thresolution_HeldOutTarget_resume #UNet3DTransformer-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE_resume
TRAIN_ENV=4dvarnet-gm
CONDA_SH=/Odyssey/private/n23nguye/envs/nga/miniconda/etc/profile.d/conda.sh

# where the original files are on /Odyssey; each /SCRATCH file of the config is looked up
# by its file name in these folders, in this order
SRC_DIRS=(
  /Odyssey/public/data_challenge_2024/preprocessed_nga/mapping_2023_2025_8th   # tracks + masks 1/8
  /Odyssey/public/glorys/reanalysis                                            # GLORYS 1/8 target
)

RESUME_CKPT=""   # ""   = start from the checkpoint written in the config (ckpt: ... epoch377)
                 # auto = continue from the newest last.ckpt of this run (after a crash or scancel)
                 # or a full path to a .ckpt
EXTRA_ARGS=()    # optional extra Hydra overrides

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

# ------------------------------- one copy per GPU model: the first to start wins --
# A lock on /Odyssey (shared by all nodes) lets only one copy train; the winner cancels
# the copies of this job (same job name) still waiting for another GPU model.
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
trap '[[ "$(cat "$LOCK/job" 2>/dev/null)" == "$SLURM_JOB_ID" ]] && rm -rf "$LOCK"' EXIT
waiting=$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t PENDING -o "%i" 2>/dev/null | grep -vx "$SLURM_JOB_ID" | paste -sd, -)
if [[ -n "$waiting" ]]; then
  scancel ${waiting//,/ } && echo "[lock] cancelled the copies waiting for other GPU models: $waiting"
fi

# ----------------------------------------------------------------------- GPU --
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)
[[ -n "$GPU_INFO" ]] || fail "no GPU visible"
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "[gpu ] $GPU_INFO"
if (( GPU_MEM_MB < 60000 )); then
  echo "[gpu ] less than 60 GB: 1+1 patches per step, one weight update every 2 steps (same 2+2 per update)"
  EXTRA_ARGS+=(datamodule.dl_kw.batch_size=2 ++trainer.accumulate_grad_batches=2 trainer.limit_train_batches=2000)
               
fi

cd "$REPO" || fail "cannot cd to $REPO"
source "$CONDA_SH" || fail "cannot source $CONDA_SH"
conda activate "$TRAIN_ENV" && [[ "$CONDA_DEFAULT_ENV" == "$TRAIN_ENV" ]] || fail "conda activate $TRAIN_ENV FAILED"
echo "python: $(command -v python)"
git log -1 --format="code: %h %ad %s" --date=short 2>/dev/null

# ----------------------------------------------------------- pre-flight code --
[[ -f "config/xp/$XP.yaml" ]] || fail "config/xp/$XP.yaml not found in $REPO"
grep -q "class MixedOsseOseDataModule" contrib/glorys12/real_random_heldoutloss.py \
  || fail "contrib/glorys12/real_random_heldoutloss.py has no MixedOsseOseDataModule (old version?)"
if [[ -n "$RESUME_CKPT" && "$RESUME_CKPT" != "auto" ]]; then
  [[ -f "$RESUME_CKPT" ]] || fail "RESUME_CKPT not found: $RESUME_CKPT"
fi

# --------------------------------------- which /SCRATCH files does the run read? --
CFG_DUMP=$(mktemp)
python main.py "xp=$XP" --cfg job > "$CFG_DUMP" 2>&1 || { cat "$CFG_DUMP"; fail "Hydra could not build config $XP"; }
XPNAME=$(awk '/^xpname:/{print $2; exit}' "$CFG_DUMP")
CFG_CKPT=$(awk '/^ckpt:/{print $2; exit}' "$CFG_DUMP")
mapfile -t NEEDED < <(grep -o "/SCRATCH/[^ \"']*\.nc" "$CFG_DUMP" | sort -u)
rm -f "$CFG_DUMP"
echo
echo "[cfg ] xpname: $XPNAME"
echo "[cfg ] ckpt in config: ${CFG_CKPT:-none}"
echo "[data] the config reads ${#NEEDED[@]} files on /SCRATCH"

declare -A SRC
need=0; missing=0
for dst in "${NEEDED[@]}"; do
  name=$(basename "$dst"); src=""
  for d in "${SRC_DIRS[@]}"; do
    [[ -f "$d/$name" ]] && { src="$d/$name"; break; }
  done
  if [[ -z "$src" ]]; then
    if [[ -f "$dst" ]]; then echo "  [have] $dst (no source found to compare, kept as is)"; continue; fi
    echo "  NOT FOUND in SRC_DIRS: $name"; missing=1; continue
  fi
  SRC[$dst]=$src
  if [[ ! -f "$dst" || $(stat -c %s "$src") -ne $(stat -c %s "$dst") ]]; then
    need=$(( need + $(stat -c %s "$src") ))
  fi
done
[[ $missing -eq 0 ]] || fail "add the folder holding the files above to SRC_DIRS"

if [[ $need -gt 0 ]]; then
  mkdir -p /SCRATCH/$USER || fail "cannot create /SCRATCH/$USER on $(hostname)"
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
done
for dst in "${NEEDED[@]}"; do [[ -f "$dst" ]] || fail "still missing after copy: $dst"; done
echo "[data] all files ready   $(date)"

# ---------------------------------------------- where to start the training --
if [[ "$RESUME_CKPT" == "auto" || "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then
  LAST=$(ls -t outputs/*/"$XPNAME"-*/*/checkpoints/last.ckpt 2>/dev/null | head -1)
  if [[ -n "$LAST" ]]; then
    RESUME_CKPT="$REPO/$LAST"
  elif [[ "$RESUME_CKPT" == "auto" ]]; then
    fail "RESUME_CKPT=auto but no last.ckpt in outputs/*/$XPNAME-*/"
  fi
fi
[[ "$RESUME_CKPT" == "auto" ]] && RESUME_CKPT=""
if [[ -n "$RESUME_CKPT" ]]; then
  echo "[ckpt] starting from: $RESUME_CKPT"
else
  echo "[ckpt] starting from the config's checkpoint: ${CFG_CKPT:-none (new training)}"
fi

# --------------------------------------------------------------------- train --
ARGS=("xp=$XP")
[[ -n "$RESUME_CKPT" ]] && ARGS+=("ckpt='$RESUME_CKPT'")
ARGS+=("${EXTRA_ARGS[@]}")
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
  echo " to continue: set RESUME_CKPT=auto in this file, then sbatch again"
fi
echo "=========================================================="
exit $rc