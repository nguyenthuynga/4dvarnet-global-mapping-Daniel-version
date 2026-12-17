#!/bin/bash
# =============================================================================
# [FT 0] Fine-tune UNet3D, 1/4 degree, held-out loss, OSSE + OSE mixed, from the epoch-389 weights,
# with the "pairs" gradient loss on the OSE batches -- in one sbatch.
#
# SUBMIT (after `ssh slurm`, from the folder where this file is):
#   first free GPU among H200, A100, H100 (the cluster needs a GPU model per job, so one
#   copy is submitted per model; the first copy that starts cancels the others):
#     for g in h200 a100 h100; do sbatch --exclude=sl-mee-br-211,sl-mee-br-212 --gres=gpu:$g:1 training_4th_heldout_mixedOSSEnOSE_finetuneEp389_GradientLossPairsObs.sh; done
# FOLLOW:  squeue -u $USER
#          tail -f /Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/finetune_quarter_mixedOSSE_pairs_<jobid>.log
#          srun --jobid=<jobid> --overlap nvidia-smi        (live GPU type, memory, usage)
# STOP:    scancel <jobid>
#
# What it does, with no conda / cd / salloc / copy by hand:
#   1. environment: conda env 4dvarnet-gm, HOME outside the Kerberos /homes
#   2. GPU with less than 60 GB (A100 40 GB): 2+2 patches per step and one weight update
#      every 2 steps -> same 4+4 patches per update and same 2000 patches per epoch
#   3. asks Hydra which /SCRATCH files the config reads, and copies the missing ones
#      (tracks, masks, GLORYS) from /Odyssey to this node's /SCRATCH; deletes them at the end
#   4. fine-tunes:  python main.py xp=$XP   (the config holds the epoch-389 weights to start from)
#   If Slurm restarts the job (preemption, node failure), the fine-tune starts again from the
#   epoch-389 weights (a fine-tune cannot continue from its last.ckpt without restarting its schedule).
# =============================================================================
#SBATCH --partition=Odyssey_GPU
#SBATCH --account=odyssey
#SBATCH --qos=low
#SBATCH --gres=gpu:h100:1                             # default model; the for-loop above overrides it (a100, h100)
#SBATCH --cpus-per-task=8                            # 8 OSE + 8 OSSE data-loader workers + main process
#SBATCH --mem=96G                                     # [FT 2] 1/4 degree: 8 OSE track files (~31 GB) + 9 masks (~4 GB) in RAM + workers
#SBATCH --time=21-00:00:00                            # no limit on Odyssey_GPU / qos low; the job ends with the training
#SBATCH --requeue
#SBATCH --open-mode=append                            # a restarted job keeps writing in the same log
#SBATCH --chdir=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version

#SBATCH --job-name=tr4thgradpairs
#SBATCH --output=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/finetune_quarter_mixedOSSE_pairs_%j.log
XP=UNet3DTransformer-real-random_train20232025woAlg_heldout_mixOSSE_finetuneEp389_gradPairs

set -o pipefail          # NOT -u: conda's activate scripts use unset variables

# ------------------------------------------------------------------ settings --
REPO=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
TRAIN_ENV=4dvarnet-gm
CONDA_SH=/Odyssey/private/n23nguye/envs/nga/miniconda/etc/profile.d/conda.sh

# where the original files are on /Odyssey; each /SCRATCH file of the config is looked up
# by its file name in these folders, in this order
SRC_DIRS=(
  /Odyssey/public/data_challenge_2024/preprocessed_nga/mapping_2023_2025   # [FT 1] tracks + masks 1/4 (NOT the _8th folder:
                                                                           #        same file names, but the 1/8 grid)
  /Odyssey/public/glorys/reanalysis                                        # GLORYS 1/4 target
)

RESUME_CKPT=""   # "" = start from the weights written in the config (ckpt: ... epoch389). Keep it "" for this fine-tune.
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
# trap '[[ "$(cat "$LOCK/job" 2>/dev/null)" == "$SLURM_JOB_ID" ]] && rm -rf "$LOCK"' EXIT

COPIED=()   # [CLEAN 1] /SCRATCH files copied by this job: deleted when the job ends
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

# ----------------------------------------------------------------------- GPU --
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)
[[ -n "$GPU_INFO" ]] || fail "no GPU visible"
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "[gpu ] $GPU_INFO"
if (( GPU_MEM_MB < 60000 )); then
  echo "[gpu ] less than 60 GB: 2+2 patches per step, one weight update every 2 steps (same 4+4 per update)"
  # [FT 3] 1/4 mixed config: 4 OSE + 4 OSSE patches per step, 250 steps per epoch
  EXTRA_ARGS+=(datamodule.dl_kw.batch_size=2 datamodule.osse.dl_kw.batch_size=2
               ++trainer.accumulate_grad_batches=2 trainer.limit_train_batches=500)
               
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
grep -q "def pair_grad_mse" contrib/glorys12/real_random_heldoutloss.py \
  || fail "contrib/glorys12/real_random_heldoutloss.py has no 'pairs' gradient code (old version?)"   # [FT 5]
grep -q "def train_from_pretrained_model" contrib/glorys12/__init__.py \
  || fail "contrib/glorys12/__init__.py has no train_from_pretrained_model"                       # [FT 5]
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
  COPIED+=("$dst")     # [CLEAN 2] remember it, to delete it at the end   ([FT 4]: was missing)
done
for dst in "${NEEDED[@]}"; do [[ -f "$dst" ]] || fail "still missing after copy: $dst"; done
echo "[data] all files ready   $(date)"

# ---------------------------------------------- where to start the training --
# [FT 6] no automatic continuation after a Slurm restart: this fine-tune loads only the weights of
# its ckpt and starts a new schedule, so a restart starts again from the epoch-389 weights
[[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]] && echo "[note] job restarted by Slurm: the fine-tune starts again from the epoch-389 weights"
if [[ "$RESUME_CKPT" == "auto" ]]; then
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
  echo " checkpoints:"; ls -1 "$RUN_DIR"/*/checkpoints/*.ckpt 2>/dev/null | sed "s#^#   $REPO/#"   # [FT 6]
fi
echo "=========================================================="
exit $rc