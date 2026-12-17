#!/bin/bash
# =============================================================================
# Fine-tune UNet3D, 1/8 degree, held-out loss, OSSE + OSE mixed, from the weights of the config (ckpt:),
# for the test constellation instead of a random number of satellites -- in one sbatch:
#   OSE batches : SWOT + 6 nadirs in, loss on the 1 held-out nadir
#   OSSE batches: 7 nadirs + SWOT in, gap-free GLORYS 1/8 target
#
# BEFORE THE FIRST SUBMIT (once):
#   - the checkpoint of the config (ckpt:) must exist, under a name ModelCheckpoint did not write (the job checks it)
#   - put in the repo: contrib/glorys12/real_random_heldoutloss_OptionAlwayswithSWOTorNOT.py (always_input option;
#                      the old real_random_heldoutloss.py stays as it is)
#                      config/xp/UNet3DTransformer-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE_finetuneEp755_fixed7nadirsNSwot.yaml
#                      (with datamodule._target_ pointing at the file above; the job checks it)
#
# SUBMIT (after `ssh slurm`, from the folder where this file is):
#   first free GPU among H200, A100, H100 (the cluster needs a GPU model per job, so one
#   copy is submitted per model; the first copy that starts cancels the others):
#     for g in h200 a100 h100; do sbatch --gres=gpu:$g:1 training_8th_heldout_mixedOSSE_finetuneEp755_fixed7nadirsNSwot.sh; done
#   or one GPU model only (H200 by default, see the --gres line):
#     sbatch training_8th_heldout_mixedOSSE_finetuneEp755_fixed7nadirsNSwot.sh
#   (nodes 211 and 212 are excluded by the --exclude line below)
#   or on the GPU of an salloc you already hold:  bash training_8th_heldout_mixedOSSE_finetuneEp755_fixed7nadirsNSwot.sh
#   (it then prints to the terminal, and stops when the salloc ends: run it inside tmux)
# FOLLOW:  squeue -u $USER
#          tail -f /Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/finetune_8th_ep755_fixed7nadirsNSwot_<jobid>.log
#          srun --jobid=<jobid> --overlap nvidia-smi        (live GPU type, memory, usage)
# STOP:    scancel <jobid>
#
# What it does, with no conda / cd / salloc / copy by hand:
#   1. environment: conda env 4dvarnet-gm, HOME outside the Kerberos /homes
#   2. GPU with less than 60 GB (A100 40 GB): 1+1 patches per step and one weight update
#      every 2 steps -> same 2+2 patches per update and same 4000 patches per epoch
#   3. checks the code, the config, the checkpoint and the k settings before copying anything
#   4. asks Hydra which /SCRATCH files the config reads, and copies the missing ones
#      (tracks, masks, GLORYS) from /Odyssey to this node's /SCRATCH; deletes them at the end
#   5. fine-tunes:  python main.py xp=$XP   (the config holds the weights to start from)
#   If Slurm restarts the job (preemption, node failure), the fine-tune starts again from the
#   same weights (a fine-tune cannot continue from its last.ckpt without restarting its schedule).
# =============================================================================
#SBATCH --job-name=ft8_7SWOT
#SBATCH --partition=Odyssey_GPU
#SBATCH --account=odyssey
#SBATCH --qos=low
#SBATCH --gres=gpu:h200:1                             # default model; the for-loop above overrides it (a100, h100)
#SBATCH --exclude=sl-mee-br-211,sl-mee-br-212         # 211: stale NFS handle, 212: broken GPU
#SBATCH --cpus-per-task=24                            # 8 OSE + 8 OSSE data-loader workers + main process
#SBATCH --mem=200G                                    # host RAM: the 8 OSE track files (~125 GB) + 8 masks are held in RAM
#SBATCH --time=21-00:00:00                            # no limit on Odyssey_GPU / qos low; the job ends with the training
#SBATCH --requeue
#SBATCH --open-mode=append                            # a restarted job keeps writing in the same log
#SBATCH --chdir=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
#SBATCH --output=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/finetune_8th_ep755_fixed7nadirsNSwotOnlyOSE_%j.log

set -o pipefail          # NOT -u: conda's activate scripts use unset variables

# ------------------------------------------------------------------ settings --
REPO=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
XP=UNet3DTransformer-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE_finetuneEp755_fixed7nadirsNSwotOnlyOSE
# XP=UNet3DTransformer-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE_finetuneEp755_fixed7nadirsNSwot   # config/xp/$XP.yaml
PARENT_XP=UNet3DTransformer-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE
DM_FILE=contrib/glorys12/real_random_heldoutloss_OptionAlwayswithSWOTorNOT.py   # data module with the always_input option
TRAIN_ENV=4dvarnet-gm
CONDA_SH=/Odyssey/private/n23nguye/envs/nga/miniconda/etc/profile.d/conda.sh

# where the original files are on /Odyssey; each /SCRATCH file of the config is looked up
# by its file name in these folders, in this order
SRC_DIRS=(
  /Odyssey/public/data_challenge_2024/preprocessed_nga/mapping_2023_2025_8th   # tracks + masks 1/8 (NOT mapping_2023_2025:
                                                                               #   same file names, but the 1/4 grid)
  /Odyssey/public/glorys/reanalysis                                            # GLORYS 1/8 target
)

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
    echo "[lock] (if job $other is not training it, e.g. an salloc where it was killed: rm -rf $LOCK)"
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

# cancel the waiting copies only when started by sbatch: started with bash inside an salloc, the
# job name is the salloc's (e.g. "interactive"), and pending jobs of that name are not copies of this one
if scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -q "BatchFlag=1"; then
  waiting=$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t PENDING -o "%i" 2>/dev/null | grep -vx "$SLURM_JOB_ID" | paste -sd, -)
  if [[ -n "$waiting" ]]; then
    scancel ${waiting//,/ } && echo "[lock] cancelled the copies waiting for other GPU models: $waiting"
  fi
else
  echo "[note] not started by sbatch: runs inside allocation ${SLURM_JOB_ID:-?} and stops when it ends (use tmux)"
fi

# ----------------------------------------------------------------------- GPU --
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)
[[ -n "$GPU_INFO" ]] || fail "no GPU visible"
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "[gpu ] $GPU_INFO"
if (( GPU_MEM_MB < 60000 )); then
  echo "[gpu ] less than 60 GB: 1+1 patches per step, one weight update every 2 steps (same 2+2 per update)"
  EXTRA_ARGS+=(datamodule.dl_kw.batch_size=1 datamodule.osse.dl_kw.batch_size=1
               ++trainer.accumulate_grad_batches=2 trainer.limit_train_batches=2000)
fi

cd "$REPO" || fail "cannot cd to $REPO"
source "$CONDA_SH" || fail "cannot source $CONDA_SH"
conda activate "$TRAIN_ENV" && [[ "$CONDA_DEFAULT_ENV" == "$TRAIN_ENV" ]] || fail "conda activate $TRAIN_ENV FAILED"
echo "python: $(command -v python)"
git log -1 --format="code: %h %ad %s" --date=short 2>/dev/null

# ----------------------------------------------------------- pre-flight code --
if [[ ! -f "config/xp/$XP.yaml" ]]; then
  ls config/xp/ | grep -i "fixed7nadirsNSwot" | sed 's/^/  found: config\/xp\//'
  fail "config/xp/$XP.yaml not found: set XP= (settings, top of this file) to the right name, without .yaml"
fi
[[ -f "config/xp/$PARENT_XP.yaml" ]] || fail "parent config config/xp/$PARENT_XP.yaml not found in $REPO"
[[ -f "$DM_FILE" ]] || fail "$DM_FILE not found in $REPO"
grep -q "class MixedOsseOseDataModule" "$DM_FILE" || fail "$DM_FILE has no MixedOsseOseDataModule"
grep -q "always_input" "$DM_FILE" || fail "$DM_FILE has no always_input option"
grep -q "def train_from_pretrained_model" contrib/glorys12/__init__.py \
  || fail "contrib/glorys12/__init__.py has no train_from_pretrained_model"

# ------------------------------------- config: checkpoint, k settings, /SCRATCH files --
CFG_DUMP=$(mktemp)
python main.py "xp=$XP" --cfg job > "$CFG_DUMP" 2> "$CFG_DUMP.err" \
  || { cat "$CFG_DUMP" "$CFG_DUMP.err"; fail "Hydra could not build config $XP"; }
XPNAME=$(awk '/^xpname:/{print $2; exit}' "$CFG_DUMP")
CFG_CKPT=$(awk '/^ckpt:/{print $2; exit}' "$CFG_DUMP")
CFG_PATH=$(awk '/^config_path:/{print $2; exit}' "$CFG_DUMP")
echo
echo "[cfg ] xpname: $XPNAME"
echo "[cfg ] weights from: $CFG_CKPT"
[[ -f "$CFG_CKPT" ]] || fail "checkpoint not found: $CFG_CKPT (the ckpt: line of the config)"
[[ -f "$CFG_PATH" ]] || fail "config_path not found: $CFG_PATH (the .hydra/config.yaml of the run that wrote the checkpoint)"
python -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu', weights_only=True)['state_dict']" "$CFG_CKPT" \
  || fail "cannot read the weights of $CFG_CKPT (loaded as train_from_pretrained_model does)"

# print what the run will use; stop if always_input does not point at the SWOT file;
# list the files the run reads: OSE tracks, OSSE masks, OSSE GLORYS target
# (datamodule.input_da.tgt_path / inp_path are leftovers of the base config, ignored by load_real_satellites: not copied)
NEED_LIST=$(mktemp)
python - "$CFG_DUMP" "$NEED_LIST" <<'EOF'
import sys
from omegaconf import OmegaConf
c = OmegaConf.load(sys.argv[1])
dm, o = c.datamodule, c.datamodule.osse
sats, masks = list(dm.input_da.sat_paths), list(o.input_da.mask_paths)
fixed = list(dm.get("always_input") or [])
print(f"[cfg ] OSE : k {dm.k_min}-{dm.k_max} of {len(sats)} sources, always in the input: "
      + (", ".join(sats[i].split("/")[-1] for i in fixed) or "none"))
print(f"[cfg ] OSSE: k {o.k_min}-{o.k_max} of {len(masks)} masks: "
      + " ".join(p.split("/")[-1].split("_")[1] for p in masks))
print(f"[cfg ] lr {c.model.opt_fn.lr}, max_epochs {c.trainer.max_epochs}")
print(f"[cfg ] datamodule: {dm._target_}")
if any("SWOT" not in sats[i] for i in fixed):
    sys.exit("!!! always_input does not point at the SWOT file of sat_paths")
# the datamodule class must know always_input: an older file would silently ignore it
mod_file = dm._target_.rsplit(".", 1)[0].replace(".", "/") + ".py"
try:
    has_option = "always_input" in open(mod_file).read()
except OSError:
    sys.exit(f"!!! datamodule._target_ points to {mod_file}, which does not exist")
if fixed and not has_option:
    sys.exit(f"!!! always_input is set but {mod_file} has no always_input option (it would be ignored): "
             "set datamodule._target_ to contrib.glorys12.real_random_heldoutloss_OptionAlwayswithSWOTorNOT.MixedOsseOseDataModule")
open(sys.argv[2], "w").write("\n".join(sats + masks + [o.input_da.tgt_path]) + "\n")
EOF
[[ $? -eq 0 ]] || fail "config check failed (see above)"

mapfile -t NEEDED < "$NEED_LIST"
rm -f "$CFG_DUMP" "$CFG_DUMP.err" "$NEED_LIST"
[[ ${#NEEDED[@]} -gt 0 ]] || fail "no input file found in the config"
echo "[data] the run reads ${#NEEDED[@]} files on /SCRATCH (OSE tracks, OSSE masks, GLORYS 1/8)"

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
  COPIED+=("$dst")     # deleted at the end of the job
done
for dst in "${NEEDED[@]}"; do [[ -f "$dst" ]] || fail "still missing after copy: $dst"; done
echo "[data] all files ready   $(date)"

[[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]] && echo "[note] job restarted by Slurm: the fine-tune starts again from the config's weights"

# --------------------------------------------------------------------- train --
ARGS=("xp=$XP" "${EXTRA_ARGS[@]}")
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
  echo " checkpoints (evaluate with norm=train):"
  ls -1 "$RUN_DIR"/*/checkpoints/*.ckpt 2>/dev/null | sed "s#^#   $REPO/#"
fi
echo "=========================================================="
exit $rc