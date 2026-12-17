#!/bin/bash
# =============================================================================
# Train 4DVarNet-3D from scratch, 1/8 degree, held-out loss, OSE + OSSE mixed, patch 256 -- in one sbatch:
#   config  config/xp/FDVarNet3D-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE.yaml
#   each step: 1 OSE patch (held-out target) + 1 OSSE patch (gap-free GLORYS 1/8 target)
#
# BEFORE THE FIRST SUBMIT (once), put in the repo:
#   config/xp/FDVarNet3D-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE.yaml
#   contrib/glorys12/fdvarnet_heldout_mix.py   (class Lit4dVarNetHeldoutMix; the other files stay as they are)
#
# SUBMIT (after `ssh slurm`, from the folder where this file is):
#   first free GPU among H200 and H100 (the cluster needs a GPU model per job, so one copy is
#   submitted per model; the first copy that starts cancels the other one):
#     for g in h200 h100; do sbatch --gres=gpu:$g:1 training_8th_4DVarNet3D_heldout_mixedOSSE.sh; done
#   or H200 only (the --gres line below):
#     sbatch training_8th_4DVarNet3D_heldout_mixedOSSE.sh
#   (nodes 211 and 212 are excluded by the --exclude line below)
# FOLLOW:  squeue -u $USER
#          tail -f /Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/train_8th_4DVarNet3D_mixOSSE_<jobid>.log
#          srun --jobid=<jobid> --overlap nvidia-smi        (GPU type, memory, usage)
# STOP:    scancel <jobid>
# CONTINUE a run that stopped (time limit, crash, scancel): set RESUME_DIR (settings below) to its
#          run folder and submit again; it continues from that folder's last.ckpt, in the same folder.
#
# What it does, with no conda / cd / copy by hand:
#   1. environment: conda env 4dvarnet-gm, HOME outside the Kerberos /homes
#   2. checks the code and the config (1/8 files, same patch for OSE and OSSE, 1/8 norm_stats)
#      before copying anything
#   3. asks Hydra which /SCRATCH files the config reads (8 tracks, 9 masks, GLORYS 1/8), copies the
#      missing ones from /Odyssey to this node's /SCRATCH, and deletes these copies when the job ends
#   4. trains:  python main.py xp=$XP   ->  run folder outputs/<date>/<xpname>-<time>-job<jobid>
#   If Slurm restarts the job (preemption, node failure), training continues from the last.ckpt of
#   that run folder (weights, optimizer, LR schedule, epoch), in the same folder.
# =============================================================================
#SBATCH --job-name=fdv8_mix
#SBATCH --partition=Odyssey_GPU
#SBATCH --account=odyssey
#SBATCH --qos=low
#SBATCH --gres=gpu:h200:1                             # default model; the for-loop above overrides it (h100)
#SBATCH --exclude=sl-mee-br-211,sl-mee-br-212         # 211: stale NFS handle, 212: broken GPU
#SBATCH --cpus-per-task=24                            # 8 OSE + 8 OSSE data-loader workers + main process
#SBATCH --mem=200G                                    # host RAM: the 8 OSE track files (~125 GB) + 9 masks are held in RAM
#SBATCH --time=40-00:00:00                            # longer training: continue with RESUME_DIR
#SBATCH --requeue
#SBATCH --open-mode=append                            # a restarted job keeps writing in the same log
#SBATCH --chdir=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
#SBATCH --output=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/train_8th_4DVarNet3D_mixOSSE_%j.log

set -o pipefail          # NOT -u: conda's activate scripts use unset variables

# ------------------------------------------------------------------ settings --
REPO=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
XP=FDVarNet3D-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE   # config/xp/$XP.yaml
PARENT_XP=FDVarNet_3D-real-random_train20232025woAlg                              # its parent (1/4 degree 4DVarNet-3D run)
LIT_FILE=contrib/glorys12/fdvarnet_heldout_mix.py                                 # class Lit4dVarNetHeldoutMix
TRAIN_ENV=4dvarnet-gm
CONDA_SH=/Odyssey/private/n23nguye/envs/nga/miniconda/etc/profile.d/conda.sh

RESUME_DIR=""    # empty: new training. To continue a run that stopped: its run folder, e.g.
                 # outputs/2026-12-15/Resolution8th_4DVarNet3D_size256_bs1n1_mixed_OSSEgapfree_OSEheldout-09-30-12-job93600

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
    scancel ${waiting//,/ } && echo "[lock] cancelled the copies waiting for another GPU model: $waiting"
  fi
else
  echo "[note] not started by sbatch: runs inside allocation ${SLURM_JOB_ID:-?} and stops when it ends (use tmux)"
fi

# ----------------------------------------------------------------------- GPU --
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)
[[ -n "$GPU_INFO" ]] || fail "no GPU visible"
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "[gpu ] $GPU_INFO"
(( GPU_MEM_MB < 70000 )) && echo "[gpu ] WARNING: less than 70 GB; this run is sized for H100 / H200 (1+1 patches of 256)"

cd "$REPO" || fail "cannot cd to $REPO"
source "$CONDA_SH" || fail "cannot source $CONDA_SH"
conda activate "$TRAIN_ENV" && [[ "$CONDA_DEFAULT_ENV" == "$TRAIN_ENV" ]] || fail "conda activate $TRAIN_ENV FAILED"
echo "python: $(command -v python)"
git log -1 --format="code: %h %ad %s" --date=short 2>/dev/null

# ----------------------------------------------------------- pre-flight code --
if [[ ! -f "config/xp/$XP.yaml" ]]; then
  ls config/xp/ | grep -i "FDVarNet" | sed 's/^/  found: config\/xp\//'
  fail "config/xp/$XP.yaml not found: set XP= (settings, top of this file) to the right name, without .yaml"
fi
[[ -f "config/xp/$PARENT_XP.yaml" ]] || fail "parent config config/xp/$PARENT_XP.yaml not found in $REPO"
[[ -f "$LIT_FILE" ]] || fail "$LIT_FILE not found in $REPO (put fdvarnet_heldout_mix.py in contrib/glorys12/)"
grep -q "class Lit4dVarNetHeldoutMix" "$LIT_FILE" || fail "$LIT_FILE has no class Lit4dVarNetHeldoutMix"
grep -q "class MixedOsseOseDataModule" contrib/glorys12/real_random_heldoutloss.py \
  || fail "contrib/glorys12/real_random_heldoutloss.py has no MixedOsseOseDataModule"
python -c "import contrib.glorys12.fdvarnet_heldout_mix" || fail "cannot import $LIT_FILE (error above)"

# -------------------------------------------------- config and /SCRATCH files --
CFG_DUMP=$(mktemp)
python main.py "xp=$XP" --cfg job > "$CFG_DUMP" 2> "$CFG_DUMP.err" \
  || { cat "$CFG_DUMP" "$CFG_DUMP.err"; fail "Hydra could not build config $XP"; }
XPNAME=$(awk '/^xpname:/{print $2; exit}' "$CFG_DUMP")
echo
echo "[cfg ] xpname: $XPNAME"

# print what the run will use; stop on a silent mismatch (1/4 file, OSE/OSSE patch, norm_stats);
# list the files the run reads: OSE tracks, OSSE masks, OSSE GLORYS target
# (datamodule.input_da.tgt_path / inp_path are leftovers of the base config, ignored by load_real_satellites: not copied)
NEED_LIST=$(mktemp)
python - "$CFG_DUMP" "$NEED_LIST" <<'EOF'
import os, sys
from omegaconf import OmegaConf
c = OmegaConf.load(sys.argv[1])
dm, o, t = c.datamodule, c.datamodule.osse, c.trainer
sats, masks, tgt = list(dm.input_da.sat_paths), list(o.input_da.mask_paths), o.input_da.tgt_path
p_ose, p_osse = dict(dm.xrds_kw.train.patch_dims), dict(o.xrds_kw.train.patch_dims)
std = float(dm.norm_stats.train[1])
print(f"[cfg ] model     : {c.model._target_}  (w_mse {c.model.w_mse}, w_grad_mse {c.model.w_grad_mse}, w_prior {c.model.w_prior})")
print(f"[cfg ] datamodule: {dm._target_}  (target_mode {dm.get('target_mode')})")
print(f"[cfg ] OSE : k {dm.k_min}-{dm.k_max} of {len(sats)} tracks, patch {p_ose}, batch {dm.dl_kw.batch_size}")
print(f"[cfg ] OSSE: k {o.k_min}-{o.k_max} of {len(masks)} masks, patch {p_osse}, batch {o.dl_kw.batch_size}, "
      f"target {tgt.split('/')[-1]}")
print(f"[cfg ] norm_stats train std {std:.4f}, precision {t.precision}, {t.limit_train_batches} steps/epoch, "
      f"max_epochs {t.max_epochs}, lr {c.model.opt_fn.lr}")
err = []
not8 = [p for p in sats + masks if "/mapping_2023_2025_8th/" not in p]
if not8:
    err.append("not in a mapping_2023_2025_8th folder (1/4 file?): " + " ".join(not8))
if "_8th_" not in tgt:
    err.append(f"OSSE target is not the GLORYS 1/8 file: {tgt}")
if p_ose != p_osse:
    err.append(f"OSE patch {p_ose} differs from OSSE patch {p_osse}")
if abs(std - 0.0451) > 0.005:
    err.append(f"norm_stats.train std {std:.4f} is not the 1/8 value 0.0451 of the yaml")
if dm.get("target_mode") != "heldout":
    err.append(f"datamodule.target_mode is {dm.get('target_mode')}, not heldout")
mod_file = c.model._target_.rsplit(".", 1)[0].replace(".", "/") + ".py"
if not os.path.isfile(mod_file):
    err.append(f"model._target_ points to {mod_file}, which does not exist")
if err:
    sys.exit("!!! " + "\n!!! ".join(err))
open(sys.argv[2], "w").write("\n".join(sats + masks + [tgt]) + "\n")
EOF
[[ $? -eq 0 ]] || fail "config check failed (see above)"

mapfile -t NEEDED < "$NEED_LIST"
rm -f "$CFG_DUMP" "$CFG_DUMP.err" "$NEED_LIST"
[[ ${#NEEDED[@]} -gt 0 ]] || fail "no input file found in the config"
echo "[data] the run reads ${#NEEDED[@]} files on /SCRATCH (OSE tracks, OSSE masks, GLORYS 1/8)"

# --------------------------------- continue a run (Slurm restart or RESUME_DIR) --
# done before the copy, so a wrong RESUME_DIR stops the job before anything is copied
RUN_DIR_NEW='outputs/${now:%Y-%m-%d}/${xpname}-${now:%H-%M-%S}-job'"$SLURM_JOB_ID"   # resolved by Hydra
ARGS=("xp=$XP" "${EXTRA_ARGS[@]}")
if [[ -z "$RESUME_DIR" && "${SLURM_RESTART_COUNT:-0}" -gt 0 ]]; then
  RESUME_DIR=$(ls -td outputs/*/"$XPNAME"-*-job"$SLURM_JOB_ID" 2>/dev/null | head -1)   # folder of the 1st attempt
  AUTO_RESUME=1
fi
LAST=""
if [[ -n "$RESUME_DIR" ]]; then
  RESUME_DIR=${RESUME_DIR%/}
  [[ "$RESUME_DIR" == /* ]] || RESUME_DIR="$REPO/$RESUME_DIR"
  LAST=$(ls -t "$RESUME_DIR"/*/checkpoints/last.ckpt 2>/dev/null | head -1)
  if [[ -z "$LAST" && -z "$AUTO_RESUME" ]]; then
    fail "RESUME_DIR: no */checkpoints/last.ckpt in $RESUME_DIR"
  fi
fi
if [[ -n "$LAST" ]]; then
  ARGS+=("ckpt=$LAST" "hydra.run.dir=$RESUME_DIR")
  echo "[run ] continues from $LAST (same folder)"
else
  [[ -n "$AUTO_RESUME" ]] && echo "[run ] job restarted by Slurm, but no last.ckpt yet: training starts again from scratch"
  ARGS+=("hydra.run.dir=$RUN_DIR_NEW")
fi

# ----------------------------------------------------------- copy to /SCRATCH --
declare -A SRC
need=0; missing=0
for dst in "${NEEDED[@]}"; do
  name=$(basename "$dst"); src=""
  for d in "${SRC_DIRS[@]}"; do
    [[ -f "$d/$name" ]] && { src="$d/$name"; break; }
  done
  if [[ -z "$src" ]]; then
    if [[ -f "$dst" ]]; then echo "  [have] $dst (no source found to compare, kept as is)"; continue; fi
    echo "  NOT FOUND in SRC_DIRS: $name    (to find it: find /Odyssey/public -name '$name')"; missing=1; continue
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

# --------------------------------------------------------------------- train --
echo
echo "[run ] python main.py ${ARGS[*]}"
python main.py "${ARGS[@]}"
rc=$?

echo
echo "=========================================================="
echo " training ended with exit code $rc   $(date)"
[[ $rc -eq 137 || $rc -eq 9 ]] && echo " exit 137 = killed for lack of RAM: raise --mem (#SBATCH line)"
RUN_DIR=${LAST:+$RESUME_DIR}
[[ -n "$RUN_DIR" ]] || RUN_DIR=$(ls -td "$REPO"/outputs/*/"$XPNAME"-*-job"$SLURM_JOB_ID" 2>/dev/null | head -1)
if [[ -n "$RUN_DIR" ]]; then
  echo " run folder : $RUN_DIR   (to continue it later: RESUME_DIR=$RUN_DIR)"
  echo " checkpoints (evaluate with norm=train):"
  ls -1 "$RUN_DIR"/*/checkpoints/*.ckpt 2>/dev/null | sed "s#^#   #"
fi
echo "=========================================================="
exit $rc