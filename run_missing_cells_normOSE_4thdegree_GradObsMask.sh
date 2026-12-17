#!/bin/bash
# =============================================================================
# Inference + evaluation (2024 test, 7 nadirs + SWOT) of the UNet3D trained on OSSE with the fixed
# 7 nadirs + SWOT constellation, 1/4 degree, normalised with the OSE input's own mean/std ("self").
#
# SUBMIT (after `ssh slurm`, from the repo folder):
#   first free GPU among H200, A100, H100 (one copy per GPU model; the first copy that starts
#   cancels the others still waiting):
#     for g in h200 a100 h100; do sbatch --gres=gpu:$g:1 run_missing_cells_normOSE_4thdegree.sh; done
#   or one GPU model only (A100 by default, see the --gres line):
#     sbatch run_missing_cells_normOSE_4thdegree.sh
#   or on the GPU of an salloc you hold (inside tmux):  bash run_missing_cells_normOSE_4thdegree.sh
#   (nodes 211 and 212 are excluded by the --exclude line below)
# FOLLOW:  squeue -u $USER
#          tail -f /Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/infe4thnormOSE_trainedfix7nadirsNSWOT_<jobid>.log
#
# What it does:
#   1. only one copy runs (lock on /Odyssey); it cancels the copies waiting for another GPU model
#   2. copies the input track file from /Odyssey to this node's /SCRATCH if it is not there yet,
#      checks it is on the 1/4 degree grid, and deletes the copy when the job ends
#   3. inference (inferring.py) then the evaluation notebook (copy of the template's code), as before
# A job whose output and evaluation already exist is skipped; launch again after a crash.
# =============================================================================
#SBATCH --job-name=inf4Pairloss
#SBATCH --partition=Odyssey_GPU
#SBATCH --account=odyssey
#SBATCH --qos=low
#SBATCH --gres=gpu:a100:1                             # default model; the for-loop above overrides it (h200, h100)
#SBATCH --exclude=sl-mee-br-211,sl-mee-br-212         # 211: stale NFS handle, 212: broken GPU
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --chdir=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
#SBATCH --output=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/infe4thnormOSE_GradPairLoss_%j.log

# ---- [SAFE 2] runs as is with sbatch: no conda activate, no kinit needed ----------
# The job runs on a compute node that does not get your Kerberos ticket, so /homes can be
# unreadable there ("Key has expired"). Keep conda/jupyter/python settings and caches out of /homes.
export HOME=/Odyssey/private/n23nguye/home_batch
mkdir -p "$HOME"
export PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/homes/' | paste -sd: -)

set -o pipefail          # NOT -u: conda's MKL activate script uses unset vars
                         # NOT -e: one failed job must not kill the batch

ONLY="${1:-}"            # optional filter on the job name

# ---------------------------------------------------------------- paths -----
REPO=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
INFER=$REPO/inference
OUTDIR=$INFER/outputs
NB_DIR=/Odyssey/private/n23nguye/2023a_SSH_mapping_OSE/Notebooks
TEMPLATE=evaluation_2024_with_without_lwe_MaskMiost_TrainOSSEFix4Nadirs_Test4Nadirs_Unet.ipynb

TRAIN_ENV=4dvarnet-gm    # inference
EVAL_ENV=dc              # notebooks

# ------------------------------------------------------- inference knobs ----
PATCH_2D=15-720-1440     # UNet2D
PATCH_BIG=15-512-512     # UNet3D, 4DVarNet-2D, 4DVarNet-3D
STRIDE=1-208-232

PERIOD_FROM=2023-12-01
PERIOD_TO=2025-01-31
ENS_SIZE=10
ENS_NOISE=0.2

# ------------------------------------------------------------ checkpoints ---
#UNet 3D 1/4th resolution, trained on OSSE (GLORYS12) with the fixed 7 nadirs + SWOT constellation, gap-free target
# CKPT_3D="/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/outputs/2026-12-11/UNet3DTransformer_OSSE_fixed7nadirsNSWOT__4thdegree_GAPFREEtarget_bs8-10-41-20/UNet3DTransformer_OSSE_fixed7nadirsNSWOT_GAPFREEtarget/checkpoints/val_mse0p55811-epoch587.ckpt"
# CFG_3D="/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/outputs/2026-12-11/UNet3DTransformer_OSSE_fixed7nadirsNSWOT__4thdegree_GAPFREEtarget_bs8-10-41-20/.hydra/config.yaml"

###Pair mse gradient loss (gradient on Observation instead of the default version where gradient is valid only on 3*3 cube)
CKPT_3D="/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/outputs/2026-12-04/FinetuneEp389_gradPairs_UNet3DTransformer_bs4n4_mixed_OSSEgapfree_OSEheldout_7nadirNSwot_train20232025withoutAlg_lr1e-5-16-12-03/UNet3DTransformer-real-random_train20232025woAlg_heldout_mixOSSE_finetuneEp389_gradPairs/checkpoints/val_mse354732-epoch008.ckpt"
CFG_3D="/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/outputs/2026-12-04/FinetuneEp389_gradPairs_UNet3DTransformer_bs4n4_mixed_OSSEgapfree_OSEheldout_7nadirNSwot_train20232025withoutAlg_lr1e-5-16-12-03/.hydra/config.yaml"

# ------------------------------------------------------- test constellations -
# [COPY] the input is read from this node's /SCRATCH; if it is not there yet it is copied from the
# first SRC_DIRS folder that has a file of that name, and deleted at the end of the job.
# 1/4 degree only: the 1/8 folders (mapping_2023_2025_8th...) hold files with the SAME names on another grid.
DATA=/SCRATCH/n23nguye/mapping_2023_2025            # standard input (LWE-corrected), as the other table cells
IN_7NS="$DATA/alongtrack_S7nadirsNswotKarinWithLweRemoved_real_2023-01-01_2025-07-31.nc"
SRC_DIRS=(
  /Odyssey/public/data_challenge_2024/preprocessed_nga/mapping_2023_2025
  /Odyssey/public/data_challenge_2024/preprocessed_nga/mapping_2023_2025_combinednadirs
)
EXPECT_LON=1440          # [GRID] the input must be on the 1/4 degree grid (1/8 degree has 2880)

# ------------------------------- the jobs: name|ckpt|cfg|input|patch|norm ---
JOBS=(
  "UNet3D_OSSE_MSEGradientOnObservation_GradPair_normOSE_Test7nadirsNSWOT|$CKPT_3D|$CFG_3D|$IN_7NS|$PATCH_BIG|self"
)


# =============================================================================
# ENGINE - as in run_missing_cells.sh, run_missing_cells_normtrain.sh and run_infer_eval_8th.sh,
# plus [LOCK], [COPY], [CLEAN] and [GRID]. Job line: name|checkpoint|config|input[|patch|norm]
# (with only 4 fields, patch = $PATCH and norm = train if USE_TRAIN_NORM=1, else self)
# =============================================================================
ONLY="${ONLY:-${1:-}}"   # optional filter on the job name:  sbatch <script> <part of a name>

# keep only the jobs matching the filter (if any)
SEL=()
for job in "${JOBS[@]}"; do
  IFS='|' read -r NAME _ <<< "$job"
  [[ -z "$ONLY" || "$NAME" == *"$ONLY"* ]] && SEL+=("$job")
done
if [[ ${#SEL[@]} -eq 0 ]]; then
  echo "no job name contains '$ONLY' - nothing to do."; exit 1
fi

# [SAFE 2] conda from its explicit path: nothing to activate before sbatch
source /Odyssey/private/n23nguye/envs/nga/miniconda/etc/profile.d/conda.sh

# [SAFE 3] activate a conda env; returns an error instead of going on silently
use_env() { conda activate "$1" && [[ "$CONDA_DEFAULT_ENV" == "$1" ]]; }

# [SAFE 6] scores printed by an executed notebook: "RMSE RMSE_score eff_res" (NA = not printed)
nb_scores() {
  python3 - "$1" <<'PY'
import json, re, sys
try:
    cells = json.load(open(sys.argv[1]))["cells"]
except Exception:
    cells = []
text = "".join("".join(o.get("text", [])) for c in cells
               if c.get("cell_type") == "code" for o in c.get("outputs", []))
def get(pattern, nd):
    found = re.findall(pattern, text)
    return f"{float(found[-1]):.{nd}f}" if found else "NA"
print(get(r"Total RMSE= ([0-9.eE+-]+)", 5), get(r"Total RMSE score= ([0-9.eE+-]+)", 4),
      get(r"Averaged effective resolution: ([0-9.eE+-]+)", 2))
PY
}

# job line -> NAME CKPT CFG INPUT JPATCH JNORM OUT_NC NB DONE
parse_job() {
  IFS='|' read -r NAME CKPT CFG INPUT JPATCH JNORM <<< "$1"
  JPATCH="${JPATCH:-$PATCH}"
  if [[ -z "$JNORM" ]]; then
    if [[ "${USE_TRAIN_NORM:-0}" -eq 1 ]]; then JNORM=train; else JNORM=self; fi
  fi
  OUT_NC="$OUTDIR/${NAME}-n${ENS_SIZE}-std${ENS_NOISE}.nc"
  NB="evaluation_2024_${NAME}.ipynb"
  DONE="$NB_DIR/.done_${NAME}"
}

echo "=========================================================="
echo " ${#SEL[@]} job(s) ${ONLY:+(filter: $ONLY) }  $(date)"
echo " node: $(hostname)   GPU: $(nvidia-smi -L 2>/dev/null | head -1)"
echo "=========================================================="

# ---- [LOCK] one copy per GPU model: only the first to start runs ------------------
ME="${SLURM_JOB_ID:-pid$$}"
LOCK="$REPO/.lock_inf4_OSSEfix${ONLY:+_$ONLY}"
if ! mkdir "$LOCK" 2>/dev/null; then
  other=$(cat "$LOCK/job" 2>/dev/null)
  if [[ -n "$other" && "$other" != "$ME" && -n "$(squeue -h -j "$other" -t RUNNING,CONFIGURING,COMPLETING 2>/dev/null)" ]]; then
    echo "[lock] job $other is already running these jobs -> this copy stops"
    echo "[lock] (if job $other is not running them, e.g. an salloc where it was killed: rm -rf $LOCK)"
    exit 0
  fi
  echo "[lock] taking over a lock left by job ${other:-?} (no longer running)"
fi
echo "$ME" > "$LOCK/job"

COPIED=()   # [CLEAN] /SCRATCH files copied by this job: deleted when the job ends
cleanup() {
  [[ "$(cat "$LOCK/job" 2>/dev/null)" == "$ME" ]] && rm -rf "$LOCK"
  for f in "${COPIED[@]}"; do
    if fuser -s "$f" 2>/dev/null; then echo "[clean] still used by another process, kept: $f"
    else rm -f "$f" && echo "[clean] deleted $f"; fi
  done
}
trap cleanup EXIT

# cancel the waiting copies only when started by sbatch (with bash inside an salloc the job name is
# the salloc's, and its pending jobs are not copies of this one)
if [[ -n "${SLURM_JOB_ID:-}" ]] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -q "BatchFlag=1"; then
  waiting=$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t PENDING -o "%i" 2>/dev/null | grep -vx "$SLURM_JOB_ID" | paste -sd, -)
  if [[ -n "$waiting" ]]; then
    scancel ${waiting//,/ } && echo "[lock] cancelled the copies waiting for other GPU models: $waiting"
  fi
fi

# ---- [COPY] input files to this node's /SCRATCH (only for jobs that still need inference) ----
gb() { awk -v b="$1" 'BEGIN{printf "%.1f GB", b/1e9}'; }
for job in "${SEL[@]}"; do
  parse_job "$job"
  [[ -f "$OUT_NC" ]] && continue                       # already inferred: the input is not read
  [[ "$INPUT" == /SCRATCH/* ]] || continue             # read in place
  name=$(basename "$INPUT"); src=""
  for d in "${SRC_DIRS[@]}"; do
    [[ -f "$d/$name" ]] && { src="$d/$name"; break; }
  done
  if [[ -z "$src" ]]; then
    [[ -f "$INPUT" ]] && { echo "[have] $INPUT (no source found to compare, kept as is)"; continue; }
    echo "!!! $name not found in SRC_DIRS (${SRC_DIRS[*]})"
    echo "    find it with:  find /Odyssey/public/data_challenge_2024/preprocessed_nga -maxdepth 2 -name '$name'"
    exit 1
  fi
  if [[ -f "$INPUT" && $(stat -c %s "$src") -eq $(stat -c %s "$INPUT") ]]; then
    echo "[have] $INPUT"; continue
  fi
  mkdir -p "$(dirname "$INPUT")" || { echo "!!! cannot create $(dirname "$INPUT") on $(hostname)"; exit 1; }
  avail=$(df --output=avail -B1 /SCRATCH 2>/dev/null | tail -1)
  size=$(stat -c %s "$src")
  if [[ ! "$avail" =~ ^[0-9]+$ ]] || (( size > avail - 20000000000 )); then
    echo "!!! not enough space on /SCRATCH of $(hostname) for $(gb "$size") (keeps 20 GB free)"; exit 1
  fi
  echo "[copy] $(gb "$size")  $src  ->  $INPUT"
  if cp "$src" "$INPUT.part.$ME" && mv -f "$INPUT.part.$ME" "$INPUT"; then
    COPIED+=("$INPUT")
  else
    rm -f "$INPUT.part.$ME"; echo "!!! copy failed: $src -> $INPUT"; exit 1
  fi
done

# ---- pre-flight: check everything BEFORE hours of inference ------------------
missing=0
need_infer=0
for job in "${SEL[@]}"; do
  parse_job "$job"
  [[ "$JPATCH" =~ ^[0-9]+-[0-9]+-[0-9]+$ ]] || { echo "BAD PATCH ($NAME): '$JPATCH'"; missing=1; }
  case "$JNORM" in
    self) ;;
    train) [[ "$NAME" == *normtrain* ]] || {   # [SAFE 8] outputs can't be confused with self-normalised ones
             echo "BAD NAME ($NAME): norm=train jobs need 'normtrain' in their name"; missing=1; } ;;
    *) echo "BAD NORM ($NAME): '$JNORM' (self or train)"; missing=1 ;;
  esac
  if [[ ! -f "$OUT_NC" ]]; then          # checkpoint, config and input are only needed for inference
    need_infer=1
    for f in "$CKPT" "$CFG" "$INPUT"; do
      [[ -f "$f" ]] || { echo "MISSING FILE ($NAME): $f"; missing=1; }
    done
  fi
done
[[ -f "$NB_DIR/$TEMPLATE" ]] || { echo "MISSING TEMPLATE: $NB_DIR/$TEMPLATE"; missing=1; }
if [[ $need_infer -eq 1 && "${REQUIRE_MERGE_PATCH:-0}" -eq 1 ]] && ! grep -q "_merge_pending" "$INFER/inferring.py"; then
  echo "inferring.py is the ORIGINAL version: at 1/8 it keeps ~300 GB of patches in RAM and"
  echo "gets killed. Put the patched inferring.py (with _merge_pending) in $INFER first."
  missing=1
fi
# [SAFE 3] both environments are tested now, not after hours of inference
if [[ $need_infer -eq 1 ]] && ! use_env "$TRAIN_ENV"; then
  echo "ENV PROBLEM: cannot activate conda env '$TRAIN_ENV'"; missing=1
fi
# [GRID] the input of each job still to infer must be on the expected grid (same file names exist at 1/8)
if [[ $need_infer -eq 1 && "$CONDA_DEFAULT_ENV" == "$TRAIN_ENV" ]]; then
  for job in "${SEL[@]}"; do
    parse_job "$job"
    [[ -f "$OUT_NC" || ! -f "$INPUT" ]] && continue
    python - "$INPUT" "$EXPECT_LON" <<'PY' || { echo "BAD GRID ($NAME): $INPUT"; missing=1; }
import sys, xarray as xr
ds = xr.open_dataset(sys.argv[1])
n = ds.sizes.get("lon", ds.sizes.get("longitude"))
print(f"[grid] {sys.argv[1].split('/')[-1]}: {n} longitudes, {dict(ds.sizes)}")
sys.exit(0 if n == int(sys.argv[2]) else f"wrong grid: {n} longitudes, expected {sys.argv[2]}")
PY
  done
fi
KERNEL=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['metadata']['kernelspec']['name'])" "$NB_DIR/$TEMPLATE" 2>/dev/null)
KERNEL="${KERNEL:-$EVAL_ENV}"
if ! use_env "$EVAL_ENV"; then
  echo "ENV PROBLEM: cannot activate conda env '$EVAL_ENV'"; missing=1
elif ! python -m ipykernel install --user --name "$KERNEL" --display-name "Python ($KERNEL)" >/dev/null 2>&1; then
  # [SAFE 6] the notebooks' kernel is registered in this job's HOME (the one in /homes may be unreadable)
  echo "ENV PROBLEM: cannot register the Jupyter kernel '$KERNEL' (is ipykernel installed in '$EVAL_ENV'?)"; missing=1
fi
if [[ $missing -eq 1 ]]; then
  echo; echo "Fix the problems listed above before running. Aborting."; exit 1
fi
echo "pre-flight ok: files found, conda envs work, Jupyter kernel '$KERNEL' ready."
echo

ok=0; failed=0; reused=0; already=0
RESULTS=()   # [SAFE 7] "name|status|rmse|score|effres", printed at the end

for job in "${SEL[@]}"; do
  parse_job "$job"
  echo "=========================================================="
  echo ">>> $NAME"
  echo "    input : $(basename "$INPUT")"
  echo "    ckpt  : $(basename "$CKPT")"
  echo "    patch : $JPATCH   stride: $STRIDE   norm: $JNORM"
  echo "    start : $(date +%H:%M:%S)"
  echo "=========================================================="

  # ---------------- 0. already evaluated? ----------------
  if [[ -f "$OUT_NC" && -f "$DONE" && "$DONE" -nt "$OUT_NC" ]]; then
    read -r RMSE SCORE RES <<< "$(nb_scores "$NB_DIR/$NB")"
    echo "[skip] already inferred and evaluated: RMSE=$RMSE  score=$SCORE  eff.res=$RES km"
    RESULTS+=("$NAME|done before|$RMSE|$SCORE|$RES")
    already=$((already+1)); echo; continue
  fi

  # ---------------- 1. inference ----------------
  if [[ -f "$OUT_NC" ]]; then
    echo "[skip] inference - output already exists: $(basename "$OUT_NC")"
    reused=$((reused+1))
  else
    cd "$INFER" || exit 1
    if ! use_env "$TRAIN_ENV"; then
      echo "!!! could not activate conda env $TRAIN_ENV - skipping $NAME"
      RESULTS+=("$NAME|FAILED (conda env)|||"); failed=$((failed+1)); continue
    fi
    EXTRA=()
    if [[ "$JNORM" == "train" ]]; then   # training mean/std from the config -> +mean/+std
      read -r NMEAN NSTD < <(python -c "
from omegaconf import OmegaConf; import sys
m, s = OmegaConf.load(sys.argv[1]).datamodule.norm_stats.train; print(m, s)" "$CFG")
      if [[ -z "$NSTD" ]]; then
        echo "!!! could not read datamodule.norm_stats.train from $CFG"
        RESULTS+=("$NAME|FAILED (norm stats)|||"); failed=$((failed+1)); continue
      fi
      EXTRA+=(+mean=$NMEAN +std=$NSTD)
      echo "[norm] training normalisation: mean=$NMEAN std=$NSTD"
    fi
    echo "[run ] inference ..."
    time python inferring.py \
      +input="$INPUT" \
      +checkpoint_path="$CKPT" \
      +config_path="$CFG" \
      +output_path="./outputs/${NAME}.nc" \
      +patch=$JPATCH +stride=$STRIDE \
      +period_from=$PERIOD_FROM \
      +period_to=$PERIOD_TO \
      +input_var=sla +output_var=sla \
      +output_dc_format=true \
      +batch_size=1 \
      +ensemble_noise=$ENS_NOISE +ensemble_size=$ENS_SIZE \
      "${EXTRA[@]}" \
      hydra.run.dir=. hydra.output_subdir=null \
      hydra/job_logging=disabled hydra/hydra_logging=disabled
    rc=$?
    if [[ $rc -ne 0 ]]; then
      echo "!!! inference FAILED (exit $rc) for $NAME - skipping its evaluation"
      if [[ $rc -eq 137 || $rc -eq 255 ]]; then
        echo "    exit 137 / -9 = killed by the OOM killer (host RAM, not GPU):"
        echo "    raise --mem in the #SBATCH lines, shorten PERIOD_FROM/TO, or lower ENS_SIZE."
      fi
      echo "    CUDA out of memory? -> use a smaller patch for this model."
      RESULTS+=("$NAME|FAILED (inference)|||"); failed=$((failed+1)); continue
    fi
  fi
  if [[ ! -f "$OUT_NC" ]]; then
    echo "!!! expected output not found: $OUT_NC  (check the -n/-std suffix inferring.py appends)"
    RESULTS+=("$NAME|FAILED (no output)|||"); failed=$((failed+1)); continue
  fi

  # ---------------- 2. notebook = the template's CODE only ----------------
  cd "$NB_DIR" || exit 1
  if [[ -f "$NB" ]]; then
    echo "[note] notebook exists: old outputs removed, re-patched and re-run: $NB"
  else
    cp "$TEMPLATE" "$NB"
    echo "[new ] notebook created from the template (code only): $NB"
  fi
  rm -f "$DONE"

  # ---------------- 3. patch method_name / method_path, remove ALL outputs ----------------
  python3 - "$NB_DIR/$NB" "$NAME" "$OUT_NC" << 'PY'
import sys, json, re
nb_path, name, out_nc = sys.argv[1:4]
nb = json.load(open(nb_path))
done = False
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    # [SAFE 5] keep only the code: no result of the template (or of an old run) survives
    cell["outputs"] = []
    cell["execution_count"] = None
    src = "".join(cell["source"])
    if not done and "method_name" in src and "method_path" in src:
        src = re.sub(r"^method_name\s*=\s*.*", f"method_name = {name!r}", src, count=1, flags=re.M)
        # handles both   method_path = ( '...' )   and   method_path = '...'
        src = re.sub(r"^method_path\s*=\s*\([\s\S]*?\)", f"method_path = {out_nc!r}", src, count=1, flags=re.M)
        src = re.sub(r"^method_path\s*=\s*(['\"]).*?\1", f"method_path = {out_nc!r}", src, count=1, flags=re.M)
        # [SAFE 5] the ACTIVE lines (not comments) must now hold the new values
        m_name = re.search(r"^method_name\s*=\s*(['\"])(.*?)\1", src, re.M)
        m_path = re.search(r"^method_path\s*=\s*(['\"])(.*?)\1", src, re.M)
        if not (m_name and m_name.group(2) == name and m_path and m_path.group(2) == out_nc):
            sys.exit("ERROR: could not set method_name / method_path in the notebook")
        cell["source"] = src.splitlines(keepends=True)
        done = True
if not done:
    sys.exit("ERROR: no cell containing both method_name and method_path")
json.dump(nb, open(nb_path, "w"), indent=1)
print(f"[ok  ] method_name = {name}")
print(f"[ok  ] method_path = {out_nc}")
print("[ok  ] all outputs removed: a failed run cannot show old numbers")
PY
  if [[ $? -ne 0 ]]; then
    echo "!!! notebook patch failed for $NAME"
    RESULTS+=("$NAME|FAILED (notebook patch)|||"); failed=$((failed+1)); continue
  fi

  # ---------------- 4. execute the notebook ----------------
  if ! use_env "$EVAL_ENV"; then
    echo "!!! could not activate conda env $EVAL_ENV - $NAME not evaluated (inference output kept)"
    RESULTS+=("$NAME|FAILED (conda env)|||"); failed=$((failed+1)); continue
  fi
  echo "[run ] evaluation notebook ..."
  time jupyter nbconvert --to notebook --execute --inplace "$NB"
  rc=$?
  read -r RMSE SCORE RES <<< "$(nb_scores "$NB_DIR/$NB")"
  if [[ $rc -ne 0 || "$RMSE" == "NA" || "$RES" == "NA" ]]; then   # [SAFE 6]
    echo "!!! evaluation FAILED for $NAME (exit $rc): no scores, and its notebook shows no results."
    echo "    Launch the script again later: the inference output is kept, only the evaluation runs."
    RESULTS+=("$NAME|FAILED (evaluation)|||"); failed=$((failed+1))
  else
    touch "$DONE"
    echo "[done] RMSE=$RMSE  RMSE score=$SCORE  eff.res=$RES km  ->  $NB_DIR/$NB"
    RESULTS+=("$NAME|ok|$RMSE|$SCORE|$RES"); ok=$((ok+1))
  fi
  echo
done

echo "=========================================================="
echo " ALL DONE   $(date)"
echo "   evaluated now              : $ok"
echo "   failed                     : $failed"
echo "   inferences reused from disk: $reused"
echo "   already done (skipped)     : $already"
echo
echo " SCORES (only from notebooks that really ran)"   # [SAFE 7]
printf '   %-22s %-9s %-8s %-9s %s\n' "status" "RMSE" "score" "eff.res" "job"
for r in "${RESULTS[@]}"; do
  IFS='|' read -r n s a b c <<< "$r"
  printf '   %-22s %-9s %-8s %-9s %s\n' "$s" "${a:--}" "${b:--}" "${c:--}" "$n"
done
echo "=========================================================="