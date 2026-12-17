#!/bin/bash
# =============================================================================
# [C 0] Inference + evaluation of the 1/8 degree UNet3D (OSE held-out loss, mixed OSSE+OSE, epoch 851,
# training normalisation) on the 5 test constellations of the GRS table:
#     SWOT & swon | 2 nadirs | 4 nadirs | 6 nadirs | 7 nadirs + SWOT
# Same steps as run_infer_eval_8th.sh (inference with inferring.py, then a copy of the
# evaluation notebook patched and executed), one job per constellation.
# The inputs are copied from /Odyssey to this node's /SCRATCH/n23nguye before the inferences
# and deleted when the batch ends ([COPY], [CLEAN]).
#
# SUBMIT (from the login node, after `ssh slurm`; nothing to activate, no kinit needed):
#     cd /Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
#     sbatch run_infer_eval_8th_constellations_Ep851.sh            # all 5 (nodes 211 and 212 are excluded in the file)
#     sbatch run_infer_eval_8th_constellations_Ep851.sh 2nadirs    # only names containing this text
# FOLLOW:  squeue -u $USER      tail -f infer_eval_8th_constellations_<jobid>.log      scancel <jobid>
#
# SAFETY: the evaluation notebook is a copy of the template's CODE only (all its outputs
# are removed), so a failed evaluation leaves a notebook with NO numbers. A job counts as
# evaluated only if its notebook printed an RMSE and an effective resolution; the scores of
# all jobs are printed at the end of the log.
#
# MEMORY: 15-512-512 patches on the 1/8 grid = 18,630 patches. The ORIGINAL inferring.py keeps
# them all in RAM (~300 GB) and gets killed; the patched inferring.py (merge while predicting,
# "_merge_pending") needs ~30-45 GB. The pre-flight check below stops if the patch is missing.
# =============================================================================
#SBATCH --job-name=inferMix8th                    # [C 1]
#SBATCH --partition=Odyssey_GPU
#SBATCH --account=odyssey
#SBATCH --qos=low
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=250G
#SBATCH --time=4-00:00:00                             # [C 1] 5 inferences + 5 evaluations
#SBATCH --exclude=sl-mee-br-211,sl-mee-br-212         # [C 1] 212: broken GPU ("busy or unavailable"); 211: unreadable env file
#SBATCH --chdir=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
#SBATCH --output=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/inferMix8th_%j.log

# ---- [SAFE 2] runs as is with sbatch: no conda activate, no kinit needed ----------
# The job runs on a compute node that does not get your Kerberos ticket, so /homes can be
# unreadable there ("Key has expired"). Keep conda/jupyter/python settings and caches out of /homes.
export HOME=/Odyssey/private/n23nguye/home_batch
mkdir -p "$HOME"
export PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/homes/' | paste -sd: -)

set -o pipefail          # NOT -u: conda's MKL activate script uses unset vars
                         # NOT -e: one failed job must not kill the batch

# ---------------------------------------------------------------- paths -----
REPO=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
INFER=$REPO/inference
OUTDIR=$INFER/outputs
NB_DIR=/Odyssey/private/n23nguye/2023a_SSH_mapping_OSE/Notebooks
TEMPLATE=evaluation_2024_with_without_lwe_MaskMiost_TrainOSSEFix4Nadirs_Test4Nadirs_Unet.ipynb

TRAIN_ENV=4dvarnet-gm    # inference
EVAL_ENV=dc              # notebooks

# ------------------------------------------------------- inference knobs ----
PATCH=15-512-512         # 1/8 degree (was 15-720-1440 at 1/4)
STRIDE=1-196-296
PERIOD_FROM=2023-12-01
PERIOD_TO=2025-01-31
ENS_SIZE=10
ENS_NOISE=0.2
USE_TRAIN_NORM=1         # 0: normalise with the input file's mean/std (as in your previous runs)
                         # 1: use datamodule.norm_stats.train of the training config (+mean/+std);
                         #    then every job name must contain "normtrain"
REQUIRE_MERGE_PATCH=1    # stop before inference if inferring.py lacks _merge_pending (1/8: ~300 GB RAM)

# ------------------------------------------------------------ checkpoint ----
# [C 2] 1/8 OSE, held-out loss, mixed OSSE+OSE, epoch 851 (change CKPT and EP together for another epoch)
RUN8="$REPO/outputs/2026-11-29/Resolution8th_UNet3DTransformer_size384_bs2n2_mixed_OSSEgapfree_OSEheldout_7nadirNSwot_train20232025withoutAlg_precisionbf16mixed_resume-06-44-24"
CFG_8TH="$RUN8/.hydra/config.yaml"

CKPT_8TH="/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/outputs/2026-12-10/Resolution8th_FinetuneEp755_fixed7nadirsNSwotOnlyOSE_UNet3DTransformer_size384_bs2n2_mixed_OSSEgapfree_OSEheldout_train20232025withoutAlg_lr1e-5-10-32-23/UNet3DTransformer-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE_finetuneEp755_fixed7nadirsNSwotOnlyOSE/checkpoints/val_mse2p67802-epoch008.ckpt"


# CKPT_8TH="/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/outputs/2026-12-07/Resolution8th_FinetuneEp755_fixed7nadirsNSwot_UNet3DTransformer_size384_bs2n2_mixed_OSSEgapfree_OSEheldout_train20232025withoutAlg_lr1e-5-18-03-05/UNet3DTransformer-real-random_train20232025woAlg_8thresolution_HeldOutTarget_mixOSSE_finetuneEp755_fixed7nadirsNSwot/checkpoints/val_mse2p64592-epoch071.ckpt"

EP=Ep755plus071plus008

# ---------------------------------------------------------- test inputs -------
# [C 3] read on this node's /SCRATCH; copied there from the /Odyssey folder of the same name
#       (/Odyssey/public/data_challenge_2024/preprocessed_nga/<folder>/<file>) by [COPY] below
COMB=/SCRATCH/n23nguye/mapping_2023_2025_8th_combinednadirs     # built by Combine_constellations_8th.ipynb
# IN_SWSW="$COMB/alongtrack_SWOTnSwon_real_2023-01-01_2025-07-31.nc"
# IN_2N="$COMB/alongtrack_only2nadirss3aNs6a_real_2023-01-01_2025-07-31.nc"
# IN_4N="$COMB/alongtrack_only4nadirsj3ns3as3bs6a_real_2023-01-01_2025-07-31.nc"
# IN_6N="$COMB/alongtrack_only6nadirs_real_2023-01-01_2025-07-31.nc"
IN_7NS="/SCRATCH/n23nguye/mapping_2023_2025_8th/alongtrack_S7nadirsNswotKarinWithLweRemoved_real_2023-01-01_2025-07-31.nc"

# --------------------------------------------- the jobs: name|ckpt|cfg|input --
# [C 4] one job per column of the table (names contain "normtrain": training normalisation)
NAME8="Resolution8th_UNet3DTransformer_size384_mixOSSE_HeldOutTarget_FineTune7nadirsNSWOTOnlyOSE_${EP}_normtrain"
JOBS=(
  # "${NAME8}_TestSWOTnSwon|$CKPT_8TH|$CFG_8TH|$IN_SWSW"
  # "${NAME8}_Test2nadirs|$CKPT_8TH|$CFG_8TH|$IN_2N"
  # "${NAME8}_Test4nadirs|$CKPT_8TH|$CFG_8TH|$IN_4N"
  # "${NAME8}_Test6nadirs|$CKPT_8TH|$CFG_8TH|$IN_6N"
  "${NAME8}_Test7nadirsNSWOT|$CKPT_8TH|$CFG_8TH|$IN_7NS"
)

# =============================================================================
# ENGINE - identical in run_missing_cells.sh, run_missing_cells_normtrain.sh and
# run_infer_eval_8th.sh. Job line: name|checkpoint|config|input[|patch|norm]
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

# ---- [CLEAN] the /SCRATCH inputs copied by this batch are deleted when it ends --------------
COPIED=()
cleanup() {
  for f in "${COPIED[@]}"; do
    if fuser -s "$f" 2>/dev/null; then echo "[clean] still used by another process, kept: $f"
    else rm -f "$f" && echo "[clean] deleted $f"; fi
  done
}
trap cleanup EXIT

# ---- [COPY] each missing /SCRATCH input from /Odyssey (same folder name) to this node --------
mkdir -p "/SCRATCH/$USER" || { echo "cannot create /SCRATCH/$USER on $(hostname)"; exit 1; }
for job in "${SEL[@]}"; do
  parse_job "$job"
  [[ -f "$OUT_NC" ]] && continue                 # map already made: input not needed
  src=/Odyssey/public/data_challenge_2024/preprocessed_nga/$(basename "$(dirname "$INPUT")")/$(basename "$INPUT")
  if [[ "$INPUT" == /SCRATCH/* && ! -f "$INPUT" && -f "$src" ]]; then
    mkdir -p "$(dirname "$INPUT")" && echo "[copy] $src" \
      && cp "$src" "$INPUT.part.$$" && mv "$INPUT.part.$$" "$INPUT" && COPIED+=("$INPUT")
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