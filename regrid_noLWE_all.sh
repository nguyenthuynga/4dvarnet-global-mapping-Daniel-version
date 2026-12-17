#!/bin/bash
# =============================================================================
# Re-bin the 1/4 degree along-track data with the nadirs WITHOUT LWE (sla_unfiltered - lwe)
# by running your notebook (unchanged) once per configuration -- all with one sbatch:
#   tasks 0-7 : one nadir each: c2n h2b j3n s3a s3b s6a-lr (files: s6alr) swon alg
#   task  8   : the 7 nadirs (no alg) + SWOT KaRIn -> S7nadirsWithLWEremovedNswotKarinWithLweRemoved
# Output, in the notebook's OUT_DIR (.../preprocessed_nga/mapping_2023_2025_noLWE):
#   alongtrack_<TAG>_real_2023-01-01_2025-07-31.nc, mask_<TAG>_2024_365d.nc, figs/
#
# SUBMIT (after `ssh slurm`, from the folder where this file is):
#     sbatch regrid_noLWE_all.sh                     # the 9 configurations, in parallel (job array)
#     sbatch --array=8 regrid_noLWE_all.sh           # one configuration only (here: 7 nadirs + KaRIn)
#     FORCE=1 sbatch --array=5 regrid_noLWE_all.sh   # redo a configuration already done
# FOLLOW:  squeue -u $USER
#          tail -f /Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/regrid_noLWE_<jobid>_<task>.log
# STOP:    scancel <jobid>   (all tasks)      scancel <jobid>_<task>   (one task)
#
# How: the notebook's code cells run in order, like "Run All", in the conda env 4dvarnet-gm
# (the notebook's kernel). Right after the settings cell, NADIRS / TAG / USE_KARIN are set to the
# task's values; everything else (REMOVE_LWE, OUT_DIR, dates, ...) comes from the notebook.
# A configuration that finished writes OUT_DIR/.done_<TAG>; submitting again skips it.
# No GPU needed.
# =============================================================================
#SBATCH --job-name=regrid_noLWE
#SBATCH --partition=Odyssey_GPU          # no GPU requested; a CPU partition works too: sbatch -p <name> ...
#SBATCH --account=odyssey
#SBATCH --qos=low
#SBATCH --array=0-8                      # one task per configuration (TASKS below)
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G                        # the 7 nadirs + KaRIn task needs the most
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append               # a restarted task keeps writing in the same log
#SBATCH --chdir=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
#SBATCH --output=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/regrid_noLWE_%A_%a.log

set -o pipefail          # NOT -u: conda's activate scripts use unset variables

# ------------------------------------------------------------------ settings --
REPO=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
NOTEBOOK=$REPO/Regrid_from_1D_to_2D_for_2024_SWOTnNadirs_2ConfigInOne_KarinWithLweRemoved_EachNadirSeparately_WithLWERemovedForNadirs.ipynb
ENV_NAME=4dvarnet-gm
CONDA_SH=/Odyssey/private/n23nguye/envs/nga/miniconda/etc/profile.d/conda.sh

# one line per task:   NADIRS (CMEMS codes, comma-separated) | TAG (in the file names) | USE_KARIN (0/1)
TASKS=(
  "c2n|c2n|0"
  "h2b|h2b|0"
  "j3n|j3n|0"
  "s3a|s3a|0"
  "s3b|s3b|0"
  "s6a-lr|s6alr|0"
  "swon|swon|0"
  "alg|alg|0"
  "c2n,h2b,j3n,s3a,s3b,s6a-lr,swon|S7nadirsWithLWEremovedNswotKarinWithLweRemoved|1"
)
FORCE=${FORCE:-0}        # 1 = redo even if OUT_DIR/.done_<TAG> exists

# --------------------------------------------------------------- environment --
# batch jobs have no Kerberos ticket on the compute node: keep HOME and PATH off /homes
export HOME=/Odyssey/private/n23nguye/home_batch
mkdir -p "$HOME"
export PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/homes/' | paste -sd: -)
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg HDF5_USE_FILE_LOCKING=FALSE TQDM_MININTERVAL=60
N=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N DASK_NUM_WORKERS=$N

fail() { echo "!!! $*"; echo "!!! aborted $(date)"; exit 1; }

ID=${SLURM_ARRAY_TASK_ID:-}
[[ -n "$ID" ]] || fail "not a job-array task: submit with sbatch (it uses the --array line)"
[[ -n "${TASKS[$ID]:-}" ]] || fail "no task $ID (tasks are 0-$(( ${#TASKS[@]} - 1 )))"
IFS='|' read -r NADIRS TAG KARIN <<< "${TASKS[$ID]}"

echo "=========================================================="
echo " job ${SLURM_ARRAY_JOB_ID}_${ID} on $(hostname)   start $(date)   (restart #${SLURM_RESTART_COUNT:-0})"
echo " task $ID: NADIRS=$NADIRS   TAG=$TAG   USE_KARIN=$KARIN"
echo " notebook: $NOTEBOOK"
echo "=========================================================="

[[ -f "$NOTEBOOK" ]] || fail "notebook not found: $NOTEBOOK"
source "$CONDA_SH" || fail "cannot source $CONDA_SH"
conda activate "$ENV_NAME" && [[ "$CONDA_DEFAULT_ENV" == "$ENV_NAME" ]] || fail "conda activate $ENV_NAME FAILED"
echo "python: $(command -v python)"
python -c "import pyinterp, xarray, dask, matplotlib, tqdm" || fail "a package used by the notebook is missing in $ENV_NAME"
# the save cell writes compressed files: check now rather than after hours of binning
python - <<'PY' || fail "cannot write a compressed NetCDF in $ENV_NAME (pip install netCDF4)"
import os, tempfile
import numpy as np, xarray as xr
p = os.path.join(tempfile.mkdtemp(), 't.nc')
xr.Dataset({'sla': (('time', 'latitude', 'longitude'), np.zeros((1, 2, 2), 'f4'))}).to_netcdf(
    p, encoding={'sla': {'zlib': True, 'complevel': 4, 'shuffle': True, 'chunksizes': (1, 2, 2)}})
PY

# ---------------------------------------------- run the notebook for this task --
python - "$NOTEBOOK" "$NADIRS" "$TAG" "$KARIN" "$FORCE" <<'PY'
import json, pathlib, re, sys, time, warnings
nb_path, nadirs, tag = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
karin, force = sys.argv[4] == '1', sys.argv[5] == '1'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore', message='.*non-interactive.*')    # plt.show() in a batch job

cells = [''.join(c['source']) for c in json.load(open(nb_path))['cells'] if c['cell_type'] == 'code']
settings = [i for i, s in enumerate(cells) if re.search(r'^USE_KARIN\s*=', s, re.M)]
assert len(settings) == 1, f'expected 1 settings cell (a line starting with "USE_KARIN ="), found {len(settings)}'

ns = {'__name__': '__main__'}
done, t_all = None, time.time()
for i, src in enumerate(cells):
    src = '\n'.join('# ' + l if l.lstrip().startswith(('%', '!')) else l for l in src.splitlines())
    head = next((l.strip() for l in src.splitlines() if l.strip() and not l.strip().startswith('#')), '')
    if not head:
        continue
    print(f'\n[runner] ---- code cell {i + 1}/{len(cells)}: {head[:90]}', flush=True)
    t0 = time.time()
    try:
        exec(compile(src, f'<notebook code cell {i + 1}>', 'exec'), ns)
    except BaseException:
        print(f'[runner] FAILED in code cell {i + 1} ({head[:60]})', flush=True)
        raise
    plt.close('all')
    if i == settings[0]:
        ns.update(NADIRS=nadirs, TAG=tag, USE_KARIN=karin)        # this task's configuration
        print("[runner] the 'config:' line above shows the notebook's own values; this task uses:")
        print(f"[runner] NADIRS={nadirs}  TAG={tag}  USE_KARIN={karin}  |  REMOVE_LWE={ns.get('REMOVE_LWE')}  "
              f"OUT_DIR={ns.get('OUT_DIR')}  {ns.get('MIN_TIME')} .. {ns.get('MAX_TIME')}", flush=True)
        done = pathlib.Path(ns['OUT_DIR']) / f'.done_{tag}'
        if done.exists() and not force:
            print(f'[runner] {done} exists: already done -> skipped (FORCE=1 sbatch --array=<task> ... redoes it)')
            sys.exit(0)
    print(f'[runner] cell done in {(time.time() - t0) / 60:.1f} min', flush=True)
done.write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
print(f'\n[runner] all cells done in {(time.time() - t_all) / 60:.1f} min  ->  {done}')
PY
rc=$?

echo
echo "=========================================================="
echo " task $ID ($TAG) ended with exit code $rc   $(date)"
[[ $rc -eq 137 || $rc -eq 9 ]] && echo " exit 137 = killed for lack of RAM: sbatch --array=$ID --mem=128G regrid_noLWE_all.sh"
echo "=========================================================="
exit $rc