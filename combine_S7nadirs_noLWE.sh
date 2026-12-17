#!/bin/bash
# =============================================================================
# Build the inference input S7nadirsWithLWEremovedNswotKarinWithLweRemoved (1/4 degree) from
# gridded files that already exist -- the raw KaRIn files are not needed:
#   7 nadirs, no LWE : mapping_2023_2025_noLWE/alongtrack_{c2n,h2b,j3n,s3a,s3b,s6alr,swon}_real_*.nc
#   SWOT KaRIn       : mapping_2023_2025/alongtrack_SWOT_real_*.nc   (KaRIn LWE removed, as before)
# Each cell, each day = mean of the satellites that observed it (np.nanmean over satellites),
# the same way the model builds its input from these files in training (real_random.py).
# Output (compressed):
#   mapping_2023_2025_noLWE/alongtrack_S7nadirsWithLWEremovedNswotKarinWithLweRemoved_real_2023-01-01_2025-07-31.nc
#
# SUBMIT (after `ssh slurm`, from the folder where this file is):   sbatch combine_S7nadirs_noLWE.sh
# FOLLOW:  tail -f /Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/combine_S7nadirs_noLWE_<jobid>.log
# =============================================================================
#SBATCH --job-name=combine_S7
#SBATCH --partition=Odyssey_GPU          # no GPU requested
#SBATCH --account=odyssey
#SBATCH --qos=low
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G                        # one file in RAM at a time + the running sum (~12 GB)
#SBATCH --time=04:00:00
#SBATCH --chdir=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version
#SBATCH --output=/Odyssey/private/n23nguye/4dvarnet-global-mapping-Daniel-version/combine_S7nadirs_noLWE_%j.log

set -o pipefail          # NOT -u: conda's activate scripts use unset variables

ENV_NAME=4dvarnet-gm
CONDA_SH=/Odyssey/private/n23nguye/envs/nga/miniconda/etc/profile.d/conda.sh

# batch jobs have no Kerberos ticket on the compute node: keep HOME and PATH off /homes
export HOME=/Odyssey/private/n23nguye/home_batch
mkdir -p "$HOME"
export PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/homes/' | paste -sd: -)
export PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE

fail() { echo "!!! $*"; echo "!!! aborted $(date)"; exit 1; }

echo "=========================================================="
echo " job $SLURM_JOB_ID on $(hostname)   start $(date)"
echo "=========================================================="
source "$CONDA_SH" || fail "cannot source $CONDA_SH"
conda activate "$ENV_NAME" && [[ "$CONDA_DEFAULT_ENV" == "$ENV_NAME" ]] || fail "conda activate $ENV_NAME FAILED"

python - <<'PY'
import time
from pathlib import Path
import numpy as np
import xarray as xr

NEW = Path('/Odyssey/public/data_challenge_2024/preprocessed_nga/mapping_2023_2025_noLWE')
OLD = Path('/Odyssey/public/data_challenge_2024/preprocessed_nga/mapping_2023_2025')
PERIOD = '2023-01-01_2025-07-31'
TAG = 'S7nadirsWithLWEremovedNswotKarinWithLweRemoved'
paths = [NEW / f'alongtrack_{s}_real_{PERIOD}.nc' for s in ['c2n', 'h2b', 'j3n', 's3a', 's3b', 's6alr', 'swon']]
paths += [OLD / f'alongtrack_SWOT_real_{PERIOD}.nc']
out = NEW / f'alongtrack_{TAG}_real_{PERIOD}.nc'
missing = [str(p) for p in paths if not p.exists()]
assert not missing, f'missing input files: {missing}'

total = count = coords = dims = None
for p in paths:
    t0 = time.time()
    with xr.open_dataset(p) as ds:
        da = ds['sla'].load()
    if coords is None:          # the first file sets the grid; the others must match it exactly
        dims = da.dims
        coords = {c: da[c].values for c in dims}
        total = np.zeros(da.shape, np.float32)
        count = np.zeros(da.shape, np.uint8)
    else:
        assert da.dims == dims, f'{p.name}: dims {da.dims} != {dims}'
        for c in dims:
            assert np.array_equal(da[c].values, coords[c]), f'{p.name}: {c} differs from {paths[0].name}'
    v = da.values
    ok = np.isfinite(v)
    total[ok] += v[ok]
    count[ok] += 1
    print(f'  {p.parent.name}/{p.name}: coverage {100 * ok.mean():.2f}%  ({time.time() - t0:.0f}s)', flush=True)
    del da, v, ok

seen = count > 0
print(f'combined coverage {100 * seen.mean():.2f}%   cells seen by 2+ satellites the same day: '
      f'{100 * (count > 1).mean():.3f}%', flush=True)
np.divide(total, count, out=total, where=seen)      # mean over the satellites that saw the cell (in place)
total[~seen] = np.nan

comb = xr.Dataset({'sla': (dims, total)}, coords=coords)
comb.attrs['sla_definition'] = ('mean over satellites (np.nanmean, as in training) of 7 nadirs (sla_unfiltered - lwe) '
                                '+ SWOT KaRIn (ssha_unfiltered - LongWavelenghtError_lin - LongWavelenghtError_cnst)')
comb.attrs['sources'] = ', '.join(str(p) for p in paths)
enc = {'sla': {'zlib': True, 'complevel': 4, 'shuffle': True,
               'chunksizes': (1, total.shape[1], total.shape[2])}}
tmp = out.with_suffix('.nc.part')
comb.to_netcdf(tmp, encoding=enc)
tmp.rename(out)
print(f'wrote {out}  ({out.stat().st_size / 1e9:.2f} GB)')
PY
rc=$?

echo "=========================================================="
echo " ended with exit code $rc   $(date)"
[[ $rc -eq 137 || $rc -eq 9 ]] && echo " exit 137 = killed for lack of RAM: sbatch --mem=64G combine_S7nadirs_noLWE.sh"
echo "=========================================================="
exit $rc