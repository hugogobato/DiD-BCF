import sys
from pathlib import Path
import pandas as pd
from did_bcf_revision.config import get_experiment
from did_bcf_revision.dgps import generate_canonical_did
from did_bcf_revision.exports import to_r_frame

tasks = pd.read_csv(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for row in tasks[['setting', 'degree', 'rep']].drop_duplicates().itertuples(index=False):
    dest = out / f'{row.setting}_d{row.degree}_r{row.rep}.csv'
    if dest.exists():
        continue
    exp = get_experiment(row.setting)
    panel = generate_canonical_did(seed=int(row.rep), **{
        **exp.dgp_params, 'n_units': 200, 'linearity_degree': int(row.degree)})
    to_r_frame(panel).to_csv(dest, index=False)
print('Generated panels:', len(tasks[['setting', 'degree', 'rep']].drop_duplicates()), flush=True)
