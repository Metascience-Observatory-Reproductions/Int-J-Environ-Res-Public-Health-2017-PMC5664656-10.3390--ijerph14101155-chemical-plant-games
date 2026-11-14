"""Regenerate Tables A2 and A3 of Zhu et al. (2017), Int. J. Environ. Res. Public Health 14(10):1155,
from one seeded NumPy stream, and compare every cell with the published value.

One program, in this order (seed 5489 = MATLAB's default generator):
    u = RandomState(5489).random_sample(547)
    Infraction Number    = floor(45  + 96  * u[432:455])    (Table A3)
    Reward for Attacker  = floor(800 + 101 * u[501:524])    (Table A2)
    Penalty for Defender = floor(-400 + 51 * u[524:547])    (Table A2)

Writes compare.csv; prints a summary ending in 'N of N ...'; exits non-zero on any mismatch.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

u = np.random.RandomState(5489).random_sample(547)
GEN = {
    'Penalty for Defender': -400 + 51 * u[524:547],
    'Reward for Attacker': 800 + 101 * u[501:524],
    'Infraction Number': 45 + 96 * u[432:455],
}
SRC = {  # column in tables_A2_A3.csv
    'Penalty for Defender': 'Penalty for Defender (Table A2)',
    'Reward for Attacker': 'Reward for Attacker (Table A2)',
    'Infraction Number': 'Infraction Number (Table A3)',
}

rows = list(csv.DictReader(open(HERE / 'tables_A2_A3.csv', encoding='utf-8')))
assert len(rows) == 23
out, ok = [], {k: 0 for k in GEN}
for i, r in enumerate(rows):
    rec = {'row': i + 1, 'Chemical Plant': r['Chemical Plant']}
    for col, g in GEN.items():
        pub = int(r[SRC[col]])
        gen = float(g[i])
        match = pub == int(np.floor(gen))   # printed value = floor() of the generated one
        ok[col] += match
        d = pub - gen
        rec[f'{col}_published'] = pub
        rec[f'{col}_generated'] = repr(gen)
        rec[f'{col}_diff'] = '0' if d == 0 else f'{d:.2e}'
    out.append(rec)
with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

for col in GEN:
    print(f'{col}: {ok[col]} of {len(rows)} cells reproduced (printed = floor of the generated value)')
tot, n = sum(ok.values()), 3 * len(rows)
print(f'\n{tot} of {n} cells reproduced.')
sys.exit(0 if tot == n else 1)
