"""Consistency checks on the published tables that need no random-number generator, plus the
derived relations between tables (Table A3 priors, Table A4 payoffs). Run: python checks.py"""
import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / 'tables_A2_A3.csv', encoding='utf-8')))
a4 = list(csv.DictReader(open(HERE / 'table_A4.csv', encoding='utf-8')))
pld = np.array([int(r['Penalty for Defender (Table A2)']) for r in rows])
rla = np.array([int(r['Reward for Attacker (Table A2)']) for r in rows])
inf = np.array([int(r['Infraction Number (Table A3)']) for r in rows])
pri = np.array([float(r['Prior Probability (Table A3)']) for r in rows])
n = len(rows)
u = np.random.RandomState(5489).random_sample(547)   # same stream as replay.py (used in checks 2, 4, 5)


def head(k, s):
    print(f'\n[{k}] {s}')


# 0. transcription against the article XML (if it was downloaded to sources/)
xml = HERE / 'sources' / '10.3390--ijerph14101155.xml'
if xml.exists():
    from lxml import etree
    t = etree.parse(str(xml))
    cells = {}
    for tw in t.iter('table-wrap'):
        lab = ''.join(tw.find('label').itertext()).strip()
        cells[lab] = [[''.join(c.itertext()).strip().replace('−', '-') for c in tr] for tr in tw.iter('tr')]
    same = all(cells['Table A2'][i + 1][1:] == [rows[i]['Penalty for Defender (Table A2)'], rows[i]['Reward for Attacker (Table A2)']]
               and cells['Table A3'][i + 1][1:] == [rows[i]['Prior Probability (Table A3)'], rows[i]['Infraction Number (Table A3)']]
               for i in range(n))
    print(f'[0] CSV transcription equals the article XML for Tables A2 and A3 ({n} rows): {same}')
    assert same
else:
    print('[0] sources/ XML not present; transcription check skipped')

# 1. ranges against the bounds the paper states (Table 8, section 3.2)
head(1, 'ranges against the bounds in Table 8 (Pld -400..-350, Rla 800..900)')
print(f'  Penalty for Defender: min {pld.min()}, max {pld.max()}; all within [-400, -350]: {bool(((pld >= -400) & (pld <= -350)).all())}')
print(f'  Reward for Attacker:  min {rla.min()}, max {rla.max()}; all within [800, 900]: {bool(((rla >= 800) & (rla <= 900)).all())}')
print(f'  Infraction Number:    min {inf.min()}, max {inf.max()}, mean {inf.mean():.1f}; the paper states no bounds for it')

# 2. rounding rule: floor() vs round() of the generated values
head(2, 'printed integer = floor() of the generated value, not round()')
for name, g, pub in (('Penalty for Defender', -400 + 51 * u[524:547], pld), ('Reward for Attacker', 800 + 101 * u[501:524], rla),
                     ('Infraction Number', 45 + 96 * u[432:455], inf)):
    print(f'  {name}: floor matches {int((np.floor(g) == pub).sum())}/{n}; round matches {int((np.round(g) == pub).sum())}/{n}')

# 3. shape of the two bounded parameters: the text says they "obey a normal distribution between the intervals"
head(3, 'spread of the bounded parameters (text: "assumed to obey a normal distribution between the intervals")')
for name, x, lo, hi in (('Penalty for Defender', pld, -400, -350), ('Reward for Attacker', rla, 800, 900)):
    mid, w = (lo + hi) / 2, hi - lo
    mid_half = int((np.abs(x - mid) <= w / 4).sum())
    ks_u = stats.kstest(x, 'uniform', args=(lo, w)).pvalue
    ks_n = stats.kstest(x, 'norm', args=(mid, w / 4)).pvalue
    print(f'  {name}: SD {x.std(ddof=1):.1f} (uniform on the bounds: {w / math.sqrt(12):.1f}; normal with bounds at +-2 SD: {w / 4:.1f}); '
          f'{mid_half}/{n} values in the middle half of the interval (uniform expects {n / 2:.1f}); '
          f'KS p vs uniform {ks_u:.2f}, vs normal(mid, range/4) {ks_n:.3f}')

# 4. Table A3: Prior Probability = Infraction Number / sum(Infraction Number)
head(4, 'Table A3: Prior Probability = Infraction Number / sum (the paper: p_l = NUM_l / sum NUM_l)')
p = inf / inf.sum()
r4 = np.round(p, 4)
bad = [i for i in range(n) if abs(r4[i] - pri[i]) > 1e-9]
print(f'  sum of Infraction Number = {inf.sum()}; printed priors sum to {pri.sum():.4f}; correctly rounded priors would sum to {r4.sum():.4f}')
print(f'  round(Infraction/sum, 4) equals the printed prior in {n - len(bad)}/{n} rows; the other {len(bad)} are 0.0001 higher: '
      + ', '.join(f"{rows[i]['Chemical Plant']} (printed {pri[i]}, computed {p[i]:.5f})" for i in bad))
pu = (45 + 96 * u[432:455]) / (45 + 96 * u[432:455]).sum()
print(f'  using the unrounded generated draws instead of the integers: {int((np.round(pu, 4) == pri).sum())}/{n} priors equal the printed ones')

# 5. Table A4 follows from Tables A2/A3-independent parameters (Table 8) and the Table 9 strategy
head(5, 'Table A4 recomputed from Table A2 payoffs, Table 8 parameters and the Table 9 strategy (0.38, 0.31, 0.31, 0)')
g1, g2, Cd, Ca, Rld, Pla = 0.1, 0.5, 10, 40, 600, -1600
x = np.array([0.38, 0.31, 0.31, 0.0])         # (open,open) (open,close) (close,open) (close,close), Table 9
o1, o2 = x[0] + x[1], x[0] + x[2]             # probability the monitoring stations are open in slice 1 / slice 2


def table_a4(Pld, Rla):
    pa1, pa2 = (1 - g2) * Rla + g2 * Pla, (1 - g1) * Rla + g1 * Pla      # release; stations open / closed
    pd1, pd2 = g2 * Rld + (1 - g2) * Pld - Cd, g1 * Rld + (1 - g1) * Pld
    A = lambda o: o * pa1 + (1 - o) * pa2
    D = lambda o: o * pd1 + (1 - o) * pd2
    return [A(o1) + A(o2), D(o1) + D(o2), A(o1) - Ca, D(o1) - o2 * Cd, A(o2) - Ca, D(o2) - o1 * Cd, -2 * Ca, -(o1 + o2) * Cd]


def sig4(v):
    return 0.0 if v == 0 else round(v, 3 - int(math.floor(math.log10(abs(v)))))


pub = np.array([[float(v) for k, v in r.items() if k != 'Chemical plant'] for r in a4])
for label, P, R in (('integers as printed in Table A2', pld, rla),
                    ('unrounded generated draws', -400 + 51 * u[524:547], 800 + 101 * u[501:524])):
    calc = np.array([table_a4(P[i], R[i]) for i in range(n)])
    miss = [(i, j) for i in range(n) for j in range(8) if abs(sig4(calc[i, j]) - pub[i, j]) > 1e-9 * max(1, abs(pub[i, j]))]
    print(f'  using {label}: {n * 8 - len(miss)}/{n * 8} cells equal the computed value rounded to 4 significant digits; '
          f'max |difference| {np.abs(calc - pub).max():.3f}')
    if len(miss) < 5:
        for i, j in miss:
            print(f"    differs: {a4[i]['Chemical plant']}, {list(a4[0])[j + 1]}: printed {pub[i, j]}, computed {calc[i, j]:.4f}")
calc = np.array([table_a4(pld[i], rla[i]) for i in range(n)])
print(f'  AP_Four columns: A_P = {sorted(set(map(float, pub[:, 6])))}, D_P = {sorted(set(map(float, pub[:, 7])))}')
print('  every plant earns more from complying (A_P of AP_Four) than from any release strategy: '
      f'{bool((pub[:, 6] >= pub[:, [0, 2, 4]].max(axis=1) - 1e-9).all())}  (Table 10, gamma2 = 0.5: compliance number 23, defender payoff -13.8)')
print(f'  prior-weighted defender payoff sum(p_l * D_P(AP_Four)) = {float((pri * pub[:, 7]).sum()):.4f} (Table 9 text: -13.8)')

# 6. stream bookkeeping
head(6, 'stream positions of the three published columns (0-based draws of RandomState(5489).random_sample)')
print('  Infraction Number 432-454; unpublished 455-500 (46 draws); Reward for Attacker 501-523; Penalty for Defender 524-546')
print('  Reward and Penalty are adjacent; the 46 draws between Infraction and Reward are not matched to any published column (see README)')

# 7. repeated values
head(7, 'repeats')
vals, cnt = np.unique(inf, return_counts=True)
print('  Infraction Number values used more than once: ' + ', '.join(f'{int(v)} x{int(c)}' for v, c in zip(vals, cnt) if c > 1))
print(f'  the lowest possible printed Infraction Number (45) occurs {int((inf == 45).sum())} times and the maximum observed is {inf.max()}')
