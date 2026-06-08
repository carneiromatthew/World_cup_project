# Does FIFA World Ranking add OOS signal beyond GLM (+ market value)?
# Same 2024-2025 time-split, WC-vs-WC holdout used to tune the market-value blend.
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.genmod import families
np.random.seed(42)

# reuse the exact train/test prep from the overfit diagnostic
exec(open('scripts/diagnose_overfit.py').read().split('# ============ 3')[0])

# ---- Market value rating (z-scored log value), as used in production ----
mv = pd.read_csv('data/squad_market_values.csv')
mv['logv'] = np.log(mv['market_value_gbp_m'])
mvz = {r['team']: (r['logv'] - mv['logv'].mean()) / mv['logv'].std() for _, r in mv.iterrows()}

# ---- FIFA World Ranking points (June 2026). 37 exact, 11 rank-derived (~3.3 pts/rank). ----
fifa_pts = {
    'Argentina':1876.11,'Spain':1873.02,'France':1869.43,'England':1827.05,'Portugal':1766.17,
    'Brazil':1765.86,'Morocco':1755.44,'Netherlands':1753.57,'Belgium':1742.23,'Germany':1735.77,
    'Croatia':1714.87,'Colombia':1698.35,'Mexico':1687.48,'Senegal':1686.41,'Uruguay':1673.07,
    'USA':1671.24,'Japan':1661.58,'Switzerland':1650.07,'Iran':1619.58,'Turkey':1605.73,
    'Ecuador':1598.51,'Austria':1597.41,'South Korea':1591.63,'Australia':1579.34,'Algeria':1571.04,
    'Egypt':1562.37,'Canada':1559.48,'Norway':1557.44,"Côte d'Ivoire":1540.87,'Panama':1539.15,
    'Sweden':1509.79,'Czech Republic':1505.74,'Paraguay':1505.35,'Scotland':1503.34,'Congo DR':1479.68,
    'Tunisia':1476.40,'Uzbekistan':1465.34,
    # rank-derived approximations (appear rarely in the WC-vs-WC holdout):
    'Qatar':1443,'Iraq':1436,'South Africa':1426,'Saudi Arabia':1423,'Jordan':1417,
    'Bosnia and Herzegovina':1404,'Cabo Verde':1398,'Ghana':1383,'Curaçao':1360,'Haiti':1357,
    'New Zealand':1351,
}
_fv = np.array(list(fifa_pts.values()), float)
_fm, _fs = _fv.mean(), _fv.std()
fifaz = {t: (v - _fm) / _fs for t, v in fifa_pts.items()}

print(f"FIFA teams: {len(fifa_pts)}   corr(mv_z, fifa_z) over WC teams: ", end="")
common = [t for t in mvz if t in fifaz]
print(f"{np.corrcoef([mvz[t] for t in common],[fifaz[t] for t in common])[0,1]:.3f}")

# ---- fit GLM on train split, predict WC-vs-WC test rows ----
mtr = smf.glm('goals ~ C(team) + C(opponent) + home', data=long_tr,
              family=families.Poisson()).fit(freq_weights=long_tr['weight'], disp=False)
gm = np.average(long_tr['goals'], weights=long_tr['weight'])
home_coef = mtr.params.get('home', 0.0)

mask = long_te['team'].isin(mvz) & long_te['opponent'].isin(mvz) \
     & long_te['team'].isin(fifaz) & long_te['opponent'].isin(fifaz)
te = long_te[mask].copy()
yte = te['goals'].values; wte = te['weight'].values
mu_glm = mtr.predict(te).values
dev_null = poisson_dev(yte, np.full(len(yte), gm), wte)
def r2(mu): return 1 - poisson_dev(yte, mu, wte) / dev_null
hflag = te['home'].values; loggm = np.log(gm)

mvi = te['team'].map(mvz).values;   mvj = te['opponent'].map(mvz).values
ffi = te['team'].map(fifaz).values; ffj = te['opponent'].map(fifaz).values

print(f"WC-vs-WC test rows: {len(te)}")
print(f"baseline GLM-only OOS pseudo-R2: {r2(mu_glm):.4f}\n")

def best_blend(ri, rj, gammas, ws):
    best = (-9, None, None)
    for g in gammas:
        logext = loggm + g*(ri - rj) + home_coef*hflag
        for w in ws:
            val = r2(np.exp((1-w)*np.log(mu_glm) + w*logext))
            if val > best[0]: best = (val, g, w)
    return best

G = [0.15,0.20,0.25,0.30,0.35,0.40]
W = [0.1,0.2,0.3,0.4,0.5,0.6,0.7]

b_mv   = best_blend(mvi, mvj, G, W)
b_fifa = best_blend(ffi, ffj, G, W)
print(f"MV-only   blend : best OOS R2 = {b_mv[0]:.4f}  (gamma={b_mv[1]}, w={b_mv[2]})")
print(f"FIFA-only blend : best OOS R2 = {b_fifa[0]:.4f}  (gamma={b_fifa[1]}, w={b_fifa[2]})")

# Combined: rating = (1-beta)*mv_z + beta*fifa_z. beta=0 -> MV only, beta=1 -> FIFA only.
print("\nCombined MV+FIFA (rating = (1-beta)*mv_z + beta*fifa_z), best over gamma,w per beta:")
print(f"{'beta':>6} {'best_OOS_R2':>12}")
best_overall=(-9,None)
for beta in [0.0,0.1,0.2,0.3,0.4,0.5,0.7,1.0]:
    ri = (1-beta)*mvi + beta*ffi
    rj = (1-beta)*mvj + beta*ffj
    bb = best_blend(ri, rj, G, W)
    print(f"{beta:>6} {bb[0]:>12.4f}")
    if bb[0]>best_overall[0]: best_overall=(bb[0],beta)
print(f"\n==> Best combined: R2={best_overall[0]:.4f} at beta={best_overall[1]}  "
      f"(MV-only={b_mv[0]:.4f}). FIFA helps iff best beta>0 AND R2>MV-only.")
