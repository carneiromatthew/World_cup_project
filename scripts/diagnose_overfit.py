# Diagnose GLM overfitting: in-sample vs out-of-sample (time split) + ridge sweep.
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.genmod import families

np.random.seed(42)

fx = pd.read_csv('data/group_fixtures.csv')
WC_TEAMS = set(fx['home_team']) | set(fx['away_team'])

TEAM_NAME_MAP = {
    'Ivory Coast': "Côte d'Ivoire", 'Cape Verde Islands': 'Cabo Verde',
    'Cape Verde': 'Cabo Verde', 'DR Congo': 'Congo DR',
    'Democratic Republic of the Congo': 'Congo DR',
    'Bosnia-Herzegovina': 'Bosnia and Herzegovina',
    'Bosnia & Herzegovina': 'Bosnia and Herzegovina', 'Czechia': 'Czech Republic',
    'Korea Republic': 'South Korea', 'Republic of Korea': 'South Korea',
    'United States': 'USA', 'Curacao': 'Curaçao',
}
def norm(n): return TEAM_NAME_MAP.get(n, n)

raw = pd.read_csv('data/international_results.csv', parse_dates=['date'])
raw['home_team'] = raw['home_team'].apply(norm)
raw['away_team'] = raw['away_team'].apply(norm)

def build_long(df):
    df = df.copy()
    df['weight'] = df['tournament'].apply(lambda t: 0.3 if t == 'Friendly' else 1.0)
    df = df[df['home_team'].isin(WC_TEAMS) | df['away_team'].isin(WC_TEAMS)]
    df = df.dropna(subset=['home_score', 'away_score']).copy()
    df['home_score'] = df['home_score'].clip(upper=5)
    df['away_score'] = df['away_score'].clip(upper=5)
    h = df[['home_team','away_team','home_score','neutral','weight']].copy()
    h.columns = ['team','opponent','goals','neutral','weight']
    h['home'] = (~h['neutral']).astype(int)
    a = df[['away_team','home_team','away_score','neutral','weight']].copy()
    a.columns = ['team','opponent','goals','neutral','weight']
    a['home'] = 0
    return pd.concat([h[['team','opponent','goals','home','weight']],
                      a[['team','opponent','goals','home','weight']]], ignore_index=True)

def poisson_dev(y, mu, w):
    # weighted Poisson deviance
    t = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float((2 * w * (t - (y - mu))).sum())

# ============ 1. FULL-SAMPLE FIT (reproduces notebook) ============
full = raw[raw['date'] >= '2015-01-01']
long_full = build_long(full)
cnt = long_full['team'].value_counts()
valid = set(cnt[cnt >= 10].index)
long_full = long_full[long_full['team'].isin(valid) & long_full['opponent'].isin(valid)].copy()

m = smf.glm('goals ~ C(team) + C(opponent) + home', data=long_full,
            family=families.Poisson()).fit(freq_weights=long_full['weight'], disp=False)
r2_in = 1 - m.deviance / m.null_deviance
print(f"[full in-sample]  n={len(long_full)}  params={len(m.params)}  pseudoR2={r2_in:.4f}")

# ============ 2. TIME SPLIT: train <=2023-12-31, test 2024-2025 ============
tr = raw[(raw['date'] >= '2015-01-01') & (raw['date'] <= '2023-12-31')]
te = raw[raw['date'] >= '2024-01-01']
long_tr = build_long(tr)
cnt = long_tr['team'].value_counts()
valid = set(cnt[cnt >= 10].index)
long_tr = long_tr[long_tr['team'].isin(valid) & long_tr['opponent'].isin(valid)].copy()
long_te = build_long(te)
long_te = long_te[long_te['team'].isin(valid) & long_te['opponent'].isin(valid)].copy()
print(f"train rows={len(long_tr)}  test rows={len(long_te)}")

mtr = smf.glm('goals ~ C(team) + C(opponent) + home', data=long_tr,
              family=families.Poisson()).fit(freq_weights=long_tr['weight'], disp=False)
r2_tr = 1 - mtr.deviance / mtr.null_deviance

# OOS deviance vs null (null = train grand mean)
mu_test = mtr.predict(long_te)
yte = long_te['goals'].values; wte = long_te['weight'].values
dev_test = poisson_dev(yte, mu_test.values, wte)
gm = np.average(long_tr['goals'], weights=long_tr['weight'])
dev_null_test = poisson_dev(yte, np.full(len(yte), gm), wte)
r2_oos = 1 - dev_test / dev_null_test
print(f"[unregularized]  train pseudoR2={r2_tr:.4f}   TEST pseudoR2={r2_oos:.4f}   "
      f"(gap={r2_tr-r2_oos:.4f})")

# ============ 3. RIDGE SWEEP via design matrix ============
import patsy
y_tr, X_tr = patsy.dmatrices('goals ~ C(team) + C(opponent) + home', long_tr, return_type='dataframe')
X_te = patsy.build_design_matrices([X_tr.design_info], long_te)[0]
X_te = pd.DataFrame(X_te, columns=X_tr.columns)
wtr = long_tr['weight'].values

print("\nRidge (L2) sweep — alpha is penalty weight:")
print(f"{'alpha':>8} {'train_R2':>9} {'TEST_R2':>9}")
for alpha in [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
    gm_mod = sm.GLM(y_tr, X_tr, family=families.Poisson(), freq_weights=wtr)
    if alpha == 0:
        res = gm_mod.fit()
    else:
        # don't penalize intercept
        res = gm_mod.fit_regularized(alpha=alpha, L1_wt=0.0)
    mu_tr = res.predict(X_tr)
    dev_tr = poisson_dev(y_tr.values.ravel(), np.asarray(mu_tr).ravel(), wtr)
    dev_null_tr = poisson_dev(y_tr.values.ravel(), np.full(len(y_tr), gm), wtr)
    r2tr = 1 - dev_tr/dev_null_tr
    mu_t = res.predict(X_te)
    dev_t = poisson_dev(yte, np.asarray(mu_t).ravel(), wte)
    r2t = 1 - dev_t/dev_null_test
    print(f"{alpha:>8} {r2tr:>9.4f} {r2t:>9.4f}")
