# %% [markdown]
# # MP Decomposer (E-4102B) tube corrosion: ML pipeline
# **Task:** regression. Predict dissolved Fe (ppm) at the decomposer bottom, an online indicator of active corrosion.
# **Why ML:** passivation depends on temperature, oxygen supply and alloy content together; no simple mechanistic equation covers this.
# **Data:** SYNTHETIC. Generated from trends in a failure analysis and process manual. It is not plant data.
# %%
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

FEATURES = ["bottom_temp_C", "passivation_air_NMC_h", "plant_load_pct",
            "condensate_in_C", "Cr_pct", "Ni_pct", "Mo_pct"]
TARGET = "Fe_ppm"
CSV = Path("mpd_data.csv")

# %% [markdown]
# ## 1. Synthetic data
# Assumptions: corrosion rate doubles per 10 °C; more passivation air and more Cr, Ni, Mo suppress it. Noise, missing values and lab outliers are added.
# %%
def generate_data(n=1500, seed=42):
    r = np.random.default_rng(seed)
    T, air = r.uniform(150, 168, n), r.uniform(500, 610, n)
    load, mc = r.uniform(80, 120, n), r.uniform(200, 220, n)
    cr, ni, mo = r.uniform(15.7, 17.8, n), r.uniform(9.7, 13.5, n), r.uniform(1.9, 2.6, n)
    severity = (2 ** ((T - 158) / 10) * np.exp(-(air - 560) / 70) * np.exp(-(cr - 16.6) / 1.1)
                * np.exp(-(ni - 11) / 6) * np.exp(-(mo - 2.2) / 1.5)
                * (load / 100) ** 0.5 * (1 + 0.015 * (mc - 210)))
    fe = (0.08 + 0.30 * severity) * r.lognormal(0, 0.10, n)
    df = pd.DataFrame(np.column_stack([T, air, load, mc, cr, ni, mo, fe]),
                      columns=FEATURES + [TARGET]).round(3)
    for col in ["passivation_air_NMC_h", "condensate_in_C", "Ni_pct"]:
        df.loc[r.choice(n, 25, replace=False), col] = np.nan
    df.loc[r.choice(n, 12, replace=False), TARGET] = r.uniform(4, 8, 12).round(3)
    return df

# %% [markdown]
# ## 2. Preprocessing
# - **Outliers:** Fe above 3 ppm is treated as sample contamination (the reported plant maximum was 0.94 ppm) and removed.
# - **Missing values:** median imputation, robust to skew, fitted on training folds only (no leakage).
# - **Scaling:** standardisation, so linear coefficients are comparable. Trees do not need it.
# - **Split:** 80 % train, 20 % unseen test.
# %%
def load_split(df=None):
    if df is None:
        if not CSV.exists():
            generate_data().to_csv(CSV, index=False)
        df = pd.read_csv(CSV)
    clean = df[df[TARGET] <= 3]
    return train_test_split(clean[FEATURES], clean[TARGET], test_size=0.2, random_state=42)

def pipe(model):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("model", model)])

def metrics(y, p):
    return {"R2": r2_score(y, p), "RMSE_ppm": mean_squared_error(y, p) ** 0.5,
            "MAE_ppm": mean_absolute_error(y, p)}

# %% [markdown]
# ## 3. Baseline and optimised model
# Baseline: linear regression (simple and interpretable). Optimised: gradient boosting (captures the exponential temperature effect and interactions), tuned by 5-fold grid search.
# %%
def train(df=None):
    Xtr, Xte, ytr, yte = load_split(df)
    base = pipe(LinearRegression()).fit(Xtr, ytr)
    grid = GridSearchCV(pipe(GradientBoostingRegressor(random_state=42)),
                        {"model__n_estimators": [200, 400], "model__max_depth": [2, 3],
                         "model__learning_rate": [0.03, 0.08]},
                        cv=5, scoring="neg_root_mean_squared_error").fit(Xtr, ytr)
    best = grid.best_estimator_
    table = pd.DataFrame({"Baseline (linear)": metrics(yte, base.predict(Xte)),
                          "Optimised (boosting)": metrics(yte, best.predict(Xte))}).T
    return {"model": best, "table": table, "params": grid.best_params_,
            "data": pd.concat([Xtr.assign(**{TARGET: ytr}), Xte.assign(**{TARGET: yte})]),
            "Xte": Xte, "yte": yte, "pred": best.predict(Xte)}

# %% [markdown]
# ## 4. Diagnostic and trend graphs
# Each graph has a short engineering reading. All trends describe the synthetic data and the model fitted to it.
# %%
NAMES = ["Bottom temperature (°C)", "Passivation air (NMC/h)", "Plant load (%)",
         "Condensate inlet (°C)", "Cr (wt%)", "Ni (wt%)", "Mo (wt%)"]

def new_fig(title, xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return fig, ax

def make_figures(out):
    df = out["data"]
    y, p, figs = out["yte"], out["pred"], []
    def add(fig, note):
        fig.tight_layout(); figs.append((fig, note)); plt.close(fig)

    fig, ax = new_fig("Fe distribution", "Fe (ppm)", "Samples"); ax.hist(df[TARGET], bins=40)
    add(fig, "Most samples are low, with a long high-Fe tail: severe corrosion needs several bad conditions together.")

    fig, ax = new_fig("Correlation matrix"); c = df.corr(); im = ax.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=90); ax.set_yticks(range(len(c)), c.columns); fig.colorbar(im)
    add(fig, "Temperature has a positive link with Fe; air and Cr have negative links.")

    for k, col, note in [(3, FEATURES[0], "Fe rises faster at higher temperature, consistent with thermally activated corrosion."),
                         (4, FEATURES[1], "More oxygen helps keep the chromium oxide film intact, so Fe tends to fall.")]:
        label = NAMES[FEATURES.index(col)]
        fig, ax = new_fig(f"Fe vs {label}", label, "Fe (ppm)"); ax.scatter(df[col], df[TARGET], s=5, alpha=.4)
        add(fig, note)

    fig, ax = new_fig("Parity plot (test data)", "Actual Fe (ppm)", "Predicted Fe (ppm)")
    ax.scatter(y, p, s=10); ax.axline((.3, .3), slope=1, color="k")
    add(fig, "Points near the line are accurate predictions; scatter grows at high Fe.")

    fig, ax = new_fig("Residuals vs predicted", "Predicted Fe (ppm)", "Residual (ppm)")
    ax.scatter(p, y - p, s=10); ax.axhline(0, color="k")
    add(fig, "A widening spread means high predictions are less certain.")

    fig, ax = new_fig("Residual distribution", "Residual (ppm)", "Samples"); ax.hist(y - p, bins=30)
    add(fig, "A peak near zero suggests little overall bias.")

    imp = permutation_importance(out["model"], out["Xte"], y, n_repeats=10, random_state=42).importances_mean
    order = np.argsort(imp)
    fig, ax = new_fig("Permutation importance", "Drop in R² when shuffled")
    ax.barh([NAMES[i] for i in order], imp[order])
    add(fig, "Longer bars are stronger drivers in the model. This is not proof of cause.")

    fig, ax = new_fig("Temperature sensitivity at three air flows", NAMES[0], "Predicted Fe (ppm)")
    t = np.linspace(150, 168, 60)
    for air in [520, 560, 600]:
        g = pd.DataFrame([out["Xte"].median()] * 60); g[FEATURES[0]] = t; g[FEATURES[1]] = air
        ax.plot(t, out["model"].predict(g), label=f"{air} NMC/h")
    ax.legend()
    add(fig, "Higher air flow lowers the curve: oxygen supply partly offsets the temperature effect.")
    return figs

# %%
if __name__ == "__main__" and "get_ipython" not in globals():
    out = train()
    print(out["table"].round(4)); print(out["params"])
    for n, (fig, note) in enumerate(make_figures(out), 1):
        fig.savefig(f"graph{n}.png", dpi=130)
        print(f"graph{n}.png:", note)

# %%
if "get_ipython" in globals():
    from IPython.display import display
    for fig, note in make_figures(train()):
        display(fig); print(note)

# %% [markdown]
# ## 4. Physical meaning
# RMSE and MAE are the typical prediction error in ppm Fe. R² is the share of Fe variation explained. Error grows at high Fe (multiplicative noise), so treat high predictions as an alarm, not an exact value. These scores show how well the model recovers the assumed relations, **not** its accuracy on a real plant.
