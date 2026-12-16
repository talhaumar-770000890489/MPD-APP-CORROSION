import numpy as np, pandas as pd, streamlit as st, plotly.graph_objects as go
from mpd_stage2 import FEATURES, train, make_figures

st.set_page_config(page_title="MPD Corrosion Predictor", layout="wide")

@st.cache_resource(show_spinner="Training model...")
def get_model():
    return train()

@st.cache_resource
def get_figures():
    return make_figures(get_model())

m = get_model()
st.title("MP Decomposer Tube Corrosion Predictor")
st.write("The MP Decomposer (E-4102A/B) decomposes residual carbamate in a urea plant. Its SS 316L tubes stay "
         "protected only while a passive oxide layer survives. This tool estimates **Fe in the bottom solution** "
         "as a sign of active corrosion. System boundary: lower exchanger E-4102B.")
st.markdown("**Features:** 3D equipment view, live prediction, corrosion alert, editable scenario table, "
            "model comparison, diagnostics and sensitivity trends.")
st.warning("Educational model trained on synthetic data. Do not use it for plant operating decisions.")

st.header("The problem")
p1, p2 = st.columns(2)
with p1:
    st.markdown("**What happened (FFC Plant-II, 2021)**")
    st.markdown("- A new MP Decomposer was installed in the June 2021 turnaround.\\n"
                "- Within 3 months the lower exchanger E-4102B leaked. 83 tubes were plugged.\\n"
                "- Cause: tubes had low Cr and Ni, so the protective oxide layer did not form well. The plant also ran "
                "hotter (164 °C against 158 °C in the flowsheet) with less passivation air (525 NMC/h).")
with p2:
    st.markdown("**What this app does**")
    st.markdown("- Corroding tubes release iron, so **Fe in the bottom solution** shows corrosion. Normal is about "
                "0.28 ppm; it reached 0.94 ppm in 2021.\\n"
                "- Task: regression. Seven inputs (temperature, air, load, condensate temperature, Cr, Ni, Mo) give a "
                "predicted Fe in ppm.\\n"
                "- Why ML: temperature, oxygen and alloy act together, and no simple equation covers all three.")

spec = [("Bottom temperature (°C)", 150.0, 168.0, 158.0, 0.5),
        ("Passivation air (NMC/h)", 500.0, 610.0, 560.0, 5.0),
        ("Plant load (%)", 80.0, 120.0, 110.0, 1.0),
        ("Condensate inlet temperature (°C)", 200.0, 220.0, 208.0, 0.5),
        ("Tube Cr (wt%)", 15.7, 17.8, 16.6, 0.05),
        ("Tube Ni (wt%)", 9.7, 13.5, 11.0, 0.05),
        ("Tube Mo (wt%)", 1.9, 2.6, 2.1, 0.05)]
st.sidebar.header("Process inputs")
x = pd.DataFrame([[st.sidebar.slider(n, a, b, d, s) for n, a, b, d, s in spec]], columns=FEATURES)
fe = float(m["model"].predict(x)[0])

def status(v):
    # Bands are assumed for this project, guided by ~0.28 ppm normal product Fe.
    if v < 0.30: return "LOW"
    if v < 0.50: return "WATCH"
    return "HIGH"

# ---------------------------------------------------------------- 3D model
def cylinder(cx, cy, z0, z1, r, color, opacity, name, axis="z", n=48):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b = r * np.cos(th), r * np.sin(th)
    u = np.r_[a, a]; v = np.r_[b, b]; w = np.r_[np.full(n, z0), np.full(n, z1)]
    X, Y, Z = (u + cx, v + cy, w) if axis == "z" else (w, u + cx, v + cy)  # axis "x": nozzle along x
    i, j, k = [], [], []
    for t in range(n):
        t2 = (t + 1) % n
        i += [t, t2]; j += [t2, t2 + n]; k += [t + n, t + n]
    return go.Mesh3d(x=X, y=Y, z=Z, i=i, j=j, k=k, color=color, opacity=opacity, name=name,
                     hoverinfo="name", flatshading=True)

def build_3d(fe_ppm):
    ratio = min(fe_ppm / 0.94, 1.0)  # 0.94 ppm = max Fe at MPD bottom in the failure report
    shell_b = f"rgb({int(60 + 195 * ratio)},{int(170 - 110 * ratio)},{int(90 - 50 * ratio)})"
    zb0, zb1 = 0.9, 2.9  # E-4102B between bottom tubesheet and intermediate tubesheet
    z_hot = zb0 + 0.49   # leaks found 490 mm above bottom tubesheet, under the 1st baffle
    fig = go.Figure()
    fig.add_trace(cylinder(0, 0, 0.0, 0.8, 0.45, "#7fb28a", 0.55, "L-4102 bottom holder"))
    fig.add_trace(cylinder(0, 0, zb0, zb1, 0.85, shell_b, 0.22, "E-4102B (condensate side)"))
    fig.add_trace(cylinder(0, 0, 3.0, 5.0, 0.85, "#e0a458", 0.20, "E-4102A (LP steam side)"))
    fig.add_trace(cylinder(0, 0, 5.1, 6.6, 1.0, "#6f9bc4", 0.35, "V-4102 separator"))
    fig.add_trace(cylinder(1.35, 0, 1.2, 1.9, 0.12, "#c0392b", 0.8, "Condensate inlet nozzle", axis="x"))
    # tubes (a representative subset of 870) inside E-4102B
    rng = np.random.default_rng(3)
    rad = 0.72 * np.sqrt(rng.uniform(0, 1, 130)); ang = rng.uniform(0, 2 * np.pi, 130)
    tx, ty = rad * np.cos(ang), rad * np.sin(ang)
    lx, ly, lz = [], [], []
    for a, b in zip(tx, ty):
        lx += [a, a, None]; ly += [b, b, None]; lz += [zb0, zb1, None]
    fig.add_trace(go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", line=dict(color="#8a8f98", width=2),
                               hoverinfo="skip", name="Tubes"))
    # local risk at the 1st-baffle level: highest next to the condensate nozzle
    prox = np.exp(-np.hypot(tx - 0.72, ty) / 0.6)
    risk = np.clip(ratio * (0.35 + 0.65 * prox) * 1.1, 0, 1)
    fig.add_trace(go.Scatter3d(x=tx, y=ty, z=np.full_like(tx, z_hot), mode="markers",
        marker=dict(size=5, color=risk, cmin=0, cmax=1, showscale=True,
                    colorscale=[[0, "#2e9e5b"], [0.5, "#f2c230"], [1, "#c0392b"]],
                    colorbar=dict(title="Local risk", len=0.5)),
        hovertemplate="Tube at 1st baffle<br>risk %{marker.color:.2f}<extra></extra>", name="Risk at 1st baffle"))
    # flow arrows and labels
    flows = [((-1.9, 0, 5.8), (1, 0, 0), "Stripper solution in", "#c0392b"),
             ((0, 0, 7.6), (0, 0, 1), "Gases out", "#c0392b"),
             ((-1.9, 0, 4.0), (1, 0, 0), "LP steam in", "#c0392b"),
             ((2.4, 0, 1.55), (-1, 0, 0), "Condensate in", "#c0392b"),
             ((-1.9, 0, 2.0), (-1, 0, 0), "Condensate out", "#c0392b"),
             ((-1.6, 0, 0.4), (1, 0, 0), "HP vapours + air", "#c0392b"),
             ((1.0, 0, -0.4), (0, 0, -1), "To LP decomposer", "#c0392b")]
    for (px, py, pz), (dx, dy, dz), lab, c in flows:
        fig.add_trace(go.Cone(x=[px], y=[py], z=[pz], u=[dx], v=[dy], w=[dz], sizemode="absolute", sizeref=0.4,
                              showscale=False, colorscale=[[0, c], [1, c]], hoverinfo="skip"))
    lab = [(p[0] + (0.1 if f[0] >= 0 else -0.1), p[1], p[2] + 0.35, t) for p, f, t, _ in flows]
    lab += [(0, 0, 6.0, "V-4102"), (0, 0, 4.0, "E-4102A"), (0, 0, 1.9, "E-4102B"), (0, 0, 0.4, "L-4102")]
    fig.add_trace(go.Scatter3d(x=[a[0] for a in lab], y=[a[1] for a in lab], z=[a[2] for a in lab],
                               mode="text", text=[a[3] for a in lab], textfont=dict(size=12),
                               hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter3d(x=[0.72], y=[0], z=[z_hot + 0.1], mode="text", text=["Failure zone (490 mm)"],
                               textposition="top center", hoverinfo="skip", showlegend=False))
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False,
                                 zaxis_visible=False, camera=dict(eye=dict(x=1.9, y=-1.9, z=0.7))))
    return fig

st.header("3D view of the MP Decomposer")
left, right = st.columns([3, 1])
with left:
    st.plotly_chart(build_3d(fe), use_container_width=True)
    st.caption("Drag to rotate, scroll to zoom. E-4102B turns green to red with predicted Fe. Dots mark tubes "
               "at the 1st baffle, 490 mm above the bottom tubesheet, where the 2021 leaks were found, "
               "hottest next to the condensate inlet nozzle. Schematic, not to scale; 130 of 870 tubes drawn.")
with right:
    st.subheader("Live prediction")
    st.metric("Predicted Fe (ppm)", f"{fe:.3f}")
    s = status(fe)
    if s == "LOW": st.success("LOW: passivation appears stable")
    elif s == "WATCH": st.warning("WATCH: check air flow and temperature, sample more often")
    else: st.error("HIGH: active corrosion likely")
    st.caption("Change the sliders in the sidebar and the model above updates.")

# ---------------------------------------------------------------- editable data
st.header("Edit your own data")
st.write("Change any value, or add rows at the bottom. Predicted Fe and status update straight away.")
base = pd.concat([x] * 4, ignore_index=True)
base.loc[1, FEATURES[0]] = 164.0; base.loc[1, FEATURES[1]] = 525.0   # start-up conditions of 2021
base.loc[2, FEATURES[0]] = 156.0; base.loc[2, FEATURES[1]] = 595.0   # post-shutdown strategy
base.loc[3, FEATURES[4]] = 15.8;  base.loc[3, FEATURES[5]] = 9.9     # ASTM minimum alloy
names = [s_[0] for s_ in spec]
edit = st.data_editor(base.set_axis(names, axis=1), num_rows="dynamic", use_container_width=True)
ed = edit.set_axis(FEATURES, axis=1)
res = edit.copy()
res["Predicted Fe (ppm)"] = m["model"].predict(ed).round(3)
res["Status"] = res["Predicted Fe (ppm)"].map(status)
st.dataframe(res[["Predicted Fe (ppm)", "Status"]], use_container_width=True)
pick_row = st.selectbox("Show a table row in the 3D model", list(res.index), index=0)
st.plotly_chart(build_3d(float(res.loc[pick_row, "Predicted Fe (ppm)"])), use_container_width=True, key="row3d")

# ---------------------------------------------------------------- sensitivity
st.header("Sensitivity trends")
pick = st.selectbox("Vary one input, others fixed at sidebar values", names)
i = names.index(pick)
grid = pd.concat([x] * 60, ignore_index=True)
grid[FEATURES[i]] = np.linspace(spec[i][1], spec[i][2], 60)
st.line_chart(pd.DataFrame({pick: grid[FEATURES[i]], "Fe (ppm)": m["model"].predict(grid)}), x=pick, y="Fe (ppm)")
why = ["Corrosion is thermally activated; the rule of thumb is a doubled rate per 10 °C.",
       "More air supplies more oxygen to rebuild the chromium oxide layer.",
       "Higher throughput is assumed to raise corrosion product pickup mildly.",
       "Hotter condensate raises tube metal temperature, worst near the inlet nozzle.",
       "Chromium forms the protective oxide, so more Cr gives a more stable passive layer.",
       "Nickel slows corrosion once it has started.",
       "Molybdenum improves resistance to local breakdown of the passive film."]
st.info(why[i])

st.header("Model performance")
st.dataframe(m["table"].round(4))

st.header("Live graphs (change with your inputs)")
Xte, yte = m["Xte"], m["yte"]
lg1, lg2 = st.columns(2)
with lg1:
    t = np.linspace(150, 168, 60)
    air0 = float(x.iloc[0, 1])
    f = go.Figure()
    for a in [max(500.0, air0 - 40), air0, min(610.0, air0 + 40)]:
        g = pd.concat([x] * 60, ignore_index=True); g[FEATURES[0]] = t; g[FEATURES[1]] = a
        f.add_trace(go.Scatter(x=t, y=m["model"].predict(g), mode="lines", name=f"{a:.0f} NMC/h",
                               line=dict(width=4 if a == air0 else 2)))
    f.add_trace(go.Scatter(x=[x.iloc[0, 0]], y=[fe], mode="markers", name="Your input",
                           marker=dict(size=13, color="black", symbol="x")))
    f.update_layout(title="Fe vs temperature at your other inputs", xaxis_title="Bottom temperature (°C)",
                    yaxis_title="Predicted Fe (ppm)", height=380, margin=dict(t=50))
    st.plotly_chart(f, use_container_width=True, key="live_t")
    st.caption("The thick curve uses your air flow; the thin curves use 40 NMC/h less and more. The cross is your "
               "current prediction. Lower air lifts the curve: less oxygen means a weaker oxide layer.")
with lg2:
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=Xte[FEATURES[0]], y=yte, mode="markers", name="Test samples",
                            marker=dict(size=5, opacity=0.4)))
    f2.add_trace(go.Scatter(x=[x.iloc[0, 0]], y=[fe], mode="markers", name="Your input",
                            marker=dict(size=13, color="black", symbol="x")))
    f2.update_layout(title="Where you sit among test data", xaxis_title="Bottom temperature (°C)",
                     yaxis_title="Fe (ppm)", height=380, margin=dict(t=50))
    st.plotly_chart(f2, use_container_width=True, key="live_pos")
    st.caption("Dots are unseen test samples, which also differ in air, alloy and load, so they scatter. "
               "A cross far above the cloud means your mix of inputs is worse than typical.")

st.header("Nine graphs: data, diagnostics and trends")
st.caption("These nine describe the data and the trained model, so they do not change with the sliders.")
cols = st.columns(2)
for n, (fig, note) in enumerate(get_figures()):
    with cols[n % 2]:
        st.pyplot(fig); st.caption(note)

st.header("Engineering interpretation")
tab = m["table"]; opt, lin = tab.loc["Optimised (boosting)"], tab.loc["Baseline (linear)"]

st.subheader("1. What the model scores mean")
st.write(f"On unseen test data the boosting model has R² = {opt['R2']:.3f}, RMSE = {opt['RMSE_ppm']:.3f} ppm and "
         f"MAE = {opt['MAE_ppm']:.3f} ppm. A typical error of about {opt['MAE_ppm']:.2f} ppm Fe is small next to the "
         f"0.28 ppm normal product Fe and the 0.94 ppm worst case in the 2021 failure, so the alarm bands "
         f"(0.30 and 0.50 ppm) can be told apart. The linear baseline reaches R² = {lin['R2']:.3f}, RMSE = "
         f"{lin['RMSE_ppm']:.3f} ppm. Corrosion is exponential in temperature, so a straight line cannot follow it; "
         f"boosting can. These scores show how well the model recovers the assumed relations in synthetic data, "
         f"not its accuracy on a real plant.")

st.subheader("2. Which input matters most at your current settings")
rows = []
for k, (n, a, b, d, s_) in enumerate(spec):
    lo, hi = x.copy(), x.copy(); lo[FEATURES[k]] = a; hi[FEATURES[k]] = b
    flo, fhi = float(m["model"].predict(lo)[0]), float(m["model"].predict(hi)[0])
    rows.append([n, flo, fhi, abs(fhi - flo)])
sw = pd.DataFrame(rows, columns=["Input", "Fe at slider min (ppm)", "Fe at slider max (ppm)", "Swing (ppm)"])
sw = sw.sort_values("Swing (ppm)", ascending=False).reset_index(drop=True)
st.dataframe(sw.round(3), use_container_width=True)
st.write(f"With the other inputs fixed at your sidebar values, **{sw.loc[0, 'Input']}** moves predicted Fe the most "
         f"({sw.loc[0, 'Swing (ppm)']:.2f} ppm across its range), followed by {sw.loc[1, 'Input']} "
         f"({sw.loc[1, 'Swing (ppm)']:.2f} ppm). Operators can change temperature and air at run time. Cr, Ni and Mo are "
         f"fixed by the tube material bought, which is why the 2021 failure could not be undone by operation alone.")

st.subheader("3. Does the model follow the 10 °C rule?")
t_lo, t_hi = x.copy(), x.copy(); t_lo[FEATURES[0]] = 150.0; t_hi[FEATURES[0]] = 160.0
f_lo, f_hi = float(m["model"].predict(t_lo)[0]), float(m["model"].predict(t_hi)[0])
ratio = (f_hi - 0.08) / max(f_lo - 0.08, 1e-6)  # 0.08 ppm is the background Fe assumed in the synthetic data
st.write(f"Going from 150 °C to 160 °C raises predicted Fe from {f_lo:.3f} to {f_hi:.3f} ppm. After removing the "
         f"0.08 ppm background assumed in the data, the corrosion part grows about {ratio:.1f} times, close to the "
         f"rule of thumb that the rate doubles per 10 °C (Stamicarbon). This is expected: the rule was built into "
         f"the synthetic data, and the model has learned it back.")

st.subheader("4. Check against the 2021 failure of the new E-4102B")
def case(T, air, load, mc):
    c = pd.DataFrame([[T, air, load, mc, 16.65, 10.09, 2.03]], columns=FEATURES)  # new-tube MTC: Cr, Ni, Mo
    return float(m["model"].predict(c)[0])
f1, f2 = case(164, 525, 117, 208), case(156, 595, 110, 205)
st.dataframe(pd.DataFrame({
    "Case": ["Start-up, June 2021", "After shutdown, Oct 2021"],
    "Bottom T (°C)": [164, 156], "Air (NMC/h)": [525, 595],
    "Model Fe (ppm)": [round(f1, 3), round(f2, 3)], "Plant report Fe (ppm)": ["up to 0.94", "about 0.29"]}),
    hide_index=True, use_container_width=True)
st.write(f"Using the tube analysis from the material certificate (Cr 16.65, Ni 10.09, Mo 2.03 wt%), the model predicts "
         f"{f1:.2f} ppm at start-up and {f2:.2f} ppm after the corrective settings, a fall of "
         f"{100 * (f1 - f2) / f1:.0f}%. The direction matches the plant: lower temperature and more passivation air "
         f"brought Fe down, and the size is close to the plant values. This closeness is expected, "
         f"not proof: the synthetic data were built from this very report, so it is a consistency check "
         f"and not an independent validation.")

st.subheader("5. Reading your current prediction")
s = status(fe)
msg = {"LOW": "The passive chromium oxide layer is predicted to hold. Keep air flow and temperature as they are and "
               "keep the routine Fe sampling at the decomposer outlet.",
       "WATCH": "Passivation is under strain. Raise passivation air, lower the bottom temperature towards the "
                "158 °C flowsheet value, and sample Fe more often.",
       "HIGH": "Active corrosion is likely. Corrosion can reach tens of mm/year once the oxide layer is lost, against "
               "under 0.1 mm/year while passive. In the 2021 case, once corrosion started, process changes only "
               "slowed it. Act early."}[s]
st.write(f"At {x.iloc[0, 0]:.1f} °C and {x.iloc[0, 1]:.0f} NMC/h the predicted Fe is **{fe:.3f} ppm ({s})**. {msg} "
         "Lowering temperature moves decomposition load downstream, so check the low-pressure section and stay "
         "within licensor limits.")

st.subheader("6. Why the damage sits at the 1st baffle")
st.write("In the 3D view the highest-risk tubes are those beside the condensate inlet nozzle at the 1st baffle. "
         "The hottest metal is there, so the rate is highest. Tubes under a baffle also carry more mechanical stress, "
         "so they rupture first. Tubes with lower Cr or Ni within the same bundle start corroding first.")

st.subheader("7. Limits of this model")
st.write("Valid only inside the slider ranges. The alert bands are assumptions. Importance (graph 8) shows what the "
         "model uses, not proof of cause. Scatter widens at high Fe (graphs 5 and 6), so treat high predictions as an "
         "alarm, not an exact value. Time-dependent damage, tube position and start-up/shutdown cycling "
         "(a cause at Engro) are not modelled.")
