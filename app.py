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

st.header("Nine graphs: data, diagnostics and trends")
cols = st.columns(2)
for n, (fig, note) in enumerate(get_figures()):
    with cols[n % 2]:
        st.pyplot(fig); st.caption(note)

st.header("Engineering interpretation")
st.write("Graph 8 ranks the drivers. Temperature speeds up metal dissolution, "
         "while oxygen and alloying elements keep the passive layer intact. A high prediction can be countered by "
         "lowering bottom temperature or raising passivation air, within licensor limits; lower temperature shifts "
         "decomposition load downstream. Alloy content is fixed at procurement. Residual scatter widens at high Fe, "
         "so predictions there are less certain. Importance shows what the model uses, not proof of cause.")
