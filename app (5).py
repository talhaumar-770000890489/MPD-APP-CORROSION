import numpy as np, pandas as pd, matplotlib, streamlit as st, plotly.graph_objects as go
from mpd_stage2 import FEATURES, train, make_figures

st.set_page_config(page_title="MPD Corrosion Predictor", layout="wide")

@st.cache_resource(show_spinner="Training model...")
def get_model(df):
    return train(df)

@st.cache_resource
def figures(df, col):
    with matplotlib.rc_context({"axes.prop_cycle": matplotlib.cycler(color=[col, "#ff7f0e", "#2ca02c"])}):
        return make_figures(get_model(df))

SPEC = [("Bottom temperature (°C)", 150.0, 168.0, 158.0, 0.5), ("Passivation air (NMC/h)", 500.0, 610.0, 560.0, 5.0),
        ("Plant load (%)", 80.0, 120.0, 110.0, 1.0), ("Condensate inlet temperature (°C)", 200.0, 220.0, 208.0, 0.5),
        ("Tube Cr (wt%)", 15.7, 17.8, 16.6, 0.05), ("Tube Ni (wt%)", 9.7, 13.5, 11.0, 0.05), ("Tube Mo (wt%)", 1.9, 2.6, 2.1, 0.05)]
NAMES = [s[0] for s in SPEC]
WHY = ["Corrosion is thermally activated: the rate roughly doubles per 10 °C, and hot tube metal near the condensate inlet fails first.",
       "Oxygen in the passivation air rebuilds the chromium oxide film that protects the steel.",
       "Higher throughput raises flow and heat duty, which mildly raises corrosion-product pickup.",
       "Hotter condensate raises tube metal temperature, most strongly around the inlet nozzle.",
       "Chromium forms the protective oxide, so more Cr gives a more stable passive layer.",
       "Nickel slows corrosion once it has started.",
       "Molybdenum improves resistance to local breakdown of the passive film."]

# ---------- sidebar ----------
st.sidebar.header("Data")
up = st.sidebar.file_uploader("Upload your own CSV (optional)", type="csv")
df = pd.read_csv(up if up else "mpd_data.csv")
need = FEATURES + ["Fe_ppm"]
if not set(need) <= set(df.columns):
    st.error("CSV must contain these columns: " + ", ".join(need)); st.stop()
df = df[need].apply(pd.to_numeric, errors="coerce").dropna(subset=["Fe_ppm"])
if (df.Fe_ppm <= 3).sum() < 50 or (df[FEATURES].nunique() < 2).any():
    st.error("Need at least 50 rows with Fe up to 3 ppm, and every input must vary."); st.stop()
st.sidebar.caption(f"{len(df)} rows loaded" + ("" if up else " (built-in synthetic dataset)"))
m = get_model(df); model = m["model"]

st.sidebar.header("Limits and colours")
crit = st.sidebar.number_input("Critical Fe (ppm): tubes start leaking", 0.35, 2.0, 0.50, 0.05)
watch = st.sidebar.number_input("Watch Fe (ppm)", 0.10, crit - 0.05, min(0.30, crit - 0.05), 0.05)
graph_c = st.sidebar.color_picker("Graphs", "#1f77b4")
low_c = st.sidebar.color_picker("Low risk", "#2ecc71")
watch_c = st.sidebar.color_picker("Watch", "#f39c12")
high_c = st.sidebar.color_picker("Critical / leaking", "#e74c3c")

st.sidebar.header("Process inputs")
spec = [(n, float(df[f].min()), float(df[f].max()), float(min(max(d, df[f].min()), df[f].max())), st_)
        for f, (n, a, b, d, st_) in zip(FEATURES, SPEC)]
x = pd.DataFrame([[st.sidebar.slider(n, a, b, d, st_) for n, a, b, d, st_ in spec]], columns=FEATURES)
v = x.iloc[0]; fe = float(model.predict(x)[0])
level = 0 if fe < watch else 1 if fe < crit else 2
colour = [low_c, watch_c, high_c][level]
status = ["NORMAL: passivation stable", "WATCH: corrosion risk rising", "CRITICAL: tube leakage"][level]

# tube damage mapping (illustrative): 0 % at critical Fe, 9.5 % (83 of 870 tubes, as in the failure report) at critical + 0.44 ppm
frac = 0.0 if fe < crit else min(0.40, 0.095 * (fe - crit) / 0.44)
n_leak_real = int(round(frac * 870))

# ---------- intro ----------
st.title("MP Decomposer Tube Corrosion Predictor")
st.subheader("Problem description")
st.markdown("""
**What is the equipment?** E-4102A/B is the Medium Pressure (MP) Decomposer of Urea Plant-II. It is a vertical tubular heat exchanger with 870 SS 316L tubes, split into two compartments: E-4102A (top, heated by boosted low pressure steam) and E-4102B (bottom, heated by steam condensate).

**What is its purpose?** The urea solution leaving the HP stripper (E-4101) still contains unconverted carbamate. The MP Decomposer heats this solution to decompose the carbamate into NH₃ and CO₂, which are recovered, and sends the urea solution on to the LP Decomposer.

**Why was this one installed?** The old MP Decomposer, in service since 1993 (about 28 years), had reliability problems: intermediate tube sheet bypassing, tube leakage and wall thinning. A new exchanger was installed during Turnaround-2021.

**What went wrong?** The plant started up on 29 June 2021 with the new exchanger:
- Discoloured urea prills were reported in July, and Fe, Cr and Ni levels showed active corrosion.
- Leakage in the bottom compartment (E-4102B) was confirmed on 22 September 2021.
- The plant was shut down on 25 October 2021. Of 870 tubes, 83 had corrosion deposits and 44 of these were leaking. All 83 were plugged.

**Why did it happen?** The failure analysis attributed it mainly to low Cr and Ni content in the new tubes, which gave poor passivation. The bottom temperature, above the process design value of 158 °C, and hot tube metal near the condensate inlet added to the corrosion.

**Why this app?** Corrosion was recognised only after it had already started. This app predicts Fe in the MP Decomposer bottom solution from operating conditions and tube chemistry, to show the corrosion risk early and which parameters drive it.
""")

st.write("The MP Decomposer (E-4102A/B) of a urea plant decomposes residual carbamate. Its SS 316L tubes stay protected "
         "only while a passive oxide layer survives. This tool predicts **Fe in the bottom solution**; high Fe means the tubes are "
         "corroding. Boundary: separator V-4102, exchangers E-4102A/B, bottom holder L-4102.")
st.markdown("**Features:** live prediction, animated 3D unit with tube leakage, critical limit of every parameter, graph chooser.")

c1, c2, c3 = st.columns(3)
c1.metric("Predicted Fe (ppm)", f"{fe:.3f}")
c2.metric("Critical Fe limit (ppm)", f"{crit:.2f}", f"{fe - crit:+.3f} vs limit", delta_color="inverse")
c3.metric("Tubes expected leaking", f"{n_leak_real} of 870", f"{frac*100:.1f} %", delta_color="inverse")
[st.success, st.warning, st.error][level](status)

# ---------- 3D ----------
st.header("3D model of the MP Decomposer (live, animated)")
st.caption("Everything is transparent. Moving dots are the streams: names show IN and OUT. Change the sliders and the model, colours and leaks update.")
fig = go.Figure(); ang = np.linspace(0, 2 * np.pi, 41)
FLAT = dict(ambient=1, diffuse=0, specular=0)
def shell(z0, z1, r, col, name, info, op=0.10):
    A, Z = np.meshgrid(ang, [z0, z1])
    fig.add_trace(go.Surface(x=r*np.cos(A), y=r*np.sin(A), z=Z, opacity=op, showscale=False, lighting=FLAT,
                             colorscale=[[0, col], [1, col]], name=name, hovertemplate=name + "<br>" + info + "<extra></extra>"))
def disc(z, r, col, name):
    R, A = np.meshgrid([0, r], ang)
    fig.add_trace(go.Surface(x=R*np.cos(A), y=R*np.sin(A), z=np.full_like(R, z), opacity=0.12, showscale=False, lighting=FLAT,
                             colorscale=[[0, col], [1, col]], name=name, hovertemplate=name + "<extra></extra>"))
pts = [(i, j) for i in np.linspace(-.8, .8, 7) for j in np.linspace(-.8, .8, 7) if i*i + j*j <= .75]
order = sorted(pts, key=lambda p: (p[0] - 1) ** 2 + p[1] ** 2)       # nearest the condensate nozzle first
n_leak = 0 if frac == 0 else max(1, int(round(frac * len(pts) * 2.5)))   # x2.5: shown tubes are only a sample of 870
leaking = set(order[:min(n_leak, len(pts))])
def tubes(pp, z0, z1, col, name, w=4):
    X, Y, Z = [], [], []
    for i, j in pp: X += [i, i, None]; Y += [j, j, None]; Z += [z0, z1, None]
    fig.add_trace(go.Scatter3d(x=X, y=Y, z=Z, mode="lines", line=dict(color=col, width=w), name=name, hoverinfo="name", showlegend=False))
shell(0, 1, .7, "#27ae60", "Bottom holder L-4102", f"Fe {fe:.3f} ppm")
shell(1, 4, 1, colour, "Lower exchanger E-4102B", f"Bottom {v.bottom_temp_C:.1f} °C | Condensate {v.condensate_in_C:.1f} °C | Cr {v.Cr_pct:.2f} %", 0.14)
shell(4, 7, 1, "#95a5a6", "Upper exchanger E-4102A", "Heated by boosted LP steam")
shell(7, 9, 1.15, "#3498db", "Separator V-4102", f"Load {v.plant_load_pct:.0f} %")
disc(1, 1, "#34495e", "Bottom tube sheet"); disc(4, 1, "#34495e", "Intermediate tube sheet")
fig.add_trace(go.Surface(x=[[.8, .8], [.8, .8]], y=[[-.35, .35], [-.35, .35]], z=[[1.95, 1.95], [2.45, 2.45]], opacity=0.15, showscale=False,
                         lighting=FLAT, colorscale=[[0, "#e67e22"], [1, "#e67e22"]], name="Impingement plate", hovertemplate="Impingement plate<extra></extra>"))
tubes([p for p in pts if p not in leaking], 1, 4, colour, "Lower tubes"); tubes(pts, 4, 7, "#7f8c8d", "Upper tubes")
tubes(list(leaking), 1, 4, high_c, "LEAKING tubes", 8)
fig.add_trace(go.Scatter3d(x=[2.8, 1], y=[0, 0], z=[2.2, 2.2], mode="lines", line=dict(color="#7f8c8d", width=14), opacity=.3, name="Condensate nozzle", hoverinfo="name", showlegend=False))
for z in [2.5, 3.0, 3.5]:
    fig.add_trace(go.Scatter3d(x=np.cos(ang), y=np.sin(ang), z=[z]*41, mode="lines", line=dict(color="#555", width=3), hoverinfo="skip", showlegend=False))
for (i, j) in leaking:
    fig.add_trace(go.Scatter3d(x=[i], y=[j], z=[2.45], mode="markers", marker=dict(size=6, color=high_c, symbol="x"), hoverinfo="skip", showlegend=False))

def along(path, t):
    P = np.array(path, float); c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    d = (np.asarray(t) % 1) * c[-1]
    return [np.interp(d, c, P[:, k]) for k in range(3)]
def lane(dx, dy):
    return [(-2.8, 0, 8.4), (-1.2, 0, 8.4), (dx, dy, 7.8), (dx, dy, 0.6), (0, -.8, .5), (0, -3.2, .5)]
streams = [  # name, colour, paths, in label, out label
    ("Urea solution", "#d35400", [lane(-.35, -.2), lane(0, .35), lane(.35, -.2)], f"Urea solution IN (load {v.plant_load_pct:.0f} %)", f"Decomposed product OUT to LP decomposer (bottom {v.bottom_temp_C:.0f} °C)"),
    ("LP steam", "#5dade2", [[(-2.8, 0, 6.5), (-.6, .5, 6.2), (.6, -.5, 5.2), (-2.8, 0, 4.5)]], "LP steam IN", "Steam condensate OUT"),
    ("Condensate", "#16a085", [[(2.8, 0, 2.2), (.85, 0, 2.2), (.5, .4, 3.0), (-.5, -.4, 3.5), (2.8, 0, 3.8)]], f"Hot condensate IN ({v.condensate_in_C:.0f} °C)", "Condensate OUT"),
    ("Air + vapour", "#7f8c8d", [[(-2.8, .6, .5), (-.6, .3, .6), (.6, .3, 1.0), (.6, .3, 7.8), (.6, 0, 8.6), (.6, 0, 10.2)]], f"Passivation air + HP vapour IN ({v.passivation_air_NMC_h:.0f} NMC/h)", "Off-gas OUT")]
lx, ly, lz, lt, lp = [], [], [], [], []
for name, col, paths, tin, tout in streams:
    a, b = paths[0][0], paths[0][-1]
    lx += [a[0], b[0]]; ly += [a[1], b[1]]; lz += [a[2], b[2]]; lt += ["▶ " + tin, tout + " ▶"]
    lp += ["middle left" if a[0] < 0 else "middle right", "middle left" if b[0] < 0 else "middle right" if b[0] > 0 else "top center"]
lp[1] = "bottom center"; lp[-1] = "top center"
lx += [-1.1, -1.1, 1.1, .8, 0]; ly += [0, 0, 0, 0, 0]; lz += [1, 4, 2.5, 2.2, 10.9]
lt += ["Bottom tube sheet", "Intermediate tube sheet", "1st baffle (leak zone)", "Impingement plate", status]
lp += ["middle left", "middle left", "middle right", "bottom center", "top center"]
fig.add_trace(go.Scatter3d(x=lx, y=ly, z=lz, text=lt, mode="text", textposition=lp, textfont=dict(size=11, color=["#333"] * (len(lt) - 1) + [colour]),
                           showlegend=False, hoverinfo="skip"))
fig.data[-1].textfont.size = 11
P, F = 10, 40
idx, specs = [], []
for name, col, paths, tin, tout in streams:
    for path in paths:
        idx.append(len(fig.data)); specs.append((path, np.arange(P) / P))
        fig.add_trace(go.Scatter3d(x=[0]*P, y=[0]*P, z=[0]*P, mode="markers", marker=dict(size=4, color=col), name=name, hoverinfo="name", showlegend=False))
if leaking:
    lk = [[(i, j, 2.45), (i, j, 1.0), (i, j, .35)] for i, j in leaking]
    for path in lk:
        idx.append(len(fig.data)); specs.append((path, np.arange(4) / 4))
        fig.add_trace(go.Scatter3d(x=[0]*4, y=[0]*4, z=[0]*4, mode="markers", marker=dict(size=4, color=high_c), name="Leaking condensate", hoverinfo="name", showlegend=False))
frames = []
for k in range(F):
    fr = []
    for path, ph in specs:
        X, Y, Z = along(path, ph + k / F); fr.append(go.Scatter3d(x=X, y=Y, z=Z))
    frames.append(go.Frame(data=fr, traces=idx, name=str(k)))
fig.frames = frames
for tr, (path, ph) in zip(idx, specs):
    X, Y, Z = along(path, ph); fig.data[tr].update(x=X, y=Y, z=Z)
fig.update_layout(height=720, margin=dict(l=0, r=0, t=0, b=0), uirevision="mpd", showlegend=False,
    scene=dict(aspectmode="manual", aspectratio=dict(x=1.5, y=1, z=1.6), camera=dict(eye=dict(x=1.5, y=-1.9, z=.7)),
               xaxis=dict(visible=False, range=[-6, 6]), yaxis=dict(visible=False, range=[-4, 4]), zaxis=dict(visible=False, range=[-.5, 11.6])),
    updatemenus=[dict(type="buttons", showactive=False, x=0.01, y=0.02, buttons=[dict(label="Play", method="skip"), dict(label="Pause", method="skip")])])
JS = ("var gd=document.getElementById('{plot_id}');window.__stop=false;"
      "function go(){if(window.__stop)return;Plotly.animate(gd,null,{frame:{duration:70,redraw:true},transition:{duration:0},mode:'immediate',fromcurrent:false});}"
      "gd.on('plotly_animated',go);"
      "gd.on('plotly_buttonclicked',function(e){if(e.button.label.indexOf('Pause')>=0){window.__stop=true;"
      "Plotly.animate(gd,[null],{mode:'immediate',frame:{duration:0,redraw:false},transition:{duration:0}});}else{window.__stop=false;go();}});go();")
st.iframe("<!DOCTYPE html><html><body style='margin:0'>" + fig.to_html(include_plotlyjs="cdn", full_html=False, auto_play=False, post_script=JS) + "</body></html>", height=740)
st.caption(f"Leak mapping is illustrative: 0 % of tubes at the critical Fe, rising to 9.5 % (83 of 870 tubes, as found in the failure report) at critical + 0.44 ppm. "
           f"Leaks start at the 1st baffle near the condensate inlet nozzle, where the report found them; leaking condensate falls to the bottom tube sheet. "
           f"Currently {len(leaking)} of {len(pts)} drawn tubes are leaking.")

st.subheader("What is happening now, and why")
base = df[FEATURES].median(); drivers = []
for f, n in zip(FEATURES, NAMES):
    b = x.copy(); b[f] = base[f]; drivers.append((fe - float(model.predict(b)[0]), n, v[f], base[f]))
drivers.sort(reverse=True)
st.write(f"Predicted Fe is **{fe:.3f} ppm** against a critical limit of **{crit:.2f} ppm**. " +
         ("Tubes are expected to be leaking. " if level == 2 else "Tubes are intact. "))
top = [d for d in drivers if d[0] > 0.02][:3]
st.write("Main reasons: " + ("; ".join(f"**{n}** = {val:.1f} (typical {b:.1f}) adds about {d:.2f} ppm" for d, n, val, b in top) if top else "no input is pushing Fe up noticeably."))

# ---------- critical limits ----------
st.header("Critical limits: how far can each parameter go?")
def sweep(i):
    xs = np.linspace(spec[i][1], spec[i][2], 120); g = pd.concat([x] * 120, ignore_index=True); g[FEATURES[i]] = xs
    return xs, model.predict(g)
def limit_text(xs, p):
    bad = p >= crit
    if bad.all(): return "already critical over the whole range"
    if not bad.any(): return "no critical value inside the range"
    if bad[-1]:
        k = len(bad) - 1
        while k > 0 and bad[k - 1]: k -= 1
        return f"critical above {xs[k]:.2f}"
    if bad[0]:
        k = 0
        while k < len(bad) - 1 and bad[k + 1]: k += 1
        return f"critical below {xs[k]:.2f}"
    return "critical only in a middle band"
rows = []
for i, n in enumerate(NAMES):
    xs, p = sweep(i); rows.append({"Parameter": n, "Current": round(float(v[FEATURES[i]]), 2), "Critical limit (others fixed)": limit_text(xs, p)})
st.dataframe(pd.DataFrame(rows).set_index("Parameter"))
pick = st.selectbox("Show the sensitivity of Fe to", NAMES); i = NAMES.index(pick); xs, p = sweep(i)
sf = go.Figure()
for lo_, hi_, col, nm in [(-9, watch, low_c, "Normal"), (watch, crit, watch_c, "Watch"), (crit, 99, high_c, "Critical: tube leakage")]:
    sf.add_trace(go.Scatter(x=xs, y=np.where((p >= lo_) & (p < hi_), p, np.nan), mode="lines", line=dict(color=col, width=5), name=nm))
sf.add_hline(y=crit, line_dash="dash", line_color=high_c, annotation_text="critical limit")
sf.add_vline(x=float(v[FEATURES[i]]), line_dash="dot", annotation_text="now")
sf.update_layout(xaxis_title=pick, yaxis_title="Predicted Fe (ppm)", height=380, margin=dict(t=20))
st.plotly_chart(sf)
st.info(f"{WHY[i]}  Here: {limit_text(xs, p)}.")

# ---------- performance and graphs ----------
st.header("Model performance")
st.dataframe(m["table"].round(4))
st.header("Diagnostics and trends")
figs = figures(df, graph_c)
titles = [f.axes[0].get_title() for f, _ in figs]
choice = st.selectbox("Choose graph", ["All graphs"] + titles)
cols = st.columns(2)
for n, ((f, note), t) in enumerate(zip(figs, titles)):
    if choice in ("All graphs", t):
        with cols[n % 2] if choice == "All graphs" else st.container():
            st.pyplot(f); st.caption(note)

st.header("Engineering interpretation")
st.write("Temperature speeds up metal dissolution, while oxygen and alloying elements keep the passive layer intact. "
         "A high prediction can be countered by lowering bottom temperature or raising passivation air, within licensor limits; "
         "lower temperature shifts decomposition load downstream. Alloy content is fixed when the tubes are purchased. "
         "Scatter widens at high Fe, so predictions there are less certain. Importance shows what the model uses, not proof of cause.")
