import numpy as np, pandas as pd, streamlit as st
from mpd_stage2 import FEATURES, train, make_figures

st.set_page_config(page_title="MPD Corrosion Predictor", layout="wide")

@st.cache_resource(show_spinner="Training model...")
def get_model():
    out = train()
    return out

@st.cache_resource
def get_figures():
    return make_figures(get_model())

m = get_model()
st.title("MP Decomposer Tube Corrosion Predictor")
st.write("The MP Decomposer (E-4102A/B) decomposes residual carbamate in a urea plant. Its SS 316L tubes stay "
         "protected only while a passive oxide layer survives. This tool estimates **Fe in the bottom solution** "
         "as a sign of active corrosion. System boundary: lower exchanger E-4102B.")
st.markdown("**Features:** live prediction, corrosion alert, model comparison, diagnostics and sensitivity trends.")
def box(y,h,fill,label):
    return f'<rect x="170" y="{y}" width="120" height="{h}" rx="8" fill="{fill}" stroke="#333" stroke-width="2"/><text x="230" y="{y+h/2+5}" text-anchor="middle">{label}</text>'
def arrow(x1,y1,x2,y2,label,tx,ty):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#c0392b" stroke-width="3" marker-end="url(#a)"/><text x="{tx}" y="{ty}">{label}</text>'
svg=('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 430" width="480" height="430" font-family="sans-serif" font-size="13">'
 '<rect width="480" height="430" fill="white"/><defs><marker id="a" markerWidth="4" markerHeight="4" refX="3" refY="2" orient="auto"><path d="M0,0 L4,2 L0,4 z" fill="#c0392b"/></marker></defs>'
 +box(40,70,"#eaf2f8","V-4102 separator")+box(120,100,"#fdebd0","E-4102A")+box(230,100,"#f9e79f","E-4102B")+box(340,50,"#d5f5e3","L-4102 holder")
 +arrow(40,65,168,65,"Stripper solution",30,55)+arrow(230,40,230,12,"Gases out",242,20)
 +arrow(40,145,168,145,"LP steam in",50,135)+arrow(440,305,292,305,"Condensate in",335,295)
 +arrow(170,250,50,250,"Condensate out",50,240)+arrow(40,365,168,365,"HP vapours + air",35,355)
 +arrow(290,375,440,375,"To LP decomposer",315,398)+'</svg>')
st.image(svg, caption="Simplified schematic of the MP Decomposer (not to scale)")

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

st.header("Live prediction")
c1, c2 = st.columns(2)
c1.metric("Predicted Fe (ppm)", f"{fe:.3f}")
# Bands are assumed for this project, guided by ~0.28 ppm normal product Fe.
if fe < 0.30: c2.success("LOW: passivation appears stable")
elif fe < 0.50: c2.warning("WATCH: check air flow and temperature, sample more often")
else: c2.error("HIGH: active corrosion likely")

st.header("Sensitivity trends")
pick = st.selectbox("Vary one input, others fixed at sidebar values", [s[0] for s in spec])
i = [s[0] for s in spec].index(pick)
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
