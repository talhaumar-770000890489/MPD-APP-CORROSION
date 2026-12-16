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
