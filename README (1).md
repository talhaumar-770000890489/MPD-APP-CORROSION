# MP Decomposer Tube Corrosion Predictor

Predicts Fe (ppm) at the bottom of a urea plant MP Decomposer as a corrosion indicator.

**Group members:** Name (Reg. No.), Name (Reg. No.)

## Problem
SS 316L tubes corrode when passivation fails. Regression on temperature, passivation air, load, condensate temperature and Cr/Ni/Mo.

## Data
`mpd_data.csv`: 1500 **synthetic** rows with deliberate missing values and 12 outliers. Relations are assumed from a failure analysis (temperature doubling rule, passivation, alloy effects); it is not measured plant data.

## Graphs
Diagnostic graphs in the app and notebook: Fe distribution, correlation, temperature and air trends, parity, residuals (two), importance, sensitivity. `python mpd_stage2.py` saves them as PNG files.

## Run
    pip install -r requirements.txt
    python mpd_stage2.py
    streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Upload `app.py`, `mpd_stage2.py`, `mpd_data.csv`, `requirements.txt`, `README.md` to a GitHub repository.
2. On share.streamlit.io, sign in with GitHub, choose Create app, select the repository and `app.py`, then Deploy.

## App features
Live prediction, animated 3D model of the decomposer (streams in/out, tube leakage when Fe passes the critical limit), critical-limit table per parameter, graph chooser, optional CSV upload, colour pickers.
