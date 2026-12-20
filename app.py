import streamlit as st, pandas as pd, joblib
model = joblib.load("model.joblib")
features = joblib.load("features.joblib")
st.title("Prédiction du cancer du sein")
st.caption("Outil pédagogique, pas un diagnostic médical.")
mode = st.radio("Mode", ["Saisie manuelle", "Fichier CSV"])
if mode == "Saisie manuelle":
    vals = {f: st.number_input(f, value=0.0, format="%.4f") for f in features}
    if st.button("Prédire"):
        p = model.predict_proba(pd.DataFrame([vals]))[0, 1]
        st.metric("Probabilité de malignité", f"{p:.1%}")
        if p >= 0.5: st.error("Maligne")
        else: st.success("Bénigne")
else:
    f = st.file_uploader("CSV", type="csv")
    if f:
        df = pd.read_csv(f)[features]
        df["proba_maligne"] = model.predict_proba(df)[:, 1]
        df["prediction"] = df["proba_maligne"].map(lambda p: "M" if p >= .5 else "B")
        st.dataframe(df)
