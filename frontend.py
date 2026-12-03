"""Simple Streamlit front end for the Kalimantan fire-risk API.

1. Start the API first: locally with  uvicorn app:app --port 8000
   (or use the EC2 address, e.g. http://<EC2-IP>:8000).
2. Then run:  streamlit run frontend.py
The page sends the inputs typed in the text boxes to the API's /predict endpoint
and shows the predicted fire risk for the following week.
"""
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

EXAMPLES = Path(__file__).parent / "results" / "latest_week.csv"
PROVINCES = ["Central Kalimantan", "East Kalimantan", "North Kalimantan",
             "South Kalimantan", "West Kalimantan"]

st.set_page_config(page_title="Kalimantan fire risk", layout="wide")
st.title("Kalimantan fire risk: next week")
st.write("Type the inputs for one 0.25-degree cell and one observed week, then press "
         "**Predict**. The model returns the chance that satellites detect a fire in "
         "that cell in the following week.")

# The API address can be changed, so the same page works locally and with EC2.
api_url = st.sidebar.text_input("API address", "http://localhost:8000").rstrip("/")
st.sidebar.caption("Locally: http://localhost:8000 — on EC2: http://<EC2-IP>:8000")

# Example values: a real cell from the newest week, so the boxes are not empty.
examples = pd.read_csv(EXAMPLES) if EXAMPLES.exists() else pd.DataFrame()
if examples.empty:
    example = {}
else:
    labels = [f"{row.cell_lat}, {row.cell_lon} ({row.province})"
              for row in examples.itertuples()]
    choice = st.selectbox("Fill the boxes with a real cell from the newest week "
                          "(latitude, longitude, province)", labels)
    example = examples.iloc[labels.index(choice)].to_dict()

week_start = st.text_input("week_start (Monday of the observed week, YYYY-MM-DD)",
                           str(example.get("week_start", "2026-10-05"))[:10])
province = st.selectbox("province", PROVINCES,
                        index=PROVINCES.index(example["province"])
                        if example.get("province") in PROVINCES else 0)

# One text box for every raw input, in four columns.
input_names = [name for name in example if name not in ("week_start", "province")]
typed = {}
columns = st.columns(4)
for number, name in enumerate(input_names):
    typed[name] = columns[number % 4].text_input(name, str(example[name]))

if st.button("Predict", type="primary"):
    try:
        features = {name: float(value) for name, value in typed.items() if value != ""}
    except ValueError:
        st.error("Every box must contain a number (or be left empty).")
        st.stop()
    payload = {"week_start": week_start, "province": province, "features": features}
    try:
        answer = requests.post(f"{api_url}/predict", json=payload, timeout=30)
    except requests.RequestException:
        st.error(f"Could not reach the API at {api_url}. Is it running?")
        st.stop()
    if answer.status_code != 200:
        st.error(f"The API answered {answer.status_code}: {answer.text}")
        st.stop()
    result = answer.json()
    st.metric("Predicted fire risk next week", f"{result['risk']:.1%}")
    if result["alert"]:
        st.warning(f"ALERT: risk is at or above the cutoff ({result['cutoff']:.1%}).")
    else:
        st.success(f"No alert: risk is below the cutoff ({result['cutoff']:.1%}).")

st.divider()
if st.button("Show the 10 riskiest cells for next week"):
    try:
        answer = requests.get(f"{api_url}/risk", params={"top": 10}, timeout=30)
        answer.raise_for_status()
    except requests.RequestException:
        st.error(f"Could not get /risk from the API at {api_url}.")
        st.stop()
    data = answer.json()
    st.write(f"Data week {data['data_week']}: {data['alerts']} of {data['cells']} cells "
             f"are at or above the cutoff.")
    st.dataframe(pd.DataFrame(data["top_cells"]), hide_index=True)
