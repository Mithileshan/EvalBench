import os
import httpx
import streamlit as st

api = os.getenv("EVALBENCH_API", "http://127.0.0.1:8000")
st.set_page_config(page_title="EvalBench", layout="wide")
st.title("EvalBench")
st.caption("Compare a candidate with its baseline on the same cases.")
try:
    runs = httpx.get(api + "/runs").raise_for_status().json()
    if not runs:
        st.info("Run the evaluation CLI or POST /runs to populate this dashboard.")
        st.stop()
    key = st.selectbox("Run", runs)
    url = api + "/runs/" + key
    report = httpx.get(url).raise_for_status().json()
    request = report["request"]
    st.subheader(request["baseline"] + " → " + request["candidate"])
    (st.success if report["passed"] else st.error)("Passed" if report["passed"] else "Failed")
    failed = st.checkbox("Failed cases only")
    for row in report["rows"]:
        if failed and not row["failures"]:
            continue
        st.markdown("#### " + row["case"])
        st.write(", ".join(row["failures"]) or "Passed")
        st.dataframe([{"side": side, **{k: row[side][k] for k in
                      ("score", "latency_ms", "tokens", "error")}, **row[side]["metrics"]}
                      for side in ("baseline", "candidate")])
        with st.expander("Trace"):
            st.json(row)
    st.download_button("Download CSV", httpx.get(url + "?csv=true").raise_for_status().content,
                       file_name=key + ".csv")
except httpx.HTTPError:
    st.error("Evaluation API unavailable.")
