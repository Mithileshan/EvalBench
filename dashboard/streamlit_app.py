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
    judge = report.get("judge", {})
    if judge.get("enabled"):
        if judge.get("advisory"):
            st.warning("Model-judge metrics (DeepEval) were run as ADVISORY only. "
                       "The pass/fail gate uses the deterministic metrics. "
                       "Judge output is not calibrated for release decisions.")
        else:
            st.warning("Model-judge metrics are included in this run's gate "
                       "because EVALBENCH_JUDGE_GATE=1 was set.")
    else:
        st.info("Deterministic metrics only. Optional model-judge metrics were not run.")
    failed = st.checkbox("Failed cases only")
    for row in report["rows"]:
        if failed and not row["failures"]:
            continue
        st.markdown("#### " + row["case"])
        st.write(", ".join(row["failures"]) or "Passed")
        st.caption("Deterministic metrics (reproducible baseline; used by the gate)")
        st.dataframe([{"side": side, **{k: row[side][k] for k in
                      ("score", "latency_ms", "tokens", "error")}, **row[side]["metrics"]}
                      for side in ("baseline", "candidate")])
        judge_rows = [{"side": side, "judge_status": row[side].get("judge_status", "disabled"),
                       "judge_score": row[side].get("judge_score"),
                       **row[side].get("judge_metrics", {})}
                      for side in ("baseline", "candidate")]
        if any(r["judge_status"] != "disabled" for r in judge_rows):
            st.caption("Optional model-judge metrics (DeepEval; advisory unless EVALBENCH_JUDGE_GATE=1)")
            st.dataframe(judge_rows)
        else:
            st.caption("Optional model-judge metrics: not run (EVALBENCH_JUDGE is not set).")
        with st.expander("Trace"):
            st.json(row)
    st.download_button("Download CSV", httpx.get(url + "?csv=true").raise_for_status().content,
                       file_name=key + ".csv")
except httpx.HTTPError:
    st.error("Evaluation API unavailable.")
