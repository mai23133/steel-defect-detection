import json

import streamlit as st

from src.inspection import MAX_HISTORY, csv_bytes, detail_table, history_export


def render():
    history = st.session_state.history
    st.subheader("Inspection history")
    st.caption(f"Current browser session · up to {MAX_HISTORY} inspections and 32 MiB of result previews.")
    if not history:
        st.info("Completed inspections appear here.")
        return
    if st.button("Clear history"):
        history.clear()
        st.rerun()
    chosen = st.selectbox("Saved inspection", [r["Inspection ID"] for r, _ in history],
                          format_func=lambda key: next(f"{r['Date and time']} · {r['Model name']} · {r['Image filename']}"
                                                       for r, _ in history if r["Inspection ID"] == key))
    entry, img = next(item for item in history if item[0]["Inspection ID"] == chosen)
    st.image(img, caption=entry["Status"], width=650)
    st.json({k: v for k, v in entry.items() if k != "Detection details"}, expanded=False)
    st.dataframe(detail_table(entry["Detection details"]), hide_index=True, width="stretch")
    a, b = st.columns(2)
    a.download_button("History CSV", lambda: csv_bytes(history_export(history)), "history.csv", "text/csv")
    b.download_button("History JSON", lambda: json.dumps(history_export(history)), "history.json", "application/json")
