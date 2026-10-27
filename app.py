"""Streamlit UI for the Autonomous Exam Proctoring & Grading Agent.  Run:  streamlit run app.py"""
import io

import numpy as np
import pandas as pd
import streamlit as st

from agent import ExamAgent

st.set_page_config(page_title="Exam Proctoring & Grading Agent", page_icon="🎓", layout="wide")


@st.cache_resource
def load_agent():
    return ExamAgent()


@st.cache_data
def load_question_bank():
    df = pd.read_csv("data/answers.csv")
    return df.drop_duplicates("question")[["question", "reference_answer"]].reset_index(drop=True)


agent = load_agent()
bank = load_question_bank()
FEATS = agent.cheat_features

DECISION_STYLE = {
    "RELEASE": ("✅ Grade released", st.success),
    "RELEASE_WITH_WARNING": ("⚠️ Grade released with warning", st.warning),
    "HOLD_FOR_REVIEW": ("🚩 Held for human review", st.error),
}

st.title("🎓 Autonomous Exam Proctoring & Grading Agent")
st.caption("Grades the answer (regression model), scores the cheating risk (classification model), then decides what to do.")

with st.sidebar:
    st.header("Decision policy")
    st.markdown(f"- Risk **< {agent.low:.0%}** → release grade\n"
                f"- **{agent.low:.0%} – {agent.high:.0%}** → release with warning\n"
                f"- Risk **> {agent.high:.0%}** → hold for human review")
    st.divider()
    st.markdown(f"**Proctoring model:** {agent.meta['cheat_model']}  \n**Grader model:** {agent.meta['grader_model']}")

tab1, tab2 = st.tabs(["Single student", "Batch (CSV)"])

# ------------------------------------------------------------------ single student
with tab1:
    # defaults for behaviour inputs live in session_state so the webcam check can update them
    defaults = dict(tab_switches=2, face_not_detected_count=0, multiple_faces_count=0, avg_time_per_question=60.0,
                    copy_paste_events=0, mouse_idle_time=120.0, answer_speed_variance=10.0)
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

    left, right = st.columns(2)
    with left:
        st.subheader("1. Answer")
        sid = st.text_input("Student ID", "S001")
        q = st.selectbox("Question", bank["question"])
        ref = bank.loc[bank["question"] == q, "reference_answer"].iloc[0]
        with st.expander("Reference answer"):
            st.write(ref)
        ans = st.text_area("Student answer", height=130,
                           placeholder="Type or paste the student's answer here...")
    with right:
        st.subheader("2. Session behaviour log")
        c1, c2 = st.columns(2)
        c1.number_input("Tab switches", 0, 100, key="tab_switches")
        c2.number_input("Copy-paste events", 0, 100, key="copy_paste_events")
        c1.number_input("Face not detected (count)", 0, 100, key="face_not_detected_count")
        c2.number_input("Multiple faces (count)", 0, 100, key="multiple_faces_count")
        c1.number_input("Avg time / question (s)", 1.0, 600.0, key="avg_time_per_question")
        c2.number_input("Mouse idle time (s)", 0.0, 2000.0, key="mouse_idle_time")
        st.number_input("Answer speed variance", 0.0, 200.0, key="answer_speed_variance")

        with st.expander("📷 Optional: webcam face check (OpenCV)"):
            try:
                import cv2

                def apply_faces(n):
                    if n == 0:
                        st.session_state["face_not_detected_count"] += 1
                    elif n > 1:
                        st.session_state["multiple_faces_count"] += 1

                shot = st.camera_input("Take a snapshot")
                if shot is not None:
                    img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                    faces = cascade.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5)
                    n = len(faces)
                    st.write(f"Faces detected: **{n}**")
                    st.button("Add this check to the session log", on_click=apply_faces, args=(n,))
            except ImportError:
                st.info("Install opencv-python to enable this feature.")

    st.divider()
    if st.button("▶ Run agent", type="primary", disabled=not ans.strip()):
        session = {f: st.session_state[f] for f in FEATS}
        res = agent.run(sid, ref, ans, session)
        title, box = DECISION_STYLE[res["decision"]]
        box(f"**{title}**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted score", f"{res['predicted_score']} / 5")
        m2.metric("Cheating risk", f"{res['risk_percent']}%")
        m3.metric("Final grade", "On hold" if res["final_grade"] is None else f"{res['final_grade']} / 5")
        st.progress(min(res["risk_percent"] / 100, 1.0), text="Risk level")
        st.write("**Reason:**", res["reason"])
        st.download_button("⬇ Download report (CSV)", pd.DataFrame([res]).to_csv(index=False),
                           file_name=f"report_{sid}.csv", mime="text/csv")
    elif not ans.strip():
        st.info("Enter a student answer to run the agent.")

# ------------------------------------------------------------------ batch
with tab2:
    st.write("Upload a CSV with these columns, or try the demo data:")
    cols = ["student_id", "reference_answer", "student_answer"] + FEATS
    st.code(", ".join(cols), language="text")

    def demo_df():
        a = pd.read_csv("data/answers.csv").sample(12, random_state=3).reset_index(drop=True)
        s = pd.read_csv("data/sessions.csv").sample(12, random_state=3).reset_index(drop=True)
        d = pd.concat([a[["reference_answer", "student_answer"]], s[FEATS]], axis=1)
        d.insert(0, "student_id", [f"S{i+1:03d}" for i in range(len(d))])
        return d

    up = st.file_uploader("Upload CSV", type="csv")
    use_demo = st.button("Use demo data")
    data = None
    if up is not None:
        data = pd.read_csv(up)
    elif use_demo:
        data = demo_df()

    if data is not None:
        missing = [c for c in cols if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            report = agent.run_batch(data)
            st.dataframe(report, use_container_width=True)
            counts = report["decision"].value_counts()
            st.bar_chart(counts)
            st.download_button("⬇ Download full report (CSV)", report.to_csv(index=False),
                               file_name="batch_report.csv", mime="text/csv")
