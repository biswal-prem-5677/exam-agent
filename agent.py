"""
agent.py: the autonomous exam proctoring & grading agent.

The agent has two "tools" (the models trained in training.ipynb) and a decision policy:
    1. grade_answer()   -> predicted score 0-5          (Model B, regression)
    2. assess_risk()    -> cheating probability 0-1     (Model A, classification)
    3. decide()         -> RELEASE / RELEASE_WITH_WARNING / HOLD_FOR_REVIEW
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import grading_features, GRADER_FEATURES  # same code as used in training

BASE = Path(__file__).parent
MODELS = BASE / "models"

# Direction in which each behaviour is suspicious (+1 = higher is suspicious, -1 = lower is suspicious)
DIRECTION = {
    "tab_switches": 1, "face_not_detected_count": 1, "multiple_faces_count": 1,
    "avg_time_per_question": -1, "copy_paste_events": 1, "mouse_idle_time": 1,
    "answer_speed_variance": 1,
}
LABELS = {
    "tab_switches": "many tab switches",
    "face_not_detected_count": "face often not detected",
    "multiple_faces_count": "multiple faces detected",
    "avg_time_per_question": "unusually fast answering",
    "copy_paste_events": "copy-paste activity",
    "mouse_idle_time": "long mouse idle time",
    "answer_speed_variance": "erratic answer speed",
}


class ExamAgent:
    def __init__(self, models_dir=MODELS):
        models_dir = Path(models_dir)
        self.cheat_model = joblib.load(models_dir / "cheat_model.pkl")
        self.grader_model = joblib.load(models_dir / "grader_model.pkl")
        self.tfidf = joblib.load(models_dir / "tfidf.pkl")
        self.meta = json.load(open(models_dir / "meta.json"))
        self.cheat_features = self.meta["cheat_features"]
        self.low = self.meta["thresholds"]["low"]
        self.high = self.meta["thresholds"]["high"]

    # ---- Tool 1: grading ----
    def grade_answer(self, reference_answer, student_answer):
        f = grading_features(reference_answer, student_answer, self.tfidf)
        pred = self.grader_model.predict(pd.DataFrame([f], columns=GRADER_FEATURES))[0]
        return float(np.clip(pred, 0, 5))

    # ---- Tool 2: proctoring ----
    def assess_risk(self, session):
        """session: dict with the 7 behaviour features. Returns (risk probability, list of reasons)."""
        row = pd.DataFrame([session])[self.cheat_features]
        risk = float(self.cheat_model.predict_proba(row)[0, 1])
        reasons = []
        for feat in self.cheat_features:
            mean, std = self.meta["normal_mean"][feat], max(self.meta["normal_std"][feat], 1e-6)
            z = DIRECTION[feat] * (float(session[feat]) - mean) / std
            if z > 2:
                reasons.append((z, f"{LABELS[feat]} ({feat}={session[feat]})"))
        reasons = [r for _, r in sorted(reasons, reverse=True)]
        return risk, reasons

    # ---- Decision policy ----
    def decide(self, risk):
        if risk < self.low:
            return "RELEASE"
        if risk <= self.high:
            return "RELEASE_WITH_WARNING"
        return "HOLD_FOR_REVIEW"

    # ---- Full autonomous run for one student ----
    def run(self, student_id, reference_answer, student_answer, session):
        score = self.grade_answer(reference_answer, student_answer)
        risk, reasons = self.assess_risk(session)
        decision = self.decide(risk)
        if decision == "RELEASE":
            explanation = "Behaviour looks normal; grade released automatically."
            final_grade = round(score, 2)
        elif decision == "RELEASE_WITH_WARNING":
            explanation = "Some unusual behaviour detected; grade released with a warning. " + \
                          ("Signals: " + "; ".join(reasons) if reasons else "")
            final_grade = round(score, 2)
        else:
            explanation = "High cheating risk; grade held for human review. " + \
                          ("Signals: " + "; ".join(reasons) if reasons else "")
            final_grade = None
        return {
            "student_id": student_id,
            "predicted_score": round(score, 2),
            "risk_percent": round(risk * 100, 1),
            "decision": decision,
            "final_grade": final_grade,
            "reason": explanation.strip(),
        }

    # ---- Batch mode ----
    def run_batch(self, df):
        """df needs: student_id, reference_answer, student_answer + the 7 behaviour columns."""
        out = [self.run(r["student_id"], r["reference_answer"], r["student_answer"],
                        {c: r[c] for c in self.cheat_features}) for _, r in df.iterrows()]
        return pd.DataFrame(out)


if __name__ == "__main__":
    agent = ExamAgent()
    ref = "Overfitting happens when a model learns the training data too closely including noise so it performs well on training data but poorly on unseen test data"
    normal = dict(tab_switches=2, face_not_detected_count=1, multiple_faces_count=0, avg_time_per_question=62,
                  copy_paste_events=0, mouse_idle_time=110, answer_speed_variance=9)
    shady = dict(tab_switches=14, face_not_detected_count=7, multiple_faces_count=2, avg_time_per_question=28,
                 copy_paste_events=6, mouse_idle_time=300, answer_speed_variance=30)
    for sid, ans, sess in [("S001", "Overfitting is when a model learns training data too closely and noise so it does poorly on unseen test data", normal),
                           ("S002", "Overfitting happens when a model learns the training data too closely including noise so it performs poorly on unseen test data", shady)]:
        print(agent.run(sid, ref, ans, sess))
