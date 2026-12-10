<p align="center"><img src="https://raw.githubusercontent.com/biswal-prem-5677/exam-agent/main/assets/banner.svg" alt="Exam Proctoring & Grading Agent" width="100%"/></p>

<div align="center">

# 📝 Exam Proctoring & Grading Agent

**A compact, explainable ML agent that grades written answers and flags suspicious exam behaviour.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</div>

---

## Overview

This project is the first, self-contained version of an **autonomous exam agent**. It combines two trained models behind a simple decision policy:

1. **Grader** (regression): scores a student's answer from **0 to 5** by comparing it with a reference answer.
2. **Proctor** (classification): estimates the **probability of cheating** from behavioural signals recorded during the exam.
3. **Decision policy**: combines both results into one action.

| Decision | Meaning |
| :-- | :-- |
| `RELEASE` | Low risk, so the score is released |
| `RELEASE_WITH_WARNING` | Moderate risk, so the score is released with a flag |
| `HOLD_FOR_REVIEW` | High risk, so the result is held for a human reviewer |

> 🚀 Looking for the extended platform with a server, telemetry, audit and QA reports? See **[exam-agent-v2](https://github.com/biswal-prem-5677/exam-agent-v2)**.

## Signals and features

**Proctoring signals (7):** tab switches · face not detected · multiple faces · average time per question · copy-paste events · mouse idle time · answer-speed variance. The agent explains *which* behaviours pushed the risk up.

**Grading features (6):** TF-IDF cosine similarity · keyword recall · keyword precision · Jaccard overlap · bigram overlap · length ratio.

## Project structure

| File | Purpose |
| :-- | :-- |
| `training.ipynb` | Data creation, EDA, training, tuning, evaluation and model export |
| `features.py` | Text feature code shared by the notebook and the agent |
| `agent.py` | The agent: grading tool, proctoring tool and decision policy |
| `app.py` | Streamlit web interface |
| `models/` | Saved models: `cheat_model.pkl`, `grader_model.pkl`, `tfidf.pkl`, `meta.json` |
| `data/` | `sessions.csv` and `answers.csv` |
| `Exam Proctoring & Grading Agent Project Explanation.pdf` | Written explanation of the project |

## Quick start

```bash
git clone https://github.com/biswal-prem-5677/exam-agent.git
cd exam-agent

python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

# 1) Train: open training.ipynb and choose "Run All" (creates data/ and models/)
# 2) Try the agent in the terminal
python agent.py
# 3) Launch the web app
streamlit run app.py
```

## Notes

- The datasets are generated inside the training notebook for demonstration and learning, so they are not real exam records.
- Automated proctoring should support, not replace, human judgement. The `HOLD_FOR_REVIEW` outcome exists so a person makes the final call.

## Author

Built by **[Priyabrata Biswal](https://github.com/biswal-prem-5677)**.
