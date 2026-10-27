# Autonomous Exam Proctoring & Grading Agent

## Files
| File | Purpose |
|---|---|
| `training.ipynb` | Data creation, EDA, training, tuning, evaluation, saving models (**show this to the teacher**) |
| `features.py` | Text feature code (auto-written by the notebook, shared with the agent) |
| `agent.py` | The agent: grading tool + proctoring tool + decision policy |
| `app.py` | Streamlit web UI |
| `models/` | Saved models (`cheat_model.pkl`, `grader_model.pkl`, `tfidf.pkl`, `meta.json`) |
| `data/` | `sessions.csv`, `answers.csv` |

## How to run
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

# 1) Train: open training.ipynb and Run All (creates data/ and models/)
# 2) Test the agent in the terminal
python agent.py
# 3) Launch the web app
streamlit run app.py
```
