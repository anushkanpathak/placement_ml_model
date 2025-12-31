from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Placement Prediction API")

# ---------------- LOAD MODEL ----------------
model = joblib.load("placement_model.pkl")

# ---------------- INPUT SCHEMA ----------------
class PlacementRequest(BaseModel):
    cgpa: float
    backlogs: int
    attendance: int
    technical_skills: dict
    profile_strength: dict

# ---------------- HEALTH CHECK ----------------
@app.get("/")
def health():
    return {"status": "Placement ML API running"}

# ---------------- PREDICTION ----------------
@app.post("/predict-placement")
def predict_placement(data: PlacementRequest):
    try:
        # ---- Technical skills ----
        python = data.technical_skills.get("python", 0)
        java = data.technical_skills.get("java", 0)
        sql = data.technical_skills.get("sql", 0)
        dsa = data.technical_skills.get("dsa", 0)
        dbms = data.technical_skills.get("dbms", 0)
        os_skill = data.technical_skills.get("os", 0)
        ml = data.technical_skills.get("ml_basics", 0)

        # ---- Profile strength ----
        projects = data.profile_strength.get("projects_count", 0)
        internship = data.profile_strength.get("internship", 0)
        hackathon = data.profile_strength.get("hackathon", 0)

        # ---- Derived features ----
        skills = [python, java, sql, dsa, dbms, os_skill, ml]
        skill_count = sum(skills)
        core_skill_score = dsa + dbms + os_skill

        if data.cgpa < 7:
            cgpa_level = 0
        elif data.cgpa < 8:
            cgpa_level = 1
        else:
            cgpa_level = 2

        # ---- Feature vector (MUST MATCH TRAINING ORDER) ----
        X = np.array([[
            data.cgpa,
            data.backlogs,
            data.attendance,
            python, java, sql, dsa, dbms, os_skill, ml,
            projects,
            internship,
            hackathon,
            skill_count,
            core_skill_score,
            cgpa_level
        ]])

        # ---- Prediction ----
        probability = model.predict_proba(X)[0][1]

        decision = (
            "Strong placement candidate" if probability >= 0.75
            else "Moderate chance – improve profile" if probability >= 0.6
            else "Low chance – skill up recommended"
        )

        return {
            "placement_probability": round(float(probability), 4),
            "decision": decision
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Placement ML error: {str(e)}"
        )
