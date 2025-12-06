from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# --------------- FASTAPI SETUP ---------------
app = FastAPI()

# Allow frontend (React) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # TODO: restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------- GLOBAL VARIABLES ---------------
students_data = None              # final dataframe with predictions (original values)
students_data_numeric = None      # encoded numeric dataframe (for explanations)
model = None                      # trained RandomForest model
feature_importance_df = None      # DataFrame of feature importances
X_columns = []                    # list of feature names used by model
feature_means = None              # mean of each feature across dataset (numeric)


# --------------- MODEL + DATA PREP ---------------
def load_and_train():
    global students_data, students_data_numeric, model, feature_importance_df, X_columns, feature_means

    # Load CSV
    df = pd.read_csv("synthetic_student_dropout_dataset_1000_students.csv")

    # --- Make a numeric copy for modeling ---
    df_model = df.copy()

    # Encode all object (string) columns to numbers, EXCEPT student_id
    label_encoders = {}
    for col in df_model.select_dtypes(include=["object"]).columns:
        if col == "student_id":
            continue
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col])
        label_encoders[col] = le

    # Target: whether student dropped out this year
    y = df_model["current_year_dropout_2024_25"]

    # Features: drop target + student_id
    X = df_model.drop(columns=["current_year_dropout_2024_25", "student_id"])
    X_columns = list(X.columns)  # this updates the global because of `global` above

    # Train-test split (for sanity check; not used by API directly)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Train Random Forest
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
    )
    rf.fit(X_train, y_train)

    # Retrain on full data for deployment
    rf.fit(X, y)
    model = rf

    # ---------- FEATURE IMPORTANCE (GLOBAL EXPLANATION) ----------
    importances = model.feature_importances_
    fi_df = (
        pd.DataFrame({
            "feature": X_columns,
            "importance": importances
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    feature_importance_df = fi_df

    print("=== Top factors influencing dropout prediction ===")
    print(feature_importance_df.head(10))

    # ---------- PREDICT FOR ALL STUDENTS ----------
    y_pred_full = model.predict(X)
    proba_full = model.predict_proba(X)[:, 1]  # probability of dropout

    # Original-valued dataframe for API responses
    df_for_output = df.copy()
    df_for_output["predicted_dropout_2024_25"] = y_pred_full
    df_for_output["predicted_dropout_risk_score_2024_25"] = proba_full

    # Numeric dataframe for explanation (same rows, but encoded)
    df_model_for_output = df_model.copy()
    df_model_for_output["predicted_dropout_2024_25"] = y_pred_full
    df_model_for_output["predicted_dropout_risk_score_2024_25"] = proba_full

    # Risk buckets for teacher dashboard
    def risk_bucket(score: float) -> str:
        if score >= 0.7:
            return "High"
        elif score >= 0.4:
            return "Medium"
        else:
            return "Low"

    df_for_output["risk_level"] = df_for_output[
        "predicted_dropout_risk_score_2024_25"
    ].apply(risk_bucket)
    df_model_for_output["risk_level"] = df_for_output["risk_level"]

    # Add fake school / district IDs if not present (for demo)
    if "school_id" not in df_for_output.columns:
        df_for_output["school_id"] = np.random.randint(1, 6, size=len(df_for_output))
    if "district_id" not in df_for_output.columns:
        df_for_output["district_id"] = df_for_output["school_id"].apply(
            lambda x: 1 if x in [1, 2] else (2 if x in [3, 4] else 3)
        )

    # Mirror these IDs into numeric df so rows align
    df_model_for_output["school_id"] = df_for_output["school_id"]
    df_model_for_output["district_id"] = df_for_output["district_id"]

    # Keep only classes 6–10 in both
    mask_6_10 = df_for_output["class"].between(6, 10)
    df_for_output = df_for_output[mask_6_10].reset_index(drop=True)
    df_model_for_output = df_model_for_output[mask_6_10].reset_index(drop=True)

    # Means for each feature used in the model (from numeric data)
    feature_means = df_model_for_output[X_columns].mean()

    # Final data used by API
    students_data = df_for_output
    students_data_numeric = df_model_for_output


# Run once when server starts
@app.on_event("startup")
def startup_event():
    load_and_train()


# --------------- API ENDPOINTS ---------------

@app.get("/")
def root():
    return {
        "message": "Student Dropout Risk API is running.",
        "endpoints": [
            "/students",
            "/summary",
            "/feature_importance",
            "/students/{student_id}/explanation",
        ],
    }


@app.get("/students")
def get_students(
    district_id: int | None = Query(default=None),
    school_id: int | None = Query(default=None),
    class_no: int | None = Query(default=None, alias="class"),
    section: str | None = Query(default=None),
    risk_level: str | None = Query(default=None),
):
    """
    Returns list of students with predictions.
    Optional filters:
      /students?district_id=1&school_id=2&class=9&section=A&risk_level=High
    """
    df = students_data.copy()

    if district_id is not None:
        df = df[df["district_id"] == district_id]
    if school_id is not None:
        df = df[df["school_id"] == school_id]
    if class_no is not None:
        df = df[df["class"] == class_no]
    if section is not None:
        df = df[df["section"] == section]
    if risk_level is not None:
        df = df[df["risk_level"] == risk_level]

    return df.to_dict(orient="records")


@app.get("/summary")
def get_summary():
    """
    High-level summary: counts by risk level, total students, etc.
    """
    df = students_data

    total = len(df)
    by_risk = df["risk_level"].value_counts().to_dict()
    by_class = df.groupby("class")["student_id"].count().to_dict()

    return {
        "total_students": total,
        "by_risk_level": by_risk,
        "by_class": by_class,
    }


@app.get("/feature_importance")
def get_feature_importance():
    """
    Returns global feature importance:
    i.e., which factors the model uses most to predict dropout.
    """
    global feature_importance_df
    if feature_importance_df is None:
        return []

    return feature_importance_df.to_dict(orient="records")


@app.get("/students/{student_id}/explanation")
def get_student_explanation(student_id: str):
    """
    Return a simple per-student explanation:
    - basic student info
    - predicted risk score
    - top factors: where this student's values differ most from dataset average,
      weighted by model feature importance.
    """
    global students_data, students_data_numeric, feature_importance_df, feature_means, X_columns

    if (
        students_data is None
        or students_data_numeric is None
        or feature_importance_df is None
        or feature_means is None
    ):
        raise HTTPException(status_code=500, detail="Model or data not initialized.")

    df = students_data
    df_num = students_data_numeric

    if student_id not in df["student_id"].values:
        raise HTTPException(status_code=404, detail="Student not found.")

    # Row with ORIGINAL values (for display)
    row_meta = df.loc[df["student_id"] == student_id].iloc[0]
    # Row with NUMERIC values (for explanation)
    row_num = df_num.loc[df_num["student_id"] == student_id].iloc[0]

    # Build helper lookup for feature importances
    importance_map = {
        r["feature"]: float(r["importance"])
        for _, r in feature_importance_df.iterrows()
    }

    factors = []

    for feat in X_columns:
        # Only use numeric columns present in df_num and feature_means
        if feat not in df_num.columns or feat not in feature_means.index:
            continue

        student_val = float(row_num[feat])
        avg_val = float(feature_means[feat])

        diff = student_val - avg_val
        abs_diff = abs(diff)

        if abs_diff < 1e-9:
            direction = "around_average"
        elif diff > 0:
            direction = "higher_than_average"
        else:
            direction = "lower_than_average"

        importance = importance_map.get(feat, 0.0)

        # simple score: importance × relative deviation from average
        rel_diff = abs_diff / (abs(avg_val) + 1e-6)
        score = importance * rel_diff

        factors.append(
            {
                "feature": feat,
                "student_value": student_val,
                "dataset_average": avg_val,
                "direction": direction,
                "score": score,
            }
        )

    # Pick top 5 factors
    factors = sorted(factors, key=lambda x: x["score"], reverse=True)[:5]

    for i, f in enumerate(factors, start=1):
        f["rank"] = i
        # remove internal score from response
        f.pop("score", None)

    # Build a simple "main reason" text from top 2 factors
    if factors:
        main_parts = []
        for f in factors[:2]:
            main_parts.append(
                f"{f['feature']} is {f['direction'].replace('_', ' ')}"
            )
        main_reason = " and ".join(main_parts)
    else:
        main_reason = "No strong factors identified for this student."

    return {
        "student_id": row_meta["student_id"],
        "class": int(row_meta["class"]),
        "section": row_meta["section"],
        "risk_level": row_meta["risk_level"],
        "predicted_dropout_risk_score_2024_25": float(
            row_meta["predicted_dropout_risk_score_2024_25"]
        ),
        "current_year_dropout_2024_25": int(row_meta["current_year_dropout_2024_25"]),
        "top_factors": factors,
        "main_reason": main_reason,
    }





