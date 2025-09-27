from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load model (assumes treemodel.pkl is in the same folder as this file)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "treemodel.pkl")

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    # If model fails to load, raise a clear error
    raise RuntimeError(f"Failed to load model at {MODEL_PATH}: {e}")


def preprocess_input(data: dict):
    """
    Convert incoming JSON into a DataFrame matching the features used for training.
    The preprocessing mirrors what you did in the notebook:
      - mapping categorical labels to numeric
      - replace '3+' in Dependents with 3
      - get_dummies for Property_Area (3 columns)
      - fill/handle missing numeric values with reasonable defaults
    """
    # Accept both strings and numerics for input; use defaults if missing
    # Expected fields (strings are accepted and mapped):
    # Gender, Married, Dependents, Education, Self_Employed,
    # ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History,
    # Property_Area  (one of 'Urban','Semiurban','Rural')

    # safe copy
    d = dict(data)

    # ---- Map / normalize categorical fields ----
    # Gender
    g = d.get("Gender", None)
    if isinstance(g, str):
        g_str = g.strip().lower()
        if g_str in ("male", "m", "1"):
            d["Gender"] = 1
        elif g_str in ("female", "f", "0"):
            d["Gender"] = 0
        else:
            d["Gender"] = 1  # default to Male (mode used in notebook)
    elif g is None:
        d["Gender"] = 1
    else:
        d["Gender"] = int(g)

    # Married
    m = d.get("Married", None)
    if isinstance(m, str):
        if m.strip().lower() in ("yes", "y", "1", "true", "true "):
            d["Married"] = 1
        else:
            d["Married"] = 0
    elif m is None:
        d["Married"] = 1
    else:
        d["Married"] = int(bool(m))

    # Self_Employed
    se = d.get("Self_Employed", None)
    if isinstance(se, str):
        d["Self_Employed"] = 1 if se.strip().lower() in ("yes", "y", "1") else 0
    elif se is None:
        d["Self_Employed"] = 0
    else:
        d["Self_Employed"] = int(bool(se))

    # Education
    edu = d.get("Education", None)
    if isinstance(edu, str):
        d["Education"] = 1 if edu.strip().lower() in ("graduate", "grad", "1") else 0
    elif edu is None:
        d["Education"] = 1
    else:
        d["Education"] = int(bool(edu))

    # Dependents (convert '3+' to 3)
    dep = d.get("Dependents", None)
    if isinstance(dep, str):
        if dep.strip() == "3+":
            d["Dependents"] = 3
        else:
            try:
                d["Dependents"] = int(dep.strip())
            except:
                d["Dependents"] = 0
    elif dep is None:
        d["Dependents"] = 0
    else:
        d["Dependents"] = int(dep)

    # Numeric fields with reasonable defaults if missing
    def to_float(k, default):
        v = d.get(k, None)
        if v is None or (isinstance(v, str) and v.strip() == ""):
            return default
        try:
            return float(v)
        except:
            return default

    ApplicantIncome = to_float("ApplicantIncome", 3000.0)
    CoapplicantIncome = to_float("CoapplicantIncome", 0.0)
    LoanAmount = to_float("LoanAmount", 128.0)  # typical scale in notebook
    Loan_Amount_Term = to_float("Loan_Amount_Term", 360.0)
    Credit_History = to_float("Credit_History", 1.0)

    # Property_Area one-hot
    prop = d.get("Property_Area", "")
    p_rural = p_semi = p_urban = 0
    if isinstance(prop, str):
        prop_l = prop.strip().lower()
        if prop_l.startswith("rural"):
            p_rural = 1
        elif prop_l.startswith("semi") or prop_l.startswith("semiurban"):
            p_semi = 1
        elif prop_l.startswith("urban"):
            p_urban = 1
        else:
            # default: Semiurban (common)
            p_semi = 1
    else:
        p_semi = 1

    # Build DataFrame in the feature order used during training
    feature_order = [
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self_Employed",
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
        "Property_Area_Rural",
        "Property_Area_Semiurban",
        "Property_Area_Urban",
    ]

    row = {
        "Gender": int(d["Gender"]),
        "Married": int(d["Married"]),
        "Dependents": int(d["Dependents"]),
        "Education": int(d["Education"]),
        "Self_Employed": int(d["Self_Employed"]),
        "ApplicantIncome": ApplicantIncome,
        "CoapplicantIncome": CoapplicantIncome,
        "LoanAmount": LoanAmount,
        "Loan_Amount_Term": Loan_Amount_Term,
        "Credit_History": Credit_History,
        "Property_Area_Rural": p_rural,
        "Property_Area_Semiurban": p_semi,
        "Property_Area_Urban": p_urban,
    }

    df = pd.DataFrame([row], columns=feature_order)
    return df


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_json = request.get_json()
        if input_json is None:
            return jsonify({"error": "No JSON received"}), 400

        df = preprocess_input(input_json)
        # model expects same columns/order as training
        prediction = model.predict(df)[0]
        prob = None
        # If model supports predict_proba, return probability for positive class
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(df)[0][1])

        # Convert result to human-friendly labels: 1 -> 'Y' (Approved), 0 -> 'N' (Rejected)
        result_label = "Y" if int(prediction) == 1 else "N"
        return jsonify({
            "prediction": int(prediction),
            "label": result_label,
            "probability_positive": prob
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
