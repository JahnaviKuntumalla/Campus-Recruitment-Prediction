from flask import Flask, render_template, request
import os
import pickle
import pandas as pd

app = Flask(
    __name__,
    template_folder=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "templates"
    ),
    static_folder=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "static"
    )
)


# Load the trained Decision Tree model
with open("placement_model.pkl", "rb") as file:
    model = pickle.load(file)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction
@app.route("/predict", methods=["POST"])
def predict():

    # Get values from the form
    student_name = request.form.get("student_name", "")
    gender = request.form.get("gender", "")
    ssc_p = float(request.form.get("ssc_p", 0))
    hsc_p = float(request.form.get("hsc_p", 0))
    workex = request.form.get("workex", "")

    # Get B.Tech specialization
    # This is collected for the website,
    # but the current ML model does not use it.
    btech_specialization = request.form.get(
        "btech_specialization", ""
    )


    # Convert gender into numbers
    if gender == "M":
        gender_value = 1
    else:
        gender_value = 0


    # Convert work experience into numbers
    if workex == "Yes":
        workex_value = 1
    else:
        workex_value = 0


    # Prepare data for the ML model
    input_data = pd.DataFrame(
        [[
            gender_value,
            ssc_p,
            hsc_p,
            workex_value
        ]],
        columns=[
            "gender",
            "ssc_p",
            "hsc_p",
            "workex"
        ]
    )


    # Make prediction
    prediction = model.predict(input_data)[0]


    # Convert prediction to text
    if prediction == 1:
        result = "Placed"
    else:
        result = "Not Placed"


    # Show result page
    return render_template(
        "result.html",
        prediction=result,
        student_name=student_name
    )


# Run Flask application
if __name__ == "__main__":
    app.run(debug=True)