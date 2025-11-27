from flask import Flask,render_template, request
import numpy as np
import pickle

app = Flask(__name__)   

# Load the trained model
with open("AJ_data.pkl", "rb") as f:
    model = pickle.load(f)

# # Define iris species labels
iris_species = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}

@app.route('/')
def home():
    return render_template('html.html')

# @app.route('/predict', methods=['POST',"GET"])
# def predict():
#     # Extract features from the form data
#     if request.method == 'POST':
#         data = [float(x) for x in request.form.values()]
#         features = np.array([data]).reshape(1, -1)
    
#     # Make a prediction using the trained model
#         prediction = model.predict(features)[0]
    
#     # Return the predicted species
#     return render_template("html.html", prediction_text=f"Predicted Species: {prediction}")


@app.route('/predict', methods=['POST', 'GET'])
def predict():
    if request.method == 'POST':
        values = list(request.form.values())
        data = []

        for x in values:
            x = x.strip()
            if x == "":
                return render_template("html.html", prediction_text="Error: All fields must be filled!")
            data.append(float(x))

        features = np.array([data]).reshape(1, -1)

        prediction = model.predict(features)[0]
        species = iris_species[prediction]

        return render_template("html.html", prediction_text=f"Predicted Species: {species}")

    return render_template("html.html")

        
  
if __name__ == '__main__':
    app.run(debug=True) 
