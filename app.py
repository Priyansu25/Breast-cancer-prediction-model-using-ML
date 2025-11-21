from flask import Flask, request, render_template
import pandas as pd 
import numpy as np 
import pickle 

model = pickle.load(open("model.pkl",'rb'))

# flask app
app = Flask(__name__)

@app.route('/')
def index():
    return render_template("index.html")

@app.route("/predict", methods=['POST'])  # <-- fixed here
def predict():
    feature_data= request.form['feature']
    feature_list=feature_data.split(',')
    feature_array=np.asarray(feature_list, dtype=np.float32)
    pred=model.predict(feature_array.reshape(1,-1))

    output=["Cancerous" if pred[0]==1 else 'Not Cancerous']

    return render_template('index.html', message=output)

# python main
if __name__ == "__main__":
    app.run(debug=True)
