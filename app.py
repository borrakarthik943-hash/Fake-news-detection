from flask import Flask, render_template, request
import pickle
from preprocessing import clean_text

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    cleaned_news = clean_text(news)

    vector_input = vectorizer.transform([cleaned_news])

    prediction = model.predict(vector_input)[0]

    print("INPUT:", news)
    print("CLEANED:", cleaned_news)
    print("PREDICTION:", prediction)

    # IMPORTANT
    if prediction == 0:
        result = "REAL NEWS"
    else:
        result = "FAKE NEWS"

    return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)