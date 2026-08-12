import joblib
scaler = joblib.load('models/scaler.pkl')
model = joblib.load('models/kmeans_model.pkl')

def predict_cluster(input_data):
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)
    return prediction[0]