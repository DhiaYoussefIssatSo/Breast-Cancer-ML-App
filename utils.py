import pickle
import numpy as np

def load_models():
    models = {}
    #charger les modeles
    for name, file in [("Logistique", "models/log_model.pkl"),
                       ("KNN", "models/best_knn.pkl"),
                       ("Arbre", "models/best_tree.pkl"),
                       ("SVM", "models/model_svm.pkl")]:
        with open(file, "rb") as f:
            models[name] = pickle.load(f)

    # Charger le scaler 
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return models, scaler

def predict_tumor(models, scaler, model_name, features):
    features = np.array(features).reshape(1, -1)#convertit la liste Python en tableau NumPy
    # transforme en vecteur colonne (n_samples, n_features) = (1, 30) pour scikit-learn
    
    if model_name in ["Logistique", "KNN", "SVM"]:
        features = scaler.transform(features)

    model = models[model_name]
    pred = model.predict(features)[0]
    return "Bénigne" if pred == 1 else "Maligne"
