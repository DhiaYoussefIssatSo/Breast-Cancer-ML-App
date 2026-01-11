import streamlit as st
import numpy as np
import json
from utils import load_models, predict_tumor

#configuration 
st.set_page_config(layout="wide", page_title="Tumeur Mammaire - Prédiction")

# --- Titre et description  ---
st.title("Prédiction du Type de Tumeur Mammaire")
st.markdown("prédire si une tumeur est **Bénigne** ou **Maligne**")
st.markdown("---")


#chargement des modeles + scaler 
models, scaler = load_models()


#Définition des Caractéristiques
FEATURE_NAMES = [
    # Mean features 
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry", "mean fractal dimension",
    # SE features
    "se radius", "se texture", "se perimeter", "se area", "se smoothness",
    "se compactness", "se concavity", "se concave points", "se symmetry", "se fractal dimension",
    # Worst features
    "worst radius", "worst texture", "worst perimeter", "worst area", "worst smoothness",
    "worst compactness", "worst concavity", "worst concave points", "worst symmetry", "worst fractal dimension"
]


# liste déroulante pour choisir parmi 4 modèles.
model_name = st.selectbox(
    "**1️. Choisir le modèle d'apprentissage :**", 
    ["Logistique", "KNN", "Arbre", "SVM"],
)
st.markdown("---")



# FONCTIONS RÉUTILISABLES (NOUVELLE STRUCTURE)
def create_input_group(col, title, start_index):
    
    """Crée 10 champs numériques dans une colonne (Mean/SE/Worst)"""

    col.markdown(f"#### {title}")
    group_features = [] # liste pour stocker les 10 valeurs saisies par l'utilisateur
    
    for i in range(start_index, start_index + 10):

        name = FEATURE_NAMES[i] #nom de la feature
        value = col.number_input(f"{name}", key=name) # champ numérique dans la colonne col
        group_features.append(value) #Ajoute la valeur a group_features
    return group_features #Retourne les 10 valeurs


def parse_json_input(text):
    
    """Parse texte JSON 30 features avec messages d'erreur originaux"""

    if not text.strip(): 
        return [] #Si l’utilisateur n’a rien saisi
    
    try:
        data = json.loads(text) #convertir le texte JSON en objet Python
        if isinstance(data, list): # si liste
            features = data
        elif isinstance(data, dict): #si dictionnaire
            features = [data[name] for name in FEATURE_NAMES]
        else: #Si ce n’est ni une liste ni un dict
            st.error("Format de données non reconnu. Doit être une liste ou un dictionnaire JSON.")
            return []
            
        if len(features) != 30:
            st.warning(f"Le format est correct, mais il faut entrer exactement 30 valeurs.")
            return []
       
        return [float(x) for x in features]#Si tout va bien (format OK et 30 valeurs), on convertit chaque élément en float

     #gestion des exceptions   
    except json.JSONDecodeError:
        st.error("Erreur de décodage JSON. vérifier la syntaxe.")
        return []
    except KeyError as e:
        st.error(f"Erreur : Clé manquante dans le dictionnaire. il faut avoir la clé {e}.")
        return []

#mode de saisie 
st.subheader("Mode de Saisie des Caractéristiques")
input_mode = st.radio( #Boutons radio pour choisir entre 2 modes
    "Comment voulez-vous entrer les 30 caractéristiques ?",
    ("Saisie Manuelle (Champs)", "Saisie par Liste/Dictionnaire (Texte)"),
)

features = []

# --- Saisie Manuelle ---
if input_mode == "Saisie Manuelle (Champs)":
    st.markdown("Entrée Manuelle (30 Champs)")
    st.write("Veuillez entrer les valeurs.")
    
    # 3 colonnes pour organisation (Mean, SE, Worst)
    col_mean, col_se, col_worst = st.columns(3)
    features.extend(create_input_group(col_mean, "Moyennes (Mean)", 0))
    features.extend(create_input_group(col_se, "Erreurs Standard (SE)", 10))
    features.extend(create_input_group(col_worst, "Pires Valeurs (Worst)", 20))

    
    '''features.extend() ajoute les 30 valeurs à la liste globale'''


# --- Saisie par Liste/Dictionnaire ---
elif input_mode == "Saisie par Liste/Dictionnaire (Texte)":
    st.markdown(" Entrée Texte (Liste ou Dictionnaire)")
    st.write("Entrez les 30 valeurs. Formats acceptés :")
    
    
    example_list = str(list(np.full(30, 0.5)))
    st.code(f"Liste : {example_list[:75]}... (30 valeurs)") #just affichage (voir interface)
    
    example_dict = str({name: 0.5 for name in FEATURE_NAMES})#Affiche : Dictionnaire : {'mean radius': 0.5,
                                                             #'mean texture': 0.5  (30 paires clé/valeur))
    st.code(f"Dictionnaire : {example_dict[:75]}... (30 paires clé/valeur)")
    
    text_input = st.text_area(
        "Collez ici votre Liste (séparée par des virgules) ou votre Dictionnaire JSON :", 
        height=200
    )
    features = parse_json_input(text_input) #lire

st.markdown("---")


# boutton de prediction
if st.button("PRÉDIRE le type de tumeur", type="primary"):
    if len(features) != 30:
        st.error(f"**Impossible de prédire.** Assurez-vous d'avoir entré exactement 30 caractéristiques.")
    else:
        try:
            features = [float(f) for f in features]  # Force conversion numérique
            result = predict_tumor(models, scaler, model_name, features)
            
            # Affichage résultat 
            st.markdown("## Résultat de la Prédiction")
            if result == "Maligne":
                st.error(f"Le modèle **{model_name}** prédit que la tumeur est **MALIGNE**.")
            else:
                st.success(f"Le modèle **{model_name}** prédit que la tumeur est **BÉNIGNE**.")
            
            # Détails
            st.markdown("---")
            with st.expander("Voir les 30 valeurs soumises"):
                df_features = {name: val for name, val in zip(FEATURE_NAMES, features)}
                st.json(df_features)
                
        except ValueError:
            st.error("Les valeurs entrées ne sont pas toutes numériques.")
