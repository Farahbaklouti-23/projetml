"""
Model Pipeline Module - Modularisation du Code ML
Contient toutes les fonctions réutilisables pour le pipeline de
prédiction de la sévérité de la maladie cardiaque (UCI Heart Disease)
"""

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Scikit-learn imports
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Models
from xgboost import XGBClassifier

# SMOTE for imbalance
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Classe pour le prétraitement des données"""

    def __init__(self, numeric_features=None,
                 categorical_features=None):
        """
        Initialiser le préprocesseur.

        Args:
            numeric_features: Liste des colonnes numériques
            categorical_features: Liste des colonnes catégoriques
        """
        self.numeric_features = numeric_features or []
        self.categorical_features = categorical_features or []
        self.preprocessor = None
        self.scaler = None

    def _create_preprocessing_pipeline(self):
        """Créer le pipeline de préprocessing"""

        # Pipeline pour les colonnes numériques
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        # Pipeline pour les colonnes catégoriques
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant',
                                      fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore',
                                     sparse_output=False))
        ])

        # Combiner les deux pipelines
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_features),
                ('cat', categorical_transformer,
                 self.categorical_features)
            ])

        return preprocessor

    def fit(self, X_train):
        """
        Adapter le préprocessor sur les données d'entraînement.

        Args:
            X_train: DataFrame d'entraînement

        Returns:
            self
        """
        # Identifier les types de colonnes si non spécifiés
        if not self.numeric_features:
            self.numeric_features = (
                X_train.select_dtypes(include=['int64', 'float64'])
                .columns.tolist()
            )
        if not self.categorical_features:
            self.categorical_features = (
                X_train.select_dtypes(include=['object', 'category'])
                .columns.tolist()
            )

        self.preprocessor = self._create_preprocessing_pipeline()
        self.preprocessor.fit(X_train)
        return self

    def transform(self, X):
        """
        Transformer les données.

        Args:
            X: DataFrame à transformer

        Returns:
            Données transformées
        """
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        return self.preprocessor.transform(X)

    def fit_transform(self, X):
        """Adapter et transformer en une seule étape"""
        return self.fit(X).transform(X)


def prepare_data(csv_path, test_size=0.2, random_state=42,
                 target_col='num'):
    """
    Charger et prétraiter les données.

    Args:
        csv_path: Chemin du fichier CSV
        test_size: Proportion de test (défaut: 0.2)
        random_state: Seed pour la reproductibilité
        target_col: Nom de la colonne cible

    Returns:
        tuple: (X_train, X_test, y_train, y_test, preprocessor,
                feature_names)
    """
    print("=" * 60)
    print("ÉTAPE 1: Chargement et Préparation des Données")
    print("=" * 60)

    # Charger les données
    data = pd.read_csv(csv_path)
    print(f"✓ Données chargées: {data.shape[0]} lignes, "
          f"{data.shape[1]} colonnes")

    # Supprimer la colonne 'id' (non nécessaire pour la prédiction)
    if 'id' in data.columns:
        data = data.drop(columns=['id'])
        print("✓ Colonne 'id' supprimée")

    # Remplacer classe 4 par classe 3 (réduire à 4 classes: 0, 1, 2, 3)
    if target_col in data.columns and (data[target_col] == 4).any():
        data[target_col] = data[target_col].replace(4, 3)
        print("✓ Classe 4 remplacée par classe 3 (4 classes: 0, 1, 2, 3)")

    # Forcer les colonnes object (catégoriques) en string pour éviter
    # les erreurs de type mixte (ex: True/False bool + 'missing' str)
    for col in data.columns:
        if data[col].dtype == "object":
            data[col] = data[col].astype(str)

    # Séparer features et target
    X = data.drop(columns=[target_col])
    y = data[target_col]

    print(f"✓ Target: {target_col}")
    print(f"✓ Distribution des classes: \n{y.value_counts()}")

    # Diviser en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"✓ Train set: {X_train.shape[0]}, Test set: {X_test.shape[0]}")

    # Préprocessing
    preprocessor = DataPreprocessor()
    preprocessor.fit(X_train)

    X_train_transformed = preprocessor.transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    print(f"✓ Données prétraitées: {X_train_transformed.shape[1]} "
          f"features")
    print()

    return (X_train_transformed, X_test_transformed, y_train, y_test,
            preprocessor, X.columns.tolist())


def train_model(X_train, y_train, model_name='xgboost',
                use_smote=True):
    """
    Entraîner un modèle ML.

    Args:
        X_train: Features d'entraînement (déjà prétraitées)
        y_train: Labels d'entraînement
        model_name: Nom du modèle ('xgboost', 'random_forest',
                   'logistic_regression', 'gradient_boosting')
        use_smote: Utiliser SMOTE pour le déséquilibre

    Returns:
        tuple: (model, model_name)
    """
    print("=" * 60)
    print(f"ÉTAPE 2: Entraînement du Modèle - {model_name}")
    print("=" * 60)

    # Définir le modèle
    if model_name.lower() == 'xgboost':
        classifier = XGBClassifier(
            max_depth=3,
            learning_rate=0.05,
            n_estimators=200,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.1,
            min_child_weight=1,
            reg_alpha=0.1,
            reg_lambda=1,
            objective='multi:softprob',
            eval_metric='mlogloss'
        )
    elif model_name.lower() == 'random_forest':
        classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=3,
            random_state=42,
            n_jobs=-1
        )
    elif model_name.lower() == 'gradient_boosting':
        classifier = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            random_state=42
        )
    elif model_name.lower() == 'logistic_regression':
        classifier = LogisticRegression(
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
    else:
        raise ValueError(f"Model {model_name} not supported")

    # Créer le pipeline
    if use_smote:
        pipeline = ImbPipeline(steps=[
            ('smote', SMOTE(random_state=42)),
            ('classifier', classifier)
        ])
        print("✓ SMOTE activé pour gérer le déséquilibre")
    else:
        pipeline = Pipeline(steps=[
            ('classifier', classifier)
        ])

    # Entraîner
    print("⏳ Entraînement en cours...")
    pipeline.fit(X_train, y_train)
    print(f"✓ Modèle {model_name} entraîné avec succès")
    print()

    return pipeline, model_name


def evaluate_model(model, X_test, y_test, model_name='model'):
    """
    Évaluer les performances du modèle.

    Args:
        model: Modèle entraîné
        X_test: Features de test
        y_test: Labels de test
        model_name: Nom du modèle (pour l'affichage)

    Returns:
        dict: Dictionnaire des métriques
    """
    print("=" * 60)
    print(f"ÉTAPE 3: Évaluation du Modèle - {model_name}")
    print("=" * 60)

    # Prédictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # Calculer les métriques
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted',
                                zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted',
                          zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    # Afficher les résultats
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print()

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    print("Matrice de confusion:")
    print(cm)
    print()

    # Rapport détaillé
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }

    return metrics


def save_model(model, model_path='models/best_model.pkl',
               preprocessor=None,
               preprocessor_path='models/preprocessor.pkl'):
    """
    Sauvegarder le modèle entraîné.

    Args:
        model: Modèle à sauvegarder
        model_path: Chemin pour sauvegarder le modèle
        preprocessor: Preprocessor à sauvegarder (optionnel)
        preprocessor_path: Chemin pour sauvegarder le preprocessor

    Returns:
        bool: True si succès
    """
    print("=" * 60)
    print("ÉTAPE 4: Sauvegarde du Modèle")
    print("=" * 60)

    # Créer le dossier s'il n'existe pas
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    # Sauvegarder le modèle
    joblib.dump(model, model_path)
    print(f"✓ Modèle sauvegardé: {model_path}")

    # Sauvegarder le preprocessor
    if preprocessor is not None:
        joblib.dump(preprocessor, preprocessor_path)
        print(f"✓ Preprocessor sauvegardé: {preprocessor_path}")

    print()
    return True


def load_model(model_path='models/best_model.pkl',
               preprocessor_path='models/preprocessor.pkl'):
    """
    Charger un modèle sauvegardé.

    Args:
        model_path: Chemin du modèle
        preprocessor_path: Chemin du preprocessor

    Returns:
        tuple: (model, preprocessor)
    """
    print("=" * 60)
    print("Chargement du Modèle")
    print("=" * 60)

    model = joblib.load(model_path)
    print(f"✓ Modèle chargé: {model_path}")

    preprocessor = None
    if Path(preprocessor_path).exists():
        preprocessor = joblib.load(preprocessor_path)
        print(f"✓ Preprocessor chargé: {preprocessor_path}")

    print()
    return model, preprocessor


def plot_confusion_matrix(confusion_matrix, class_names=None,
                          title='Confusion Matrix'):
    """
    Afficher la matrice de confusion.

    Args:
        confusion_matrix: Matrice de confusion
        class_names: Noms des classes
        title: Titre du graphique
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()


def predict_new_sample(model, preprocessor, sample_data):
    """
    Prédire la classe pour un nouvel échantillon.

    Args:
        model: Modèle entraîné
        preprocessor: Preprocessor
        sample_data: DataFrame avec une seule ligne

    Returns:
        tuple: (prediction, probabilities)
    """
    # Prétraiter l'échantillon
    X_transformed = preprocessor.transform(sample_data)

    # Prédire
    prediction = model.predict(X_transformed)[0]
    probabilities = model.predict_proba(X_transformed)[0]

    return prediction, probabilities
