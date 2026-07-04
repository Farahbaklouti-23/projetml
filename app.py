"""
FastAPI Application - API REST pour le Pipeline ML
Endpoints pour prédiction de sévérité maladie cardiaque
"""

import os
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model_pipeline import (
    DataPreprocessor,
    evaluate_model,
    load_model,
    predict_new_sample,
    prepare_data,
    save_model,
    train_model
)

# ─────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Heart Disease Prediction API",
    description="API pour la prédiction de sévérité de maladie cardiaque",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chemins
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# État global
current_model = None
current_preprocessor = None
current_model_name = "xgboost"


# ─────────────────────────────────────────────────────────────────────────
# PYDANTIC MODELS
# ─────────────────────────────────────────────────────────────────────────

class PredictionInput(BaseModel):
    """Modèle pour prédiction - valeurs numériques (après encodage)"""
    age: int = Field(..., ge=0, le=150, description="Âge")
    sex: int = Field(..., description="Sexe encodé")
    dataset: int = Field(..., description="Dataset encodé")
    cp: int = Field(..., description="CP encodé")
    trestbps: int = Field(..., ge=80, le=200,
                         description="Pression artérielle")
    chol: int = Field(..., ge=100, le=600,
                     description="Cholestérol")
    fbs: int = Field(..., description="FBS encodé")
    restecg: int = Field(..., description="Restecg encodé")
    thalch: int = Field(..., ge=60, le=220,
                       description="FC max")
    exang: int = Field(..., description="Exang encodé")
    oldpeak: float = Field(..., ge=0, le=10,
                          description="ST depression")
    slope: int = Field(..., description="Slope encodé")
    ca: int = Field(..., ge=0, le=4,
                   description="CA")
    thal: int = Field(..., description="Thal encodé")


class PredictionResponse(BaseModel):
    """Modèle pour la réponse de prédiction"""
    prediction: int
    probabilities: Dict[int, float]
    confidence: float


class TrainingRequest(BaseModel):
    """Modèle pour entraînement"""
    model_name: str = Field("xgboost",
                            description="Type de modèle")
    use_smote: bool = Field(True,
                           description="Utiliser SMOTE")


class TrainingResponse(BaseModel):
    """Modèle pour réponse d'entraînement"""
    model_name: str
    status: str
    message: str


class MetricsResponse(BaseModel):
    """Modèle pour les métriques"""
    accuracy: float
    precision: float
    recall: float
    f1_score: float


class HealthResponse(BaseModel):
    """Modèle pour health check"""
    status: str
    model_loaded: bool
    model_name: str = None


# ─────────────────────────────────────────────────────────────────────────
# ENDPOINTS - HEALTH CHECK
# ─────────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Vérifier l'état de l'API"""
    return {
        "status": "ok",
        "model_loaded": current_model is not None,
        "model_name": current_model_name if current_model else None
    }


# ─────────────────────────────────────────────────────────────────────────
# ENDPOINTS - PRÉDICTIONS
# ─────────────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictionResponse,
          tags=["Predictions"])
async def predict(patient_data: PredictionInput):
    """
    Prédire la classe pour un nouveau patient

    Args:
        patient_data: Données du patient

    Returns:
        Prédiction avec probabilités
    """
    if current_model is None:
        raise HTTPException(status_code=400,
                          detail="Aucun modèle chargé. "
                                 "Entraîner d'abord un modèle.")

    try:
        # Convertir en DataFrame
        data_dict = patient_data.dict()
        df = pd.DataFrame([data_dict])

        # Prédire
        prediction, probabilities = predict_new_sample(
            current_model,
            current_preprocessor,
            df
        )

        # Formater la réponse
        prob_dict = {i: float(p) for i, p in enumerate(probabilities)}
        confidence = float(probabilities.max())

        return {
            "prediction": int(prediction),
            "probabilities": prob_dict,
            "confidence": confidence
        }

    except Exception as e:
        raise HTTPException(status_code=500,
                          detail=f"Erreur de prédiction: {str(e)}")


@app.post("/predict_batch", tags=["Predictions"])
async def predict_batch(file: UploadFile = File(...)):
    """
    Prédictions en batch via CSV upload

    Args:
        file: Fichier CSV avec données

    Returns:
        Liste des prédictions
    """
    if current_model is None:
        raise HTTPException(status_code=400,
                          detail="Aucun modèle chargé.")

    try:
        # Lire le CSV
        contents = await file.read()
        df = pd.read_csv(pd.io.common.StringIO(contents.decode()))

        # Prédictions
        X_transformed = current_preprocessor.transform(df)
        predictions = current_model.predict(X_transformed)
        probabilities = current_model.predict_proba(X_transformed)

        results = []
        for i, pred in enumerate(predictions):
            prob_dict = {j: float(probabilities[i][j])
                        for j in range(len(probabilities[i]))}
            results.append({
                "row": i,
                "prediction": int(pred),
                "probabilities": prob_dict,
                "confidence": float(probabilities[i].max())
            })

        return {"predictions": results, "total": len(results)}

    except Exception as e:
        raise HTTPException(status_code=500,
                          detail=f"Erreur batch: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────
# ENDPOINTS - MODÈLES
# ─────────────────────────────────────────────────────────────────────────

@app.post("/train", response_model=TrainingResponse,
          tags=["Model Training"])
async def train(request: TrainingRequest):
    """
    Entraîner un nouveau modèle

    Args:
        request: Configuration d'entraînement

    Returns:
        Status et message
    """
    global current_model, current_preprocessor, current_model_name

    try:
        print(f"\n{'='*60}")
        print(f"Entraînement: {request.model_name}")
        print(f"{'='*60}")

        # Préparer les données
        X_train, X_test, y_train, y_test, preprocessor, _ = (
            prepare_data("heart_disease_uci.csv")
        )

        # Entraîner
        model, model_name = train_model(
            X_train, y_train,
            model_name=request.model_name,
            use_smote=request.use_smote
        )

        # Sauvegarder
        save_model(
            model,
            model_path=str(MODELS_DIR / "best_model.pkl"),
            preprocessor=preprocessor,
            preprocessor_path=str(MODELS_DIR / "preprocessor.pkl")
        )

        # Charger en mémoire
        current_model = model
        current_preprocessor = preprocessor
        current_model_name = model_name

        return {
            "model_name": model_name,
            "status": "success",
            "message": f"Modèle {model_name} entraîné et sauvegardé"
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=400,
            detail="Fichier heart_disease_uci.csv non trouvé"
        )
    except Exception as e:
        raise HTTPException(status_code=500,
                          detail=f"Erreur d'entraînement: {str(e)}")


@app.get("/load-model", response_model=TrainingResponse,
         tags=["Model Training"])
async def load_existing_model():
    """
    Charger un modèle existant depuis le disque
    """
    global current_model, current_preprocessor, current_model_name

    try:
        model_path = str(MODELS_DIR / "best_model.pkl")
        preprocessor_path = str(MODELS_DIR / "preprocessor.pkl")

        if not Path(model_path).exists():
            raise HTTPException(
                status_code=404,
                detail="Aucun modèle sauvegardé trouvé"
            )

        model, preprocessor = load_model(
            model_path=model_path,
            preprocessor_path=preprocessor_path
        )

        current_model = model
        current_preprocessor = preprocessor

        return {
            "model_name": current_model_name,
            "status": "success",
            "message": "Modèle chargé avec succès"
        }

    except Exception as e:
        raise HTTPException(status_code=500,
                          detail=f"Erreur de chargement: {str(e)}")


@app.get("/model-info", tags=["Model Info"])
async def model_info():
    """Obtenir les infos du modèle chargé"""
    if current_model is None:
        raise HTTPException(status_code=400,
                          detail="Aucun modèle chargé")

    return {
        "model_name": current_model_name,
        "model_type": type(current_model).__name__,
        "has_preprocessor": current_preprocessor is not None
    }


# ─────────────────────────────────────────────────────────────────────────
# ENDPOINTS - ÉVALUATION
# ─────────────────────────────────────────────────────────────────────────

@app.post("/evaluate", response_model=MetricsResponse,
          tags=["Model Evaluation"])
async def evaluate():
    """
    Évaluer le modèle sur le test set
    """
    if current_model is None:
        raise HTTPException(status_code=400,
                          detail="Aucun modèle chargé")

    try:
        X_train, X_test, y_train, y_test, _, _ = (
            prepare_data("heart_disease_uci.csv")
        )

        metrics = evaluate_model(current_model, X_test, y_test)

        return {
            "accuracy": metrics['accuracy'],
            "precision": metrics['precision'],
            "recall": metrics['recall'],
            "f1_score": metrics['f1_score']
        }

    except Exception as e:
        raise HTTPException(status_code=500,
                          detail=f"Erreur d'évaluation: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────
# ROOT ENDPOINT
# ─────────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
async def root():
    """Endpoint racine - informations sur l'API"""
    return {
        "name": "Heart Disease Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "health": "GET /health",
            "predict": "POST /predict",
            "predict_batch": "POST /predict_batch",
            "train": "POST /train",
            "load_model": "GET /load-model",
            "model_info": "GET /model-info",
            "evaluate": "POST /evaluate"
        }
    }


# ─────────────────────────────────────────────────────────────────────────
# STARTUP / SHUTDOWN
# ─────────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Événement au démarrage"""
    global current_model, current_preprocessor

    model_path = MODELS_DIR / "best_model.pkl"
    preprocessor_path = MODELS_DIR / "preprocessor.pkl"

    if model_path.exists() and preprocessor_path.exists():
        try:
            current_model, current_preprocessor = load_model(
                model_path=str(model_path),
                preprocessor_path=str(preprocessor_path)
            )
            print("✓ Modèle chargé au démarrage")
        except Exception as e:
            print(f"✗ Erreur chargement modèle: {str(e)}")
    else:
        print("ℹ Aucun modèle trouvé. Entraîner d'abord un modèle.")


# ─────────────────────────────────────────────────────────────────────────
# LANCER L'APP
# ─────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    print("\n" + "="*70)
    print("DÉMARRAGE DE L'API FASTAPI")
    print("="*70)
    print("\n📚 Documentation: http://localhost:8000/docs")
    print("🔄 ReDoc: http://localhost:8000/redoc")
    print("💓 API: http://localhost:8000")
    print("\n" + "="*70 + "\n")

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
