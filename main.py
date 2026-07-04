"""
Main Module - Script principal pour exécuter le pipeline ML
Permet d'exécuter les différentes étapes via des arguments CLI
INTÉGRATION MLFLOW - Suivi des expériences et métriques
"""

import sys
import argparse
import pandas as pd
import mlflow
import mlflow.sklearn

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict_new_sample,
)


def main():
    """Fonction principale"""

    parser = argparse.ArgumentParser(
        description=(
            "Pipeline ML pour la prédiction de la sévérité de la "
            "maladie cardiaque"
        )
    )

    subparsers = parser.add_subparsers(dest="command",
                                       help="Commande à exécuter")

    # Commande: prepare
    prepare_parser = subparsers.add_parser(
        "prepare", help="Charger et prétraiter les données"
    )
    prepare_parser.add_argument(
        "--data", type=str, required=True, help="Chemin du fichier CSV"
    )
    prepare_parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Taille du test set"
    )
    prepare_parser.add_argument(
        "--target", type=str, default="num",
        help="Nom de la colonne cible"
    )

    # Commande: train
    train_parser = subparsers.add_parser("train",
                                         help="Entraîner un modèle")
    train_parser.add_argument(
        "--data", type=str, required=True, help="Chemin du fichier CSV"
    )
    train_parser.add_argument(
        "--model",
        type=str,
        default="xgboost",
        choices=[
            "xgboost",
            "random_forest",
            "gradient_boosting",
            "logistic_regression",
        ],
        help="Type de modèle",
    )
    train_parser.add_argument(
        "--no-smote", action="store_true", help="Désactiver SMOTE"
    )
    train_parser.add_argument(
        "--save-path",
        type=str,
        default="models/best_model.pkl",
        help="Chemin pour sauvegarder le modèle",
    )

    # Commande: evaluate
    evaluate_parser = subparsers.add_parser("evaluate",
                                            help="Évaluer un modèle")
    evaluate_parser.add_argument(
        "--data", type=str, required=True, help="Chemin du fichier CSV"
    )
    evaluate_parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_model.pkl",
        help="Chemin du modèle",
    )
    evaluate_parser.add_argument(
        "--preprocessor-path",
        type=str,
        default="models/preprocessor.pkl",
        help="Chemin du preprocessor",
    )

    # Commande: full-pipeline
    full_parser = subparsers.add_parser(
        "full-pipeline", help="Exécuter le pipeline complet"
    )
    full_parser.add_argument(
        "--data", type=str, required=True, help="Chemin du fichier CSV"
    )
    full_parser.add_argument(
        "--models",
        type=str,
        default="xgboost,random_forest,gradient_boosting",
        help="Modèles à entraîner (séparés par virgule)",
    )
    full_parser.add_argument(
        "--save-best", action="store_true",
        help="Sauvegarder le meilleur modèle"
    )

    # Commande: predict
    predict_parser = subparsers.add_parser(
        "predict", help="Prédire pour un nouvel échantillon"
    )
    predict_parser.add_argument(
        "--model-path", type=str, required=True,
        help="Chemin du modèle"
    )
    predict_parser.add_argument(
        "--preprocessor-path", type=str, required=True,
        help="Chemin du preprocessor"
    )
    predict_parser.add_argument(
        "--sample",
        type=str,
        required=True,
        help="Chemin du fichier CSV avec l'échantillon",
    )

    args = parser.parse_args()

    if args.command == "prepare":
        command_prepare(args)
    elif args.command == "train":
        command_train(args)
    elif args.command == "evaluate":
        command_evaluate(args)
    elif args.command == "full-pipeline":
        command_full_pipeline(args)
    elif args.command == "predict":
        command_predict(args)
    else:
        parser.print_help()


def command_prepare(args):
    """Exécuter la préparation des données"""
    print("\n" + "=" * 70)
    print("PRÉPARATION DES DONNÉES")
    print("=" * 70 + "\n")

    try:
        # Configurer MLflow
        mlflow.set_experiment("Heart Disease Prediction")

        with mlflow.start_run(run_name="prepare_data"):
            # Logger les paramètres
            mlflow.log_param("csv_path", args.data)
            mlflow.log_param("test_size", args.test_size)
            mlflow.log_param("target_col", args.target)

            X_train, X_test, y_train, y_test, preprocessor, feature_names = (
                prepare_data(
                    csv_path=args.data,
                    test_size=args.test_size,
                    target_col=args.target
                )
            )

            # Logger les métriques
            mlflow.log_metric("train_samples", X_train.shape[0])
            mlflow.log_metric("test_samples", X_test.shape[0])
            mlflow.log_metric("num_features", X_train.shape[1])

            print("✓ Préparation réussie!")
            print(f"  - Train set shape: {X_train.shape}")
            print(f"  - Test set shape: {X_test.shape}")
            print("  - Run enregistré dans MLflow ✓")

    except Exception as e:
        print(f"✗ Erreur: {str(e)}")
        sys.exit(1)


def command_train(args):
    """Entraîner un modèle avec MLflow"""
    print("\n" + "=" * 70)
    print(f"ENTRAÎNEMENT DU MODÈLE: {args.model.upper()}")
    print("=" * 70 + "\n")

    try:
        # Configurer MLflow
        mlflow.set_experiment("Heart Disease Prediction")

        # Démarrer un run MLflow
        with mlflow.start_run(run_name=f"train_{args.model}"):
            # Préparer les données
            X_train, X_test, y_train, y_test, preprocessor, _ = (
                prepare_data(csv_path=args.data)
            )

            # Logger les paramètres
            mlflow.log_param("model_type", args.model)
            mlflow.log_param("use_smote", not args.no_smote)
            mlflow.log_param("test_size", 0.2)

            # Entraîner le modèle
            model, model_name = train_model(
                X_train, y_train,
                model_name=args.model,
                use_smote=not args.no_smote
            )

            # Évaluer
            metrics = evaluate_model(model, X_test, y_test,
                                     model_name=model_name)

            # Logger les métriques
            mlflow.log_metric("accuracy", metrics['accuracy'])
            mlflow.log_metric("precision", metrics['precision'])
            mlflow.log_metric("recall", metrics['recall'])
            mlflow.log_metric("f1_score", metrics['f1_score'])

            # Extraire et logger les hyperparamètres du modèle
            print("\n📊 Hyperparamètres du modèle:")
            if hasattr(model, 'named_steps'):
                classifier = model.named_steps.get('classifier',
                                                   model.named_steps.get(
                                                       'smote', model))
                if hasattr(classifier, 'get_params'):
                    params = classifier.get_params()
                    for key, value in params.items():
                        if not key.startswith('_'):
                            try:
                                mlflow.log_param(f"{key}", str(value))
                                print(f"  {key}: {value}")
                            except Exception:
                                pass

            # Logger le modèle avec types trusted
            mlflow.sklearn.log_model(
                model,
                "model",
                registered_model_name=f"heart_disease_{args.model}",
                skops_trusted_types=[
                    'imblearn.over_sampling._smote.base.SMOTE',
                    'imblearn.pipeline.Pipeline',
                    'xgboost.sklearn.XGBClassifier',
                    'xgboost.core.Booster'
                ]
            )

            # Sauvegarder aussi localement
            if args.save_path:
                preprocessor_path = args.save_path.replace(
                    "best_model.pkl", "preprocessor.pkl"
                )
                save_model(
                    model,
                    model_path=args.save_path,
                    preprocessor=preprocessor,
                    preprocessor_path=preprocessor_path,
                )

            print("\n✓ Entraînement et évaluation réussis!")
            print(f"  - Accuracy: {metrics['accuracy']:.4f}")
            print(f"  - F1-Score: {metrics['f1_score']:.4f}")
            print("  - Run enregistré dans MLflow ✓")

    except Exception as e:
        print(f"✗ Erreur: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def command_evaluate(args):
    """Évaluer un modèle existant"""
    print("\n" + "=" * 70)
    print("ÉVALUATION DU MODÈLE")
    print("=" * 70 + "\n")

    try:
        # Configurer MLflow
        mlflow.set_experiment("Heart Disease Prediction")

        with mlflow.start_run(run_name="evaluate_model"):
            # Logger les paramètres
            mlflow.log_param("model_path", args.model_path)
            mlflow.log_param("data_path", args.data)

            # Charger le modèle
            model, preprocessor = load_model(
                model_path=args.model_path,
                preprocessor_path=args.preprocessor_path
            )

            # Préparer les données
            X_train, X_test, y_train, y_test, _, _ = prepare_data(
                csv_path=args.data
            )

            # Évaluer
            metrics = evaluate_model(model, X_test, y_test,
                                     model_name="Model")

            # Logger les métriques
            mlflow.log_metric("accuracy", metrics['accuracy'])
            mlflow.log_metric("precision", metrics['precision'])
            mlflow.log_metric("recall", metrics['recall'])
            mlflow.log_metric("f1_score", metrics['f1_score'])

            print("✓ Évaluation réussie!")
            print("  - Run enregistré dans MLflow ✓")

    except Exception as e:
        print(f"✗ Erreur: {str(e)}")
        sys.exit(1)


def command_full_pipeline(args):
    """Exécuter le pipeline complet avec MLflow"""
    print("\n" + "=" * 70)
    print("PIPELINE COMPLET - ENTRAÎNEMENT DE PLUSIEURS MODÈLES")
    print("=" * 70 + "\n")

    try:
        # Configurer MLflow
        mlflow.set_experiment("Heart Disease Prediction")

        # Préparer les données une seule fois
        X_train, X_test, y_train, y_test, preprocessor, _ = (
            prepare_data(csv_path=args.data)
        )

        # Séparer les modèles
        models_list = [m.strip() for m in args.models.split(",")]

        # Stocker les résultats
        results = {}
        best_model = None
        best_score = -1
        best_name = None

        # Entraîner chaque modèle
        for model_name in models_list:
            print(f"\n{'='*70}")
            print(f"Entraînement: {model_name}")
            print("=" * 70)

            try:
                # Démarrer un run MLflow pour chaque modèle
                with mlflow.start_run(run_name=f"full_pipeline_{model_name}"):
                    # Logger les paramètres
                    mlflow.log_param("model_type", model_name)
                    mlflow.log_param("pipeline_type", "full_pipeline")

                    # Entraîner
                    model, _ = train_model(X_train, y_train,
                                           model_name=model_name)

                    # Évaluer
                    metrics = evaluate_model(model, X_test, y_test,
                                             model_name=model_name)
                    results[model_name] = metrics

                    # Logger les métriques
                    mlflow.log_metric("accuracy", metrics['accuracy'])
                    mlflow.log_metric("precision", metrics['precision'])
                    mlflow.log_metric("recall", metrics['recall'])
                    mlflow.log_metric("f1_score", metrics['f1_score'])

                    # Extraire et logger les hyperparamètres
                    if hasattr(model, 'named_steps'):
                        classifier = model.named_steps.get(
                            'classifier',
                            model.named_steps.get('smote', model))
                        if hasattr(classifier, 'get_params'):
                            params = classifier.get_params()
                            for key, value in params.items():
                                if not key.startswith('_'):
                                    try:
                                        mlflow.log_param(f"{key}",
                                                         str(value))
                                    except Exception:
                                        pass

                    # Logger le modèle avec types trusted
                    mlflow.sklearn.log_model(
                        model,
                        "model",
                        registered_model_name=f"heart_disease_{model_name}",
                        skops_trusted_types=[
                            'imblearn.over_sampling._smote.base.SMOTE',
                            'imblearn.pipeline.Pipeline',
                            'xgboost.sklearn.XGBClassifier',
                            'xgboost.core.Booster'
                        ]
                    )

                    # Garder track du meilleur
                    if metrics["accuracy"] > best_score:
                        best_score = metrics["accuracy"]
                        best_model = model
                        best_name = model_name

            except Exception as e:
                print(f"✗ Erreur avec {model_name}: {str(e)}")
                continue

        # Résumé
        print("\n" + "=" * 70)
        print("RÉSUMÉ COMPARATIF")
        print("=" * 70)

        for name, metrics in results.items():
            print(
                f"{name:20s} | Accuracy: {metrics['accuracy']:.4f} | "
                f"F1: {metrics['f1_score']:.4f}"
            )

        print(f"\n🏆 Meilleur modèle: {best_name} "
              f"(Accuracy: {best_score:.4f})")
        print("✓ Tous les runs ont été enregistrés dans MLflow")

        # Sauvegarder le meilleur
        if args.save_best and best_model:
            save_model(
                best_model,
                model_path="models/best_model.pkl",
                preprocessor=preprocessor,
                preprocessor_path="models/preprocessor.pkl",
            )

    except Exception as e:
        print(f"✗ Erreur: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def command_predict(args):
    """Prédire pour un nouvel échantillon"""
    print("\n" + "=" * 70)
    print("PRÉDICTION POUR UN NOUVEL ÉCHANTILLON")
    print("=" * 70 + "\n")

    try:
        # Charger le modèle
        model, preprocessor = load_model(
            model_path=args.model_path,
            preprocessor_path=args.preprocessor_path
        )

        # Charger l'échantillon
        sample = pd.read_csv(args.sample)
        print(f"✓ Échantillon chargé: {sample.shape}")
        print(sample)
        print()

        # Prédire
        prediction, probabilities = predict_new_sample(model, preprocessor,
                                                       sample)

        print(f"Prédiction: Classe {prediction}")
        print("Probabilités:")
        for i, prob in enumerate(probabilities):
            print(f"  Classe {i}: {prob:.4f}")

    except Exception as e:
        print(f"✗ Erreur: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    # Afficher un message d'aide si aucun argument
    if len(sys.argv) == 1:
        print("\n" + "=" * 70)
        print("PIPELINE ML - PRÉDICTION MALADIE CARDIAQUE")
        print("=" * 70)
        print("\nCommandes disponibles:")
        print("  prepare         - Charger et prétraiter les données")
        print("  train           - Entraîner un modèle spécifique")
        print("  evaluate        - Évaluer un modèle existant")
        print("  full-pipeline   - Entraîner plusieurs modèles")
        print("  predict         - Prédire pour un nouvel échantillon")
        print("\nUtilisez: python main.py <command> --help")
        print("=" * 70 + "\n")
        sys.exit(0)

    main()
