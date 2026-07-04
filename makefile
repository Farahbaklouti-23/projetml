# =====================================================
# MAKEFILE - ML Pipeline Heart Disease Prediction
# =====================================================

PYTHON = python3
VENV = venv
DATA = heart_disease_uci.csv
MODEL = models/best_model.pkl
PREPROCESSOR = models/preprocessor.pkl

# =====================================================
# SETUP
# =====================================================

venv:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

install-api:
	$(PYTHON) -m pip install -r requirements.txt

# =====================================================
# DATA & MODEL
# =====================================================

prepare:
	$(PYTHON) main.py prepare --data $(DATA)

train:
	$(PYTHON) main.py train --data $(DATA) --model xgboost

evaluate:
	$(PYTHON) main.py evaluate --data $(DATA) \
		--model-path $(MODEL) \
		--preprocessor-path $(PREPROCESSOR)

full:
	$(PYTHON) main.py full-pipeline --data $(DATA) --save-best

# =====================================================
# CODE QUALITY
# =====================================================

format:
	black main.py model_pipeline.py app.py tests/

lint:
	flake8 main.py model_pipeline.py app.py tests/ \
		--max-line-length=79 --count

test:
	pytest tests/ -v --tb=short

check: format lint test

# =====================================================
# FASTAPI
# =====================================================

api:
	$(PYTHON) -m uvicorn app:app --reload --host 0.0.0.0 --port 8000

api-prod:
	$(PYTHON) -m gunicorn -w 4 -k uvicorn.workers.UvicornWorker \
		app:app --host 0.0.0.0 --port 8000

client:
	$(PYTHON) client_example.py
	
# =====================================================
# mflow
# =====================================================

mlflow:
	venv/bin/python -m mlflow ui --host 127.0.0.1 --port 5000

# =====================================================
# UTILS
# =====================================================

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .coverage htmlcov

clean-models:
	rm -rf models/*.pkl

distclean: clean clean-models
	rm -rf $(VENV) mlruns mlflow.db

info:
	@echo "=== PROJECT INFO ==="
	@echo "Data: $(DATA)"
	@echo "Model: $(MODEL)"
	@echo "Python: $(PYTHON)"
	@echo "Venv: $(VENV)"
	@echo ""
	@echo "=== AVAILABLE COMMANDS ==="
	@echo "Setup:"
	@echo "  make venv              - Create virtual environment"
	@echo "  make install-api       - Install FastAPI dependencies"
	@echo ""
	@echo "Data & Training:"
	@echo "  make prepare           - Prepare data (with MLflow tracking)"
	@echo "  make train             - Train XGBoost model (with MLflow)"
	@echo "  make evaluate          - Evaluate model (with MLflow)"
	@echo "  make full              - Full pipeline all models (with MLflow)"
	@echo ""
	@echo "Quality:"
	@echo "  make format            - Format code with Black"
	@echo "  make lint              - Lint with Flake8"
	@echo "  make test              - Run pytest tests"
	@echo "  make check             - Format + Lint + Test"
	@echo ""
	@echo "MLflow (EXCELLENCE!):"
	@echo "  make mlflow            - MLflow UI (0.0.0.0:5000, SQLite backend)"
	@echo "  make mlflow-local      - MLflow UI (127.0.0.1:5000, SQLite backend)"
	@echo ""
	@echo "FastAPI:"
	@echo "  make api               - Start FastAPI dev (reload on)"
	@echo "  make api-prod          - Start FastAPI prod (gunicorn)"
	@echo "  make client            - Run example client"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean             - Remove cache/temp files"
	@echo "  make clean-models      - Remove trained models"
	@echo "  make distclean         - Clean + venv + MLflow db"

# =====================================================
# DOCKER
# =====================================================

DOCKER_IMAGE_NAME = farahbaklouti
DOCKER_USERNAME = farahbaklouti# À adapter si différent de ton username DockerHub!

docker-build:
	docker build -t $(DOCKER_IMAGE_NAME):latest .
	@echo "✓ Image Docker construite: $(DOCKER_IMAGE_NAME):latest"

docker-run:
	docker run -p 8000:8000 \
		-v $(PWD)/models:/app/models \
		$(DOCKER_IMAGE_NAME):latest
	@echo "✓ Conteneur lancé: http://localhost:8000"

docker-login:
	docker login

docker-tag:
	docker tag $(DOCKER_IMAGE_NAME):latest $(DOCKER_USERNAME)/$(DOCKER_IMAGE_NAME):latest
	@echo "✓ Tag ajouté: $(DOCKER_USERNAME)/$(DOCKER_IMAGE_NAME):latest"

docker-push: docker-tag
	docker push $(DOCKER_USERNAME)/$(DOCKER_IMAGE_NAME):latest
	@echo "✓ Image pushée sur Docker Hub!"
	@echo "   https://hub.docker.com/r/$(DOCKER_USERNAME)/$(DOCKER_IMAGE_NAME)"

docker-all: docker-build docker-push
	@echo "✓ Build + Push terminé!"

docker-clean:
	docker rmi $(DOCKER_IMAGE_NAME):latest
	docker rmi $(DOCKER_USERNAME)/$(DOCKER_IMAGE_NAME):latest 2>/dev/null || true
	@echo "✓ Images Docker supprimées"

.PHONY: docker-build docker-run docker-login docker-tag docker-push docker-all docker-clean
