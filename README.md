# Credit Scoring API — pipeline MLOps

API de scoring de crédit : elle estime la probabilité de défaut et renvoie une
décision (`accordé`, `accordé sous condition` ou `refusé`). Le modèle est
entraîné avec scikit-learn et suivi dans MLflow. Les données sont versionnées
avec DVC et stockées sur Google Drive.

## Architecture CI/CD

```text
Pull request vers main / push sur main / lancement manuel
              |
              v
  1-2. Entraînement + Tests
              |
       artefact modèle
              v
       4. Build Docker
              | PR: Render ignoré
              | push main: Render déployé
              v
     5. Déploiement Render
              |
     contrôle de /health
```

Le workflow [`ci-cd.yml`](.github/workflows/ci-cd.yml) définit trois jobs avec
des dépendances explicites :

1. **1-2. Entraînement + Tests** — Python 3.12, dépendances de ML, récupération
   des données par `dvc pull`, nettoyage, construction des features, entraînement
   baseline avec MLflow, export du modèle, calibration du seuil et tests API.
   Les fichiers modèle/scaler/features/seuil/provenance sont transmis au job
   Docker comme artifact GitHub.
2. **4. Build Docker** — télécharge l'artifact, construit l'image avec le
   Dockerfile et démarre le conteneur pour tester `/health` et une prédiction.
3. **5. Déploiement Render** — après réussite des deux jobs précédents, appelle
   le Deploy Hook Render puis vérifie que l'URL publique répond sur `/health`.

Une pull request vers `main` exécute les jobs d'entraînement/tests et Docker ;
le job Render est ignoré. Le déploiement n'est exécuté qu'après un push sur
`main` (notamment après fusion de la PR), ou par lancement manuel sur `main`.

## Technologies

- Python 3.12, FastAPI, Uvicorn
- scikit-learn, pandas, NumPy, joblib
- MLflow pour le suivi d'expériences
- DVC avec un remote Google Drive pour les jeux de données
- Docker et GitHub Actions
- Render Web Service (runtime Docker)

## Structure utile

```text
.
├── .github/workflows/ci-cd.yml  # CI/CD : entraînement, tests, Docker, Render
├── data/                        # fichiers .dvc, les CSV sont stockés sur DVC
├── models/                      # modèle et artefacts utilisés par l'API
├── src/
│   ├── api/main.py               # endpoints /health et /predict
│   ├── data/clean_data.py        # nettoyage
│   ├── features/build_features.py # features, split et scaler
│   └── models/                   # entraînement, export, décision, calibration
├── tests/test_api.py             # tests API
├── Dockerfile                    # image d'inférence pour Render
├── requirements.txt              # dépendances ML, MLflow et tests
├── requirements-dvc.txt          # environnement isolé pour le remote Google Drive
└── requirements-api.txt          # dépendances minimales d'inférence
```

## Exécuter localement

Python 3.12 est recommandé afin de correspondre à l'image Docker. DVC utilise
un environnement séparé pour éviter le conflit de versions OpenSSL avec les
dépendances du modèle.

```powershell
py -3.12 -m venv .venv-dvc
.\.venv-dvc\Scripts\Activate.ps1
python -m pip install -r requirements-dvc.txt
dvc pull
deactivate

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Après avoir récupéré les données avec l'environnement DVC ci-dessus, lancer
l'entraînement dans l'environnement ML :

```powershell
python -m src.data.clean_data
python -m src.features.build_features
python -m src.models.train_baseline
python -m src.models.export_model --experiments credit_scoring_baseline
python -m src.models.explain_and_calibrate --skip-shap
pytest -q
```

`--skip-shap` évite de générer les explications SHAP pendant l'entraînement
automatisé ; la calibration du seuil est toujours exécutée. Pour générer aussi
le graphique SHAP, lancer `python -m src.models.explain_and_calibrate` sans
cette option (le modèle doit être compatible avec `TreeExplainer`).

Pour lancer uniquement l'API avec les artefacts existants :

```powershell
pip install -r requirements-api.txt
uvicorn src.api.main:app --reload --port 8000
```

- Documentation interactive : <http://localhost:8000/docs>
- Santé : <http://localhost:8000/health>
- Prédiction : `POST http://localhost:8000/predict`

Exemple de prédiction PowerShell :

```powershell
$body = @{
  RevolvingUtilizationOfUnsecuredLines = 0.35
  age = 42
  "NumberOfTime30-59DaysPastDueNotWorse" = 0
  DebtRatio = 0.28
  MonthlyIncome = 4500
  NumberOfOpenCreditLinesAndLoans = 6
  NumberOfTimes90DaysLate = 0
  NumberRealEstateLoansOrLines = 1
  "NumberOfTime60-89DaysPastDueNotWorse" = 0
  NumberOfDependents = 1
} | ConvertTo-Json

Invoke-RestMethod -Uri http://localhost:8000/predict `
  -Method Post -ContentType "application/json" -Body $body
```

## Construire et vérifier Docker localement

```powershell
docker build -t projet-ia .
docker run --rm -p 8000:8000 -e PORT=8000 projet-ia
```

Puis vérifier `http://localhost:8000/health` et envoyer une prédiction sur
`http://localhost:8000/predict`. Le Dockerfile utilise seulement
`requirements-api.txt`, ne copie pas les jeux de données dans l'image, et
écoute sur le port fourni par Render (`PORT`, avec `8000` par défaut en local).

## Configurer Render

1. Créer un **Web Service** Render à partir du dépôt GitHub.
2. Sélectionner la branche `main`, le runtime **Docker**, la racine du dépôt
   (`.`) et le fichier `Dockerfile`.
3. Désactiver l'auto-déploiement Render si le workflow GitHub doit être l'unique
   déclencheur de déploiement.
4. Créer un **Deploy Hook** dans les paramètres du service.
5. Copier l'URL publique du service (par exemple l'URL Render terminant par
   `.onrender.com`) pour la configuration GitHub ci-dessous.

Le hook déclenche le déploiement ; le contrôle CI vérifie ensuite que
`<URL_RENDER>/health` répond HTTP 200. Ce contrôle confirme que l'API est
disponible, mais sans clé API Render il ne vérifie pas l'identifiant exact du
déploiement.

### Secrets et variables GitHub

Dans **Settings → Secrets and variables → Actions**, créer :

**Secrets**

- `DVC_GDRIVE_SERVICE_ACCOUNT_JSON` — contenu JSON de la clé d'un compte de
  service Google autorisé à lire le dossier DVC. Partager le dossier Google
  Drive avec l'adresse e-mail de ce compte. Ne pas enregistrer cette clé dans
  le dépôt.
- `RENDER_DEPLOY_HOOK_URL` — URL privée du Deploy Hook du Web Service Render.

**Variable**

- `RENDER_SERVICE_URL` — URL publique de base du service Render, sans `/health`
  (par exemple `https://nom-du-service.onrender.com`). Elle est utilisée pour
  vérifier l'API après le déclenchement du hook.

L'URL publique finale n'est pas encore connue ; elle sera fournie par Render
après la création du service et reportée dans `RENDER_SERVICE_URL`.

## Endpoints

| Méthode | Endpoint | Résultat attendu |
|---|---|---|
| `GET` | `/health` | `200`, `{"status":"ok"}` |
| `POST` | `/predict` | `200`, avec `probability_default` et `decision` |

`POST /predict` attend les dix champs du payload d'exemple ci-dessus. La
documentation interactive FastAPI est disponible à `/docs`.
