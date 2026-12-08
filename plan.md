# Plan d'action — Projet Machine Learning ESILV (Groupe de 3)

**Sujet** : *Real-Time Seismic Early Warning: Prediction of Tsunami Triggering (`Tsu`) and Felt Shaking Intensity (`MMI Int`)*  
**Base actuelle (déjà faite)** : filtrage des données (`Data/earthquakes_filtered.csv`), EDA + tests statistiques (`src/eda_tsunami.py` + 3 figures), pipeline anti-leakage + split temporel (`< 2012` vs `>= 2012`) + seuil F2 optimisé sur CV (`src/baseline_tsunami.py`), Random Forest tuné (`src/random_forest_tsunami.py`), SVM RBF calibré (`src/svm_tsunami.py`), `requirements.txt` figé.

> **Rappel barème (/20)** : `PROMPT_LOG.md` (**4 pts**) + `AI_AUDIT.md` (**5 pts**) + Reproductibilité (**3 pts**) + Rapport EN (**2 pts**, +1/+2 pts bonus LaTeX, sinon note ÷ 2 si pas en anglais) + Soutenance individuelle (**6 pts**).  
> **Règle d'or (groupe de 3)** : pour atteindre les **4–6 prompts** et **≥ 4 erreurs d'IA** exigés (min. 1 par étudiant), prévoir **2 entrées pour Membre 1, 1–2 pour Membre 2, 1–2 pour Membre 3**.

---

## Répartition en 3 modules (1 propriétaire par étudiant)

### Membre 1 — Vivien : *Pipeline Anti-Leakage, AutoML v0.1 & Intégration*
**Fichiers détenus** : `filter_earthquakes.py`, `src/eda_tsunami.py`, `src/baseline_tsunami.py`, `src/random_forest_tsunami.py`, `src/svm_tsunami.py`, `src/compare_models.py`, `report/sections_member1_vivien.tex`

- [x] **Compléter AutoML v0.1 (Tsunami)** :
  - Ajouté `HistGradientBoostingClassifier` (tuné via GridSearchCV) dans `src/compare_models.py`.
  - Créé `src/compare_models.py` qui compare tous les modèles v0.1 sur le même split temporel et génère dans `report/figures/` :
    - Courbes **Precision-Recall (PR)** et **ROC** comparatives (`v01_pr_roc_curves.png`).
    - **Courbe de calibration** (`v01_calibration_curve.png`).
    - Tableau récapitulatif `report/v01_model_comparison.csv` avec **intervalles de confiance à 95 %** (bootstrap sur le test `>= 2012`).
- [ ] **Git & Reproductibilité** :
  - Fusionner les branches (`vivien/tsunami-baseline-rf` et les branches des coéquipiers) proprement sur `main` *(dès que Membres 2 & 3 poussent leurs modules)*.
  - [x] `requirements.txt` à jour avec versions figées.
- [x] **Gouvernance IA (`ai_governance/`)** :
  - Rédigé **2 entrées** dans `PROMPT_LOG.md` (frontière anti-leakage + split temporel/tests statistiques ; feature engineering + AutoML v0.1 + IC 95 % bootstrap).
  - Rédigé **2 erreurs corrigées** dans `AI_AUDIT.md` (colinéarité `1.5 * Mag` & `Longitude` ±180° + `is_ocean` ; seuil `0.5` + `SVC(probability=True)` déprécié + `requirements.txt`).
  - Mis à jour `CONTRIBUTIONS.md` pour un groupe de 3.
- [x] **Rapport (EN / LaTeX)** : rédigé les sections *Dataset & EDA*, *Preprocessing & Leakage Guardrails*, *Baseline & AutoML v0.1 Results* dans `report/sections_member1_vivien.tex`.

---

### Membre 2 — [Prénom 2] : *Step 3 — Ensemble Learning, Modèle Hors-Cours & Interprétabilité*
**Fichiers détenus** : `src/ensemble_tsunami.py`, `src/advanced_tsunami.py`, `src/explainability_tsunami.py` (à créer)

- [ ] **Ensemble Learning (Step 3)** — `src/ensemble_tsunami.py` :
  - Combiner les meilleurs modèles v0.1 (`LogisticRegression` + `RandomForest` + `SVM` + `GradientBoosting`) via **Soft Voting** et **StackingClassifier**.
  - Appliquer la calibration (`CalibratedClassifierCV`) et optimiser le seuil F2 uniquement sur la CV du train.
- [ ] **Algorithme hors-cours + Article scientifique (Step 3 obligatoire)** — `src/advanced_tsunami.py` :
  - Choisir et implémenter **1 modèle hors-cours** appuyé sur un article (Google Scholar), au choix :
    - *Option 1 (recommandée)* : **XGBoost / LightGBM avec Focal Loss** (Lin et al., ICCV 2017, *Focal Loss for Dense Object Detection*) — très justifié pour le déséquilibre 75/25 et le coût des Faux Négatifs.
    - *Option 2* : **TabNet** (Arik & Pfister, AAAI 2021) ou **MLP PyTorch avec encodage sphérique**.
  - Comparer rigoureusement ses scores (CV + Test `>= 2012` + IC 95 %) à la baseline et à la v0.1.
- [ ] **Interprétabilité & Analyse des échecs** — `src/explainability_tsunami.py` :
  - Calculer les **SHAP values** (summary plot + force/waterfall plot sauvegardés dans `report/figures/`).
  - Lister et analyser physiquement les **Faux Négatifs** (les 3–4 tsunamis ratés sur `>= 2012` : lieu, magnitude, profondeur, pourquoi le modèle les a manqués).
- [ ] **Gouvernance IA (`ai_governance/`)** :
  - Rédiger **1 à 2 entrées** dans `PROMPT_LOG.md` (modèle hors-cours / Focal Loss / SHAP).
  - Rédiger **1 à 2 erreurs corrigées** dans `AI_AUDIT.md` (ex. leakage lors du tuning du Stacking, ou mauvaise interprétation SHAP / hyperparamètres).
- [ ] **Rapport (EN / LaTeX)** : rédiger les sections *Ensemble Learning*, *Out-of-Course Model & Scientific Reference*, *Explainability (SHAP) & Error Analysis*.

---

### Membre 3 — [Prénom 3] : *Volet 2 (`MMI Int`) / Robustesse Spatiale, Rapport LaTeX & Audit Final*
**Fichiers détenus** : `src/mmi_regression.py` (et/ou `src/spatial_validation.py`), `report/Report_Group_XX.tex` & `.pdf`, `ai_governance/CONTRIBUTIONS.md`

- [ ] **Volet 2 — Prédiction de l'intensité ressentie (`MMI Int`)** — `src/mmi_regression.py` :
  - Filtrer les 822 séismes avec `MMI Int` renseigné et appliquer le même split temporel (`< 2012` vs `>= 2012`) et les mêmes features immédiates (sans leakage).
  - Implémenter : `DummyRegressor`, `Ridge` (baseline), `RandomForestRegressor`, `GradientBoostingRegressor`.
  - Évaluer avec **RMSE, MAE, $R^2$** + **analyse des résidus** (histogramme + résidus vs prédictions sauvegardés dans `report/figures/`).
  - *(Option bonus si temps)* : ajouter une **validation spatiale (`GroupKFold` par cluster géographique)** sur `Tsu` pour tester le *covariate shift* géographique (question classique en soutenance !).
- [ ] **Gouvernance IA (`ai_governance/`)** :
  - Mettre à jour `CONTRIBUTIONS.md` avec vos **3 vrais noms** et la table exacte de propriété des fichiers.
  - Rédiger **1 à 2 entrées** dans `PROMPT_LOG.md` (régression `MMI Int` + diagnostics de résidus).
  - Rédiger **1 à 2 erreurs corrigées** dans `AI_AUDIT.md` (ex. garder `Deaths`/`Damage` en feature pour `MMI Int` = leakage, ou oublier la vérification de normalité/homoscédasticité des résidus).
- [ ] **Rapport scientifique en anglais (LaTeX)** — `report/Report_Group_XX.pdf` :
  - Monter le template LaTeX (+1 à +2 pts bonus) et intégrer les sections de chacun.
  - Rédiger : *Business Case & Scope*, *Problem Formalization*, *Volet 2 (`MMI Int`) / Spatial Robustness*, *Discussion, Limitations & Conclusion*, *References*.

---

## Checklist finale avant rendu Moodle (tous ensemble)

- [ ] **Zéro data leakage** vérifié sur 100 % des scripts (tout scaler/imputer/SMOTE/seuil fitté uniquement sur le train/fold).
- [ ] **Reproductibilité** : tester tous les scripts depuis un environnement propre avec `pip install -r requirements.txt` (chemins relatifs uniquement, seeds fixes `RANDOM_STATE = 42`).
- [ ] **`ai_governance/` complet** :
  - `CONTRIBUTIONS.md` rempli (3 membres, 3 modules clairs).
  - `PROMPT_LOG.md` : **4 à 6 prompts** (au moins 1 par étudiant).
  - `AI_AUDIT.md` : **≥ 4 erreurs substantielles corrigées** (au moins 1 par étudiant).
- [ ] **Rapport PDF en anglais** : `report/Report_Group_XX.pdf` relu (pas de français, graphiques lisibles, unités/axes vérifiés, intervalles de confiance présents).
- [ ] **Archive Moodle conforme** (`Group_XX_DS_Project.zip`) :
  ```text
  Group_XX_DS_Project.zip
  ├── requirements.txt
  ├── notebooks/ (ou src/)
  ├── report/
  │   └── Report_Group_XX.pdf
  └── ai_governance/
      ├── CONTRIBUTIONS.md
      ├── PROMPT_LOG.md
      └── AI_AUDIT.md
  ```
- [ ] **Soutenance individuelle (3 min / étudiant)** : chacun sait expliquer chaque fonction, hyperparamètre et choix statistique de son module + répondre aux questions « What-If » (covariate shift, outliers, arbitrage précision/rappel, p-value, CV leakage).
