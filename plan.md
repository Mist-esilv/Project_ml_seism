# Plan d'action — Projet Machine Learning ESILV (Groupe de 3 : Studer / Gruel / Payet)

**Statut global** : Modules 1, 2 et 3 terminés, fusionnés sur `main`, gouvernance IA unifiée, rapport LaTeX unifié prêt !

## Répartition & Avancement des 3 modules

### Membre 1 — Vivien Gruel : *Pipeline Anti-Leakage, AutoML v0.1 & Intégration*
- [x] Données filtrées (`filter_earthquakes.py`, `read_earthquakes.py`)
- [x] EDA & tests statistiques (`src/eda_tsunami.py` + 3 figures)
- [x] Pipeline anti-leakage + split temporel + seuil F2 sur CV (`src/baseline_tsunami.py`)
- [x] Modèles v0.1 (`src/random_forest_tsunami.py`, `src/svm_tsunami.py`, `src/compare_models.py` avec `HistGradientBoosting` + IC 95 % bootstrap + courbes PR/ROC/calibration)
- [x] Gouvernance IA (`ai_governance/` : 2 prompts + 2 flaws) & sections LaTeX (`report/sections/member1_vivien.tex`)
- [x] Fusion sur `main`, nettoyage des doublons/fichiers parasites et `requirements.txt` figé

### Membre 2 — Benoît Payet : *Step 3 — Ensemble Learning, Modèle Hors-Cours & Interprétabilité*
- [x] Protocole commun Step 3 (`src/step3_utils.py`, diagnostic d'overfitting Train vs CV, bootstrap apparié)
- [x] Ensemble learning (`src/ensemble_tsunami.py` : Soft Voting, Soft Voting calibré PR-AUC 0.913 / Brier 0.061, Stacking)
- [x] Modèle hors-cours + ablation (`src/advanced_tsunami.py` : Focal-Loss XGBoost vs $\gamma=0$ + gradient/Hessian vérifiés)
- [x] Interprétabilité & analyse des Faux Négatifs (`src/explainability_tsunami.py` : TreeSHAP + 6 figures)
- [x] Gouvernance IA (`ai_governance/` : Entry 3 + Flaws 3–4) & sections LaTeX (`report/sections/step3_member2.tex`)

### Membre 3 — Maximilien Studer : *Volet 2 (`MMI Int`), Robustesse Spatiale & Rapport Final*
- [x] Régression `MMI Int` + diagnostics résidus (Shapiro-Wilk + Spearman) + validation spatiale `GroupKFold` (`src/mmi_regression.py` + 4 figures `residuals_*.png`)
- [x] Gouvernance IA (`ai_governance/` : Entries 4–5 + Flaws 5–6 + `CONTRIBUTIONS.md` à 3 membres)
- [x] Rapport LaTeX unifié en anglais (`report/Report_Group_Studer_Gruel_Payet.tex` + `report/references.bib`)

## Checklist finale avant dépôt Moodle
- [x] Zéro data leakage vérifié sur tous les scripts `src/`
- [x] `ai_governance/` complet (3 membres, 5 prompts, 6 flaws)
- [ ] Compiler `report/Report_Group_Studer_Gruel_Payet.tex` en PDF (ex. sur Overleaf → `report/Report_Group_Studer_Gruel_Payet.pdf`) et l'ajouter dans le `.zip`
- [x] Archive Moodle générée (`Group_Studer_Gruel_Payet_DS_Project.zip`)
- [ ] Préparer la soutenance orale individuelle (3 min / étudiant)
