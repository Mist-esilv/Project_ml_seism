# Fiche de Soutenance Orale (3 min) — Vivien Gruel (Module 1)

**Objectif** : 6 points individuels = **3 pts Code Ownership** (expliquer ton code en direct) + **3 pts Statistical Rigor** (questions « What-If »).

---

## 1. Script de ton « 3-Min Live Walkthrough » (ordre recommandé)

### 0:00 – 0:45 | Filtrage & EDA (`filter_earthquakes.py`, `src/eda_tsunami.py`)
- **Dataset** : NOAA Significant Earthquakes (`4 424` lignes non vides → filtré à **`2 344` séismes modernes 1950–2020** avec `Latitude`, `Longitude`, `Focal Depth (km)`, `Mag` complets et bornes physiques valides).
- **Cible** : `y = df["Tsu"].notna().astype(int)` → **581 tsunamis (24,8 %)** vs **1 763 sans (75,2 %)** (déséquilibre modéré 1:3).
- **Tests statistiques** : j'ai d'abord testé la normalité avec **Shapiro-Wilk** → rejetée ($p < 10^{-7}$ pour `Mag`, $p < 10^{-36}$ pour `Depth`) → donc fallback non-paramétrique **Mann-Whitney U** (`Mag` médiane `7.1` vs `5.8`, $p=2.25\times 10^{-128}$ ; `Depth` `28` vs `18` km, $p=1.59\times 10^{-11}$) et **$\chi^2$** pour `is_ocean` (`56.8%` en mer vs `8.3%` sur terre, $\chi^2=661.15$).

### 0:45 – 1:45 | Anti-Leakage & Feature Engineering (`src/baseline_tsunami.py`)
- **Frontière anti-leakage** : uniquement 4 variables immédiates connues en 1–2 min (`Latitude`, `Longitude`, `Focal Depth (km)`, `Mag`). **Exclusion stricte** de toutes les colonnes post-événement (`MMI Int`, `Deaths`, `Injuries`, `Damage*`, `Houses*`).
- **Feature Engineering (`add_geophysical_features`)** :
  - Coordonnées sphériques 3D `(geo_x, geo_y, geo_z)` **en supprimant `Latitude`/`Longitude` brutes** (corrige la discontinuité ±180° dans le Pacifique + la colinéarité — *Flaw 1 de `AI_AUDIT.md`*).
  - `is_ocean` via `global_land_mask` (2ᵉ variable la plus importante dans le RF : `18.9%`).
  - `log_depth = log1p(Depth)` et `mag_depth_ratio = Mag / (1 + log_depth)`.
- **Pipeline anti-leakage** : `FunctionTransformer → SimpleImputer(median) → StandardScaler → model`, fitté **uniquement dans chaque fold** de la `StratifiedKFold(5, random_state=42)` sur `X_train`.
- **Split temporel (`SPLIT_YEAR = 2012`)** : Train `1950–2011` (`1 903` lignes, `25.4%` Tsu) / Test `2012–2020` (`441` lignes, `22.2%` Tsu).

### 1:45 – 3:00 | AutoML v0.1, Seuil F2 & IC Bootstrap (`src/compare_models.py`)
- **Métriques** : **PR-AUC** (métrique principale sur classe déséquilibrée), **F2-score** (pèse 2× plus le Recall que la Précision car un tsunami manqué = coût critique), **Brier score** (calibration).
- **Optimisation du seuil (`optimize_threshold_cv`)** : seuil choisi **uniquement sur les probabilités out-of-fold (`cross_val_predict`) du train** — jamais sur le test (*Flaw 2 de `AI_AUDIT.md`*).
- **Résultats v0.1 (Test ≥ 2012, IC 95 % bootstrap sur 1 000 tirages)** :
  - `Dummy` : PR-AUC `0.222`
  - `LogisticRegression` : CV `0.715`, Test PR-AUC `0.893 [0.841, 0.936]`, Recall `95.9%` (4 FN), Brier `0.092`
  - `SVM RBF (CalibratedClassifierCV sigmoid)` : CV `0.750`, Test PR-AUC `0.858`, Recall `95.9%` (4 FN), Brier `0.078`
  - `RandomForest (tuned, max_depth=10)` : CV `0.789`, Test PR-AUC `0.879`, **Recall `96.9%` (3 FN / 98)**, **Brier `0.077`**
  - `HistGradientBoosting (tuned, max_depth=3)` : **meilleur CV PR-AUC `0.797 ± 0.028`**, Test PR-AUC `0.881`
- **Transition vers Benoît (Step 3)** : les IC 95 % se chevauchent sur le test et le RF overfitte (`train 0.995` vs `CV 0.783`) → d'où le passage aux ensembles calibrés (Soft Voting PR-AUC `0.913`, Brier `0.061`).

---

## 2. Top 8 Questions « What-If » (Rigueur Statistique — 3 pts)

1. **« Que se passe-t-il si on fit `StandardScaler` ou `SimpleImputer` avant le `train_test_split` ? »**
   - *Réponse* : **Data leakage** — la moyenne/écart-type (ou médiane) du test contamine le train, ce qui gonfle artificiellement les métriques de validation et ne reflète pas la production. Ici tout est encapsulé dans un `Pipeline` scikit-learn fitté fold par fold.

2. **« Pourquoi utiliser PR-AUC et F2 plutôt que l'Accuracy ou ROC-AUC ? »**
   - *Réponse* : Avec 75,2 % de non-tsunamis, un `DummyClassifier` obtient déjà **75,2 % d'Accuracy** en ratant 100 % des tsunamis ! **PR-AUC** se focalise sur la classe minoritaire positive, et **F2** pénalise 2× plus les Faux Négatifs (tsunamis manqués) que les Faux Positifs (fausses alertes).

3. **« Pourquoi un split temporel (`< 2012` vs `>= 2012`) au lieu d'un `train_test_split` aléatoire ? »**
   - *Réponse* : Un split aléatoire mélange des séismes (et répliques) de la même époque entre train et test (**leakage temporel**). Le split chronologique simule le déploiement réel (prédire le futur à partir du passé) et révèle le *covariate shift* (instruments modernes plus précis après 2012, d'où une PR-AUC test supérieure à la CV 1950–2011).

4. **« Pourquoi remplacer `Latitude`/`Longitude` par `(geo_x, geo_y, geo_z)` et supprimer les colonnes brutes ? »**
   - *Réponse* : Dans le Pacifique, `-179°` et `+179°` sont côte à côte mais séparés de `358°` en valeur brute (ce qui fausse les distances du SVM RBF). Les coordonnées 3D sur la sphère unité préservent la vraie géométrie, et supprimer les brutes évite la colinéarité pour la régression logistique.

5. **« Que se passe-t-il si un outlier extrême arrive en production (ex. profondeur = 700 km ou magnitude = 9.5) ? »**
   - *Réponse* : Pour la Régression Logistique et le SVM, un outlier sur `Depth` est compressé par `log1p(Depth)` et `StandardScaler` reste sensible à la moyenne/écart-type (un `RobustScaler` serait plus robuste si beaucoup d'outliers). Les arbres (`RF`, `HGB`) sont naturellement robustes aux outliers monotones car ils coupent par seuils.

6. **« Comment interpréter la p-value de Shapiro-Wilk ($p < 10^{-7}$) et celle de Mann-Whitney ($p = 2.25 \times 10^{-128}$) ? »**
   - *Réponse* : Shapiro-Wilk teste $H_0$: « la distribution est normale ». $p < 0.05$ rejette $H_0$, donc un t-test paramétrique n'est pas valide → on passe au test non-paramétrique de Mann-Whitney U, dont $p \ll 0.001$ indique que la différence de distribution de `Mag` entre `Tsu=0` et `Tsu=1` est extrêmement peu probable sous $H_0$ (égalité des distributions).

7. **« Pourquoi avoir remplacé `SVC(probability=True)` par `CalibratedClassifierCV(..., method="sigmoid", ensemble=False)` ? »**
   - *Réponse* : `probability=True` est déprécié dans scikit-learn 1.9. `CalibratedClassifierCV` avec scaling sigmoïde (Platt) calibre explicitement les scores de marge du SVM en probabilités fiables (Brier `0.078`), et `sigmoid` est préféré à `isotonic` car ~1 500 points par fold est trop petit pour une calibration isotonique non-paramétrique (risque d'overfitting).

8. **« Que se passe-t-il si on baisse le seuil de décision de `0.23` à `0.10` sur le Random Forest ? »**
   - *Réponse* : Arbitrage Précision/Rappel : le **Recall augmente** (encore moins de Faux Négatifs / tsunamis ratés), mais la **Précision chute** (beaucoup plus de fausses alertes → effet « cri au loup »). En production, le seuil doit être fixé par le centre d'alerte selon son ratio coût FN / coût FP.
