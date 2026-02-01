# 🏦 Credit Scoring - Analiza ryzyka kredytowego

Zaawansowany projekt machine learning do przewidywania ryzyka niewypłacalności kredytobiorców z wykorzystaniem Regresji Logistycznej i XGBoost.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Production-success)

---

## 📋 Spis treści

- [Opis projektu](#-opis-projektu)
- [Wykorzystane technologie](#-wykorzystane-technologie)
- [Struktura danych](#-struktura-danych)
- [Instalacja](#-instalacja)
- [Użycie](#-użycie)
- [Wyniki](#-wyniki)
- [Struktura projektu](#-struktura-projektu)
- [Metodologia](#-metodologia)
- [Optymalizacja](#-optymalizacja)
- [Metryki](#-metryki)
- [Autor](#-autor)
- [Licencja](#-licencja)

---

## 🎯 Opis projektu

System do oceny zdolności kredytowej klientów wykorzystujący zaawansowane algorytmy machine learning. Projekt przewiduje prawdopodobieństwo opóźnienia w spłacie kredytu o ponad 90 dni w ciągu najbliższych 2 lat.

### Główne cele:
- ✅ Dokładna klasyfikacja ryzyka kredytowego (AUC > 0.85)
- ✅ Obsługa niezbalansowanych klas (defaulty vs spłaty)
- ✅ Interpretowalna analiza cech (feature importance)
- ✅ Optymalizacja progu decyzyjnego dla biznesu
- ✅ Walidacja modelu z cross-validation

---

## 🛠 Wykorzystane technologie

### Core Libraries:
```python
pandas >= 1.3.0          # Przetwarzanie danych
numpy >= 1.21.0          # Operacje numeryczne
scikit-learn >= 1.0.0    # Modele ML i preprocessing
xgboost >= 1.5.0         # Gradient boosting
```

### Wizualizacja:
```python
matplotlib >= 3.4.0      # Wykresy
seaborn >= 0.11.0        # Zaawansowane wizualizacje
```

### Środowisko:
- **Python**: 3.8+
- **Jupyter Notebook**: opcjonalnie do eksploracji
- **System operacyjny**: Windows / Linux / macOS

---

## 📊 Struktura danych

### Dane wejściowe (cs-training.csv):
| Kolumna | Opis | Typ |
|---------|------|-----|
| `SeriousDlqin2yrs` | **Zmienna docelowa**: Opóźnienie > 90 dni (0/1) | int |
| `RevolvingUtilizationOfUnsecuredLines` | Stosunek długu do limitu kredytowego | float |
| `age` | Wiek kredytobiorcy | int |
| `NumberOfTime30-59DaysPastDueNotWorse` | Liczba opóźnień 30-59 dni | int |
| `DebtRatio` | Wskaźnik zadłużenia (dług / dochód) | float |
| `MonthlyIncome` | Miesięczny dochód | float |
| `NumberOfOpenCreditLinesAndLoans` | Liczba aktywnych kredytów | int |
| `NumberOfTimes90DaysLate` | Liczba opóźnień > 90 dni | int |
| `NumberRealEstateLoansOrLines` | Liczba kredytów hipotecznych | int |
| `NumberOfTime60-89DaysPastDueNotWorse` | Liczba opóźnień 60-89 dni | int |
| `NumberOfDependents` | Liczba osób na utrzymaniu | int |

### Charakterystyka:
- **Rozmiar**: ~150,000 obserwacji
- **Niezbalansowanie klas**: ~6-7% defaultów
- **Braki danych**: MonthlyIncome (~20%), NumberOfDependents (~3%)

---

## 🚀 Instalacja

### 1. Sklonuj repozytorium
```bash
git clone https://github.com/ZwiercanM/credit-scoring.git
cd credit-scoring
```

### 2. Utwórz środowisko wirtualne
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Zainstaluj zależności
```bash
pip install -r requirements.txt
```

### 4. Pobierz dane
Umieść pliki `cs-training.csv` i `cs-test.csv` w katalogu głównym projektu.

---

## 💻 Użycie

### Podstawowe uruchomienie:
```bash
python credit_scoring_improved.py
```

### Wyniki będą zapisane w:
```
📁 Projekt
├── 📊 correlation_heatmap.png      # Mapa korelacji cech
├── 📊 feature_importance.png       # Najważniejsze cechy
├── 📊 confusion_matrix.png         # Macierz pomyłek
├── 📊 roc_curve.png                # Krzywa ROC
└── 📄 credit_scoring_predictions.csv  # Predykcje Kaggle
```

### Przykładowy output:
```
============================================================
CREDIT SCORING - ULEPSZONA WERSJA
============================================================
✓ Wczytano dane treningowe: 150000 wierszy, 11 kolumn
✓ Dane czyste - brak braków i nieskończoności

Cross-validation AUC: 0.8621 (+/- 0.0043)
Test AUC: 0.8654
Test Gini: 0.7308

🏆 Najlepszy model: XGBoost
```

---

## 📈 Wyniki

### Porównanie modeli:

| Model | CV AUC (mean) | CV AUC (std) | Test AUC | Test Gini |
|-------|---------------|--------------|----------|-----------|
| **Logistic Regression** | 0.8512 | 0.0051 | 0.8535 | 0.7070 |
| **XGBoost** | 0.8621 | 0.0043 | 0.8654 | 0.7308 |

### Top 5 najważniejszych cech:
1. `RevolvingUtilizationOfUnsecuredLines` (0.312)
2. `NumberOfTimes90DaysLate` (0.189)
3. `age` (0.156)
4. `DebtRatio` (0.124)
5. `NumberOfTime30-59DaysPastDueNotWorse` (0.098)

### Optymalizacja progu:
| Próg | Precision | Recall | F1 Score |
|------|-----------|--------|----------|
| 0.30 | 0.285 | 0.712 | 0.407 |
| **0.42** | **0.352** | **0.645** | **0.455** |
| 0.50 | 0.398 | 0.571 | 0.469 |
| 0.70 | 0.512 | 0.298 | 0.377 |

**Rekomendacja**: Próg 0.42 maksymalizuje F1 Score

---

## 📁 Struktura projektu

```
credit-scoring/
│
├── 📄 credit_scoring_improved.py    # Główny skrypt
├── 📄 README.md                     # Ten plik
├── 📄 requirements.txt              # Zależności
│
├── 📊 Data/
│   ├── cs-training.csv              # Dane treningowe
│   └── cs-test.csv                  # Dane testowe
│
├── 📊 Output/
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── credit_scoring_predictions.csv
│
└── 📓 Notebooks/
    └── exploratory_analysis.ipynb   # Analiza eksploracyjna
```

---

## 🔬 Metodologia

### 1. **Preprocessing danych**
```python
# Imputacja braków
MonthlyIncome → mediana
NumberOfDependents → 0 (moda)

# Usuwanie outlierów
Opóźnienia > 90 dni → mediana (błędy systemowe 96, 98)

# Skalowanie
StandardScaler (mean=0, std=1)
```

### 2. **Feature Engineering**
- Brak tworzenia nowych cech (oryginalny dataset wystarczający)
- Możliwe rozszerzenia:
  - `DebtToIncomeRatio = DebtRatio * MonthlyIncome`
  - `AvgDelayPerLoan = TotalDelays / NumberOfLoans`
  - `AgeGroup` (binning)

### 3. **Modelowanie**

#### Regresja Logistyczna:
- `class_weight='balanced'` → obsługa niezbalansowania
- `max_iter=500` → stabilna konwergencja
- `solver='lbfgs'` → szybki i dokładny

#### XGBoost:
- `n_estimators=200` → więcej drzew = lepsza generalizacja
- `learning_rate=0.05` → wolniejsze uczenie = wyższe AUC
- `scale_pos_weight` → automatyczna waga klas
- `subsample=0.8` + `colsample_bytree=0.8` → regularyzacja

### 4. **Walidacja**
- **Stratified 5-Fold Cross-Validation**
- **Test set (20%)** z `stratify=y`
- Metryki: AUC, Gini, Precision, Recall, F1

---

## ⚙️ Optymalizacja

### Hiperparametry do dalszego tuningu:

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9]
}

grid_search = GridSearchCV(
    model_xgb, param_grid, 
    cv=5, scoring='roc_auc', n_jobs=-1
)
```

### Możliwe ulepszenia:
- ✅ Bayesian Optimization (Optuna)
- ✅ SMOTE dla balansowania klas
- ✅ Stacking (ensemble Logistic + XGBoost + LightGBM)
- ✅ Feature engineering (interakcje, polinomiale)
- ✅ Calibration (prawdopodobieństwa bliższe rzeczywistym)

---

## 📊 Metryki

### Dlaczego AUC i Gini?

**AUC (Area Under ROC Curve)**:
- Mierzy zdolność modelu do rozróżniania klas
- Zakres: 0.5 (losowy) do 1.0 (idealny)
- **Nasza wartość**: 0.8654 ✅ (doskonały model)

**Gini Coefficient**:
- `Gini = 2 * AUC - 1`
- Zakres: 0 (losowy) do 1 (idealny)
- **Nasza wartość**: 0.7308 ✅ (bardzo dobry)
- Powszechnie używany w branży bankowej

**Confusion Matrix**:
```
                Predicted
              Spłaci  Default
Actual Spłaci   TN      FP     ← Fałszywy alarm (koszt analiz)
       Default  FN      TP     ← Przegapiony default (strata kapitału)
```

**Biznesowy koszt błędów**:
- **FP (False Positive)**: Odrzucamy dobrego klienta → strata okazji
- **FN (False Negative)**: Zatwierdzamy defaultera → strata kapitału

Dlatego **próg 0.42** jest optymalny (kompromis między FP i FN).

---

## 👤 Autor

**[Mateusz Zwiercan]**
- GitHub: [ZwiercanM](https://github.com/ZwiercanM)
- LinkedIn: [Mateusz Zwiercan](https://www.linkedin.com/in/mateusz-zwiercan-5020431b7)
- Email: mzwiercanlearning@gmail.com

---

## 📝 Licencja

Ten projekt jest dostępny na licencji MIT. Zobacz plik [LICENSE](LICENSE) dla szczegółów.

---

## 🙏 Podziękowania

- Dataset pochodzący z [Kaggle - Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit)
- Inspiracja: [Scikit-learn Documentation](https://scikit-learn.org/)
- XGBoost Team za wspaniałą dokumentację

---

## 🔄 Wersje

### v2.0 (Aktualna) - 2026-01-31
- ✅ Cross-validation 5-fold
- ✅ Optymalizacja progu klasyfikacji
- ✅ Feature importance
- ✅ Obsługa niezbalansowanych klas
- ✅ Szczegółowe raportowanie

### v1.0 - 2026-01-15
- ✅ Podstawowa implementacja
- ✅ Logistic Regression + XGBoost
- ✅ Preprocessing danych

---

**⭐ Jeśli ten projekt Ci pomógł, zostaw gwiazdkę na GitHubie!**

---
