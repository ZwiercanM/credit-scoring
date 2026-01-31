import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import precision_recall_curve, classification_report, roc_curve
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("CREDIT SCORING - ULEPSZONA WERSJA")
print("="*60)

# ============================================================================
# 1. WCZYTANIE DANYCH Z OBSŁUGĄ BŁĘDÓW
# ============================================================================
try:
    train_df = pd.read_csv('cs-training.csv').drop('Unnamed: 0', axis=1)
    print(f"✓ Wczytano dane treningowe: {train_df.shape[0]} wierszy, {train_df.shape[1]} kolumn")
except FileNotFoundError:
    print("❌ BŁĄD: Nie znaleziono pliku 'cs-training.csv'")
    exit()
except Exception as e:
    print(f"❌ BŁĄD podczas wczytywania danych: {e}")
    exit()

# ============================================================================
# 2. ANALIZA WSTĘPNA
# ============================================================================
print("\n" + "="*60)
print("ANALIZA WSTĘPNA")
print("="*60)

print("\nRozkład klasy docelowej:")
class_dist = train_df['SeriousDlqin2yrs'].value_counts()
print(class_dist)
print(f"\nProcent defaultów: {train_df['SeriousDlqin2yrs'].mean()*100:.2f}%")

print("\nBraki przed czyszczeniem:")
missing = train_df.isnull().sum()
print(missing[missing > 0])

# ============================================================================
# 3. CZYSZCZENIE DANYCH
# ============================================================================
print("\n" + "="*60)
print("CZYSZCZENIE DANYCH")
print("="*60)

# Uzupełnianie braków
train_df['MonthlyIncome'] = train_df['MonthlyIncome'].fillna(train_df['MonthlyIncome'].median())
train_df['NumberOfDependents'] = train_df['NumberOfDependents'].fillna(0)

# Obsługa błędów w kolumnach z opóźnieniami (96, 98 to błędy systemowe)
cols_to_fix = [
    'NumberOfTime30-59DaysPastDueNotWorse',
    'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfTimes90DaysLate'
]

for col in cols_to_fix:
    median_val = train_df[col].median()
    outliers_count = (train_df[col] > 90).sum()
    if outliers_count > 0:
        print(f"  Naprawiono {outliers_count} outlierów w '{col}'")
        train_df.loc[train_df[col] > 90, col] = median_val

# Zamiana nieskończoności na NaN i uzupełnienie medianą
train_df.replace([np.inf, -np.inf], np.nan, inplace=True)
train_df.fillna(train_df.median(), inplace=True)

# Finalna weryfikacja
if train_df.isnull().values.any():
    print("⚠ Wykryto pozostałe braki - uzupełniam zerami")
    train_df = train_df.fillna(0)
else:
    print("✓ Dane czyste - brak braków i nieskończoności")

# ============================================================================
# 4. ANALIZA KORELACJI
# ============================================================================
print("\n" + "="*60)
print("ANALIZA KORELACJI")
print("="*60)

corr_matrix = train_df.corr()

# Korelacja z zmienną docelową
target_corr = corr_matrix['SeriousDlqin2yrs'].sort_values(ascending=False)
print("\nNajsilniejsze korelacje z defaultem:")
print(target_corr[1:6])  # Top 5 (pomijamy samą zmienną docelową)

# Heatmapa
plt.figure(figsize=(14, 10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', 
            linewidths=0.5, cbar_kws={'shrink': 0.8})
plt.title('Mapa korelacji cech w ryzyku kredytowym', fontsize=16, pad=20)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Zapisano mapę korelacji: correlation_heatmap.png")
plt.show()

# ============================================================================
# 5. PRZYGOTOWANIE DANYCH DO MODELOWANIA
# ============================================================================
print("\n" + "="*60)
print("PRZYGOTOWANIE DANYCH")
print("="*60)

# Podział na X i y
X = train_df.drop('SeriousDlqin2yrs', axis=1)
y = train_df['SeriousDlqin2yrs']

# Skalowanie
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Podział na zbiór treningowy i testowy
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Zbiór treningowy: {X_train.shape[0]} próbek")
print(f"✓ Zbiór testowy: {X_test.shape[0]} próbek")

# ============================================================================
# 6. MODEL 1: REGRESJA LOGISTYCZNA Z CLASS WEIGHT
# ============================================================================
print("\n" + "="*60)
print("MODEL 1: REGRESJA LOGISTYCZNA")
print("="*60)

model_log = LogisticRegression(
    max_iter=500, 
    solver='lbfgs',
    class_weight='balanced',  # Obsługa niezbalansowanych klas
    random_state=42
)

# Cross-validation
cv_scores_log = cross_val_score(model_log, X_scaled, y, cv=5, scoring='roc_auc', n_jobs=-1)
print(f"Cross-validation AUC: {cv_scores_log.mean():.4f} (+/- {cv_scores_log.std():.4f})")

# Trening na pełnym zbiorze treningowym
model_log.fit(X_train, y_train)

# Predykcje
proby_log = model_log.predict_proba(X_test)[:, 1]
auc_log = roc_auc_score(y_test, proby_log)
gini_log = 2 * auc_log - 1

print(f"\nWyniki na zbiorze testowym:")
print(f"  AUC: {auc_log:.4f}")
print(f"  Gini: {gini_log:.4f}")

# ============================================================================
# 7. MODEL 2: XGBOOST Z SCALE_POS_WEIGHT
# ============================================================================
print("\n" + "="*60)
print("MODEL 2: XGBOOST")
print("="*60)

# Obliczenie scale_pos_weight dla niezbalansowanych klas
scale_pos = (y == 0).sum() / (y == 1).sum()
print(f"Scale pos weight: {scale_pos:.2f}")

model_xgb = xgb.XGBClassifier(
    n_estimators=200,  # Zwiększone z 100
    max_depth=5,
    learning_rate=0.05,  # Zmniejszone dla lepszej generalizacji
    scale_pos_weight=scale_pos,  # Obsługa niezbalansowanych klas
    random_state=42,
    eval_metric='logloss',
    subsample=0.8,
    colsample_bytree=0.8
)

# Cross-validation
cv_scores_xgb = cross_val_score(model_xgb, X_scaled, y, cv=5, scoring='roc_auc', n_jobs=-1)
print(f"Cross-validation AUC: {cv_scores_xgb.mean():.4f} (+/- {cv_scores_xgb.std():.4f})")

# Trening
model_xgb.fit(X_train, y_train)

# Predykcje
proby_xgb = model_xgb.predict_proba(X_test)[:, 1]
auc_xgb = roc_auc_score(y_test, proby_xgb)
gini_xgb = 2 * auc_xgb - 1

print(f"\nWyniki na zbiorze testowym:")
print(f"  AUC: {auc_xgb:.4f}")
print(f"  Gini: {gini_xgb:.4f}")

# ============================================================================
# 8. FEATURE IMPORTANCE
# ============================================================================
print("\n" + "="*60)
print("ANALIZA WAŻNOŚCI CECH")
print("="*60)

# Pobierz ważność cech
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model_xgb.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 najważniejszych cech:")
print(feature_importance.head(10).to_string(index=False))

# Wykres
plt.figure(figsize=(10, 8))
xgb.plot_importance(model_xgb, max_num_features=10, height=0.8)
plt.title('Top 10 najważniejszych cech (XGBoost)', fontsize=14, pad=20)
plt.xlabel('F Score', fontsize=12)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Zapisano wykres: feature_importance.png")
plt.show()

# ============================================================================
# 9. OPTYMALIZACJA PROGU KLASYFIKACJI
# ============================================================================
print("\n" + "="*60)
print("OPTYMALIZACJA PROGU KLASYFIKACJI")
print("="*60)

# Oblicz precision, recall dla różnych progów
precision, recall, thresholds = precision_recall_curve(y_test, proby_xgb)

# Znajdź próg maksymalizujący F1
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

print(f"Optymalny próg (max F1): {optimal_threshold:.3f}")

# Porównanie różnych progów
thresholds_to_test = [0.3, 0.5, optimal_threshold, 0.7]
print("\nPorównanie różnych progów:")
print(f"{'Próg':<10} {'Precision':<12} {'Recall':<10} {'F1':<10}")
print("-" * 45)

for thresh in thresholds_to_test:
    y_pred_thresh = (proby_xgb >= thresh).astype(int)
    cm = confusion_matrix(y_test, y_pred_thresh)
    
    # Oblicz metryki
    tn, fp, fn, tp = cm.ravel()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
    
    print(f"{thresh:<10.3f} {prec:<12.3f} {rec:<10.3f} {f1:<10.3f}")

# ============================================================================
# 10. MACIERZ POMYŁEK DLA OPTYMALNEGO PROGU
# ============================================================================
print("\n" + "="*60)
print("MACIERZ POMYŁEK")
print("="*60)

y_pred_optimal = (proby_xgb >= optimal_threshold).astype(int)
cm = confusion_matrix(y_test, y_pred_optimal)

plt.figure(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Spłaci (0)', 'Default (1)'])
disp.plot(cmap='Blues', values_format='d')
plt.title(f'Macierz pomyłek - XGBoost (próg={optimal_threshold:.3f})', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Zapisano wykres: confusion_matrix.png")
plt.show()

# Raport klasyfikacji
print("\nRaport klasyfikacji (próg optymalny):")
print(classification_report(y_test, y_pred_optimal, target_names=['Spłaci', 'Default']))

# ============================================================================
# 11. KRZYWA ROC
# ============================================================================
print("\n" + "="*60)
print("KRZYWA ROC")
print("="*60)

fpr_log, tpr_log, _ = roc_curve(y_test, proby_log)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, proby_xgb)

plt.figure(figsize=(10, 8))
plt.plot(fpr_log, tpr_log, label=f'Logistic Regression (AUC = {auc_log:.4f})', linewidth=2)
plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {auc_xgb:.4f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5000)', linewidth=1)
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('Krzywa ROC - Porównanie modeli', fontsize=14, pad=20)
plt.legend(loc='lower right', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
print("✓ Zapisano wykres: roc_curve.png")
plt.show()

# ============================================================================
# 12. PORÓWNANIE MODELI
# ============================================================================
print("\n" + "="*60)
print("PODSUMOWANIE PORÓWNANIA MODELI")
print("="*60)

comparison = pd.DataFrame({
    'Model': ['Logistic Regression', 'XGBoost'],
    'CV AUC (mean)': [cv_scores_log.mean(), cv_scores_xgb.mean()],
    'CV AUC (std)': [cv_scores_log.std(), cv_scores_xgb.std()],
    'Test AUC': [auc_log, auc_xgb],
    'Test Gini': [gini_log, gini_xgb]
})

print("\n" + comparison.to_string(index=False))

best_model_name = 'XGBoost' if auc_xgb > auc_log else 'Logistic Regression'
print(f"\n🏆 Najlepszy model: {best_model_name}")

# ============================================================================
# 13. PREDYKCJE NA ZBIORZE TESTOWYM KAGGLE
# ============================================================================
print("\n" + "="*60)
print("GENEROWANIE PREDYKCJI NA ZBIORZE TESTOWYM")
print("="*60)

try:
    # Wczytanie danych testowych
    test_df = pd.read_csv('cs-test.csv')
    
    # Usuń kolumny pomocnicze
    if 'Unnamed: 0' in test_df.columns:
        test_df = test_df.drop('Unnamed: 0', axis=1)
    if 'SeriousDlqin2yrs' in test_df.columns:
        test_df = test_df.drop('SeriousDlqin2yrs', axis=1)
    
    print(f"✓ Wczytano dane testowe: {test_df.shape[0]} wierszy")
    
    # KRYTYCZNE: Powtórz TE SAME kroki czyszczenia
    test_df['MonthlyIncome'] = test_df['MonthlyIncome'].fillna(train_df['MonthlyIncome'].median())
    test_df['NumberOfDependents'] = test_df['NumberOfDependents'].fillna(0)
    
    # Naprawa outlierów
    for col in cols_to_fix:
        if col in test_df.columns:
            test_df.loc[test_df[col] > 90, col] = train_df[col].median()
    
    # Obsługa nieskończoności
    test_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    test_df.fillna(train_df.median(), inplace=True)
    
    # Weryfikacja spójności kolumn
    if list(test_df.columns) != list(X.columns):
        print("⚠ UWAGA: Kolumny w zbiorze testowym różnią się od treningowego!")
        print(f"  Treningowe: {list(X.columns)}")
        print(f"  Testowe: {list(test_df.columns)}")
        # Próba dopasowania kolumn
        test_df = test_df[X.columns]
    
    # Skalowanie (TYLKO transform, NIE fit_transform!)
    X_test_final = scaler.transform(test_df)
    
    # Generowanie predykcji (używamy XGBoost jako lepszego modelu)
    predictions = model_xgb.predict_proba(X_test_final)[:, 1]
    
    # Zapisanie wyników
    output = pd.DataFrame({
        'Id': range(1, len(predictions) + 1),
        'Probability': predictions
    })
    output.to_csv('credit_scoring_predictions.csv', index=False)
    
    print(f"✓ Zapisano predykcje: credit_scoring_predictions.csv")
    print(f"  Liczba predykcji: {len(predictions)}")
    print(f"  Średnie prawdopodobieństwo defaultu: {predictions.mean():.4f}")
    print(f"  Min: {predictions.min():.4f}, Max: {predictions.max():.4f}")
    
except FileNotFoundError:
    print("⚠ Nie znaleziono pliku 'cs-test.csv' - pomijam generowanie predykcji")
except Exception as e:
    print(f"❌ Błąd podczas przetwarzania zbioru testowego: {e}")

# ============================================================================
# 14. PODSUMOWANIE
# ============================================================================
print("\n" + "="*60)
print("PODSUMOWANIE")
print("="*60)
print(f"""
✓ Wyczyszczono dane i obsłużono braki
✓ Zidentyfikowano najważniejsze cechy
✓ Wytrenowano 2 modele z cross-validation
✓ Zoptymalizowano próg klasyfikacji: {optimal_threshold:.3f}
✓ Najlepszy model: {best_model_name} (AUC = {max(auc_log, auc_xgb):.4f})

Zapisane pliki:
  - correlation_heatmap.png
  - feature_importance.png
  - confusion_matrix.png
  - roc_curve.png
  - credit_scoring_predictions.csv
""")

print("="*60)
print("ANALIZA ZAKOŃCZONA POMYŚLNIE!")
print("="*60)