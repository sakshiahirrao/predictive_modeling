# ============================================================
# PROJECT 2: Predictive Modeling Using Machine Learning
# Dataset: social_media_cleaned.csv (output from Project 1)
# Target:  engagement_rate_capped (regression)
#          high_engagement flag   (classification)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix, roc_curve, auc
)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.dpi'] = 120


# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_csv('social_media_cleaned.csv')
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())


# ============================================================
# 2. PREPARE FEATURES
# ============================================================

# Drop columns not useful for modeling
drop_cols = [
    'post_id',           # identifier
    'likes',             # raw version — using likes_capped
    'engagement_rate',   # raw version — using engagement_rate_capped
    'hashtag_count',     # raw version — using hashtag_count_capped
    'watch_time_sec',    # 65% missing for non-video posts
    'impressions',       # leaky — derived from followers
    'total_interactions',# derived from likes+comments+shares (leaky)
    'reach_rate',        # derived from impressions (leaky)
]
df.drop(columns=drop_cols, inplace=True)

# ── Encode categoricals ──────────────────────────────────────
cat_cols = ['platform', 'content_type', 'niche', 'post_day', 'time_of_day', 'follower_tier']
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Encode target for classification: top 40% engagement = "high"
threshold = df['engagement_rate_capped'].quantile(0.60)
df['high_engagement'] = (df['engagement_rate_capped'] >= threshold).astype(int)
print(f"\nHigh engagement threshold: {threshold:.2f}%")
print(f"Class balance:\n{df['high_engagement'].value_counts()}")


# ============================================================
# 3. REGRESSION — predict engagement_rate_capped
# ============================================================
print("\n" + "="*52)
print("PART A — REGRESSION")
print("="*52)

REG_TARGET = 'engagement_rate_capped'
X_reg = df.drop(columns=[REG_TARGET, 'high_engagement'])
y_reg = df[REG_TARGET]

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_rs = scaler.fit_transform(X_train_r)
X_test_rs  = scaler.transform(X_test_r)

reg_models = {
    'Linear Regression':    LinearRegression(),
    'Decision Tree':        DecisionTreeRegressor(max_depth=6, random_state=42),
    'Random Forest':        RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42),
}

reg_results = {}
for name, model in reg_models.items():
    X_tr = X_train_rs if name == 'Linear Regression' else X_train_r
    X_te = X_test_rs  if name == 'Linear Regression' else X_test_r
    model.fit(X_tr, y_train_r)
    preds = model.predict(X_te)
    mae  = mean_absolute_error(y_test_r, preds)
    rmse = np.sqrt(mean_squared_error(y_test_r, preds))
    r2   = r2_score(y_test_r, preds)
    reg_results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'preds': preds}
    print(f"\n{name}:")
    print(f"  MAE  = {mae:.3f}")
    print(f"  RMSE = {rmse:.3f}")
    print(f"  R²   = {r2:.3f}")


# ============================================================
# 4. CLASSIFICATION — predict high_engagement
# ============================================================
print("\n" + "="*52)
print("PART B — CLASSIFICATION")
print("="*52)

CLF_TARGET = 'high_engagement'
X_clf = df.drop(columns=[REG_TARGET, CLF_TARGET])
y_clf = df[CLF_TARGET]

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

X_train_cs = scaler.fit_transform(X_train_c)
X_test_cs  = scaler.transform(X_test_c)

clf_models = {
    'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
}

clf_results = {}
for name, model in clf_models.items():
    X_tr = X_train_cs if name == 'Logistic Regression' else X_train_c
    X_te = X_test_cs  if name == 'Logistic Regression' else X_test_c
    model.fit(X_tr, y_train_c)
    preds = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_test_c, proba)
    roc_auc = auc(fpr, tpr)
    cv = cross_val_score(model, X_tr, y_train_c, cv=5, scoring='accuracy').mean()
    clf_results[name] = {
        'preds': preds, 'proba': proba,
        'fpr': fpr, 'tpr': tpr, 'auc': roc_auc, 'cv_acc': cv
    }
    print(f"\n{name}:")
    print(f"  CV Accuracy = {cv:.3f}")
    print(f"  AUC-ROC     = {roc_auc:.3f}")
    print(classification_report(y_test_c, preds,
          target_names=['Low Engagement', 'High Engagement']))


# ============================================================
# 5. VISUALIZATIONS
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(17, 11))
fig.suptitle('Project 2 — Model Performance Dashboard', fontsize=16, fontweight='bold', y=1.01)

# --- 5.1 Regression: actual vs predicted (best model = Random Forest) ---
ax = axes[0, 0]
rf_preds = reg_results['Random Forest']['preds']
ax.scatter(y_test_r, rf_preds, alpha=0.5, color='#378ADD', s=20)
lims = [min(y_test_r.min(), rf_preds.min()), max(y_test_r.max(), rf_preds.max())]
ax.plot(lims, lims, 'r--', linewidth=1.5, label='Perfect fit')
ax.set_title('Actual vs predicted (Random Forest Regressor)')
ax.set_xlabel('Actual engagement rate')
ax.set_ylabel('Predicted engagement rate')
ax.legend()

# --- 5.2 Regression: model comparison bar chart ---
ax = axes[0, 1]
model_names = list(reg_results.keys())
r2_scores   = [reg_results[m]['R2'] for m in model_names]
colors = ['#B5D4F4', '#378ADD', '#0C447C']
bars = ax.bar(model_names, r2_scores, color=colors)
ax.set_title('R² score by regression model')
ax.set_ylabel('R² score')
ax.set_ylim(0, 1)
ax.tick_params(axis='x', rotation=15)
for bar, val in zip(bars, r2_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', va='bottom', fontsize=11)

# --- 5.3 Feature importance (Random Forest Regressor) ---
ax = axes[0, 2]
rf_reg = reg_models['Random Forest']
importances = pd.Series(rf_reg.feature_importances_, index=X_reg.columns)
top10 = importances.sort_values(ascending=True).tail(10)
top10.plot(kind='barh', ax=ax, color='#7F77DD')
ax.set_title('Top 10 feature importances (RF Regressor)')
ax.set_xlabel('Importance')

# --- 5.4 Confusion matrix (Random Forest Classifier) ---
ax = axes[1, 0]
rf_clf = clf_models['Random Forest']
rf_preds_c = clf_results['Random Forest']['preds']
cm = confusion_matrix(y_test_c, rf_preds_c)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
ax.set_title('Confusion matrix (Random Forest Classifier)')
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')

# --- 5.5 ROC curves for all classifiers ---
ax = axes[1, 1]
colors_roc = ['#D85A30', '#378ADD', '#1D9E75']
for (name, res), color in zip(clf_results.items(), colors_roc):
    ax.plot(res['fpr'], res['tpr'], color=color,
            label=f"{name} (AUC={res['auc']:.2f})", linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
ax.set_title('ROC curves — all classifiers')
ax.set_xlabel('False positive rate')
ax.set_ylabel('True positive rate')
ax.legend(fontsize=9)

# --- 5.6 CV accuracy comparison ---
ax = axes[1, 2]
clf_names = list(clf_results.keys())
cv_accs   = [clf_results[m]['cv_acc'] for m in clf_names]
colors_cv = ['#F0997B', '#85B7EB', '#5DCAA5']
bars = ax.bar(clf_names, cv_accs, color=colors_cv)
ax.set_title('5-fold CV accuracy by classifier')
ax.set_ylabel('Accuracy')
ax.set_ylim(0, 1)
ax.tick_params(axis='x', rotation=15)
for bar, val in zip(bars, cv_accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f'{val:.3f}', ha='center', va='bottom', fontsize=11)

plt.tight_layout()
plt.savefig('social_media_model_performance.png', bbox_inches='tight', dpi=150)
plt.show()
print("\nDashboard saved: social_media_model_performance.png")


# ============================================================
# 6. SUMMARY REPORT
# ============================================================
best_reg = max(reg_results, key=lambda m: reg_results[m]['R2'])
best_clf = max(clf_results, key=lambda m: clf_results[m]['auc'])

print("\n" + "="*52)
print("MODEL SUMMARY")
print("="*52)
print("\nRegression (predicting engagement rate):")
for name in reg_results:
    r = reg_results[name]
    print(f"  {name:<22}  MAE={r['MAE']:.2f}  RMSE={r['RMSE']:.2f}  R²={r['R2']:.3f}")
print(f"  >> Best model: {best_reg}")

print("\nClassification (predicting high/low engagement):")
for name in clf_results:
    r = clf_results[name]
    print(f"  {name:<22}  CV Acc={r['cv_acc']:.3f}  AUC={r['auc']:.3f}")
print(f"  >> Best model: {best_clf}")
print("="*52)
print("\nReady for Project 3: EDA — use social_media_cleaned.csv again!")
