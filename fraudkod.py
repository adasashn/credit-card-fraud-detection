
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    classification_report
)
from sklearn.preprocessing import StandardScaler

plt.style.use("seaborn-v0_8-whitegrid")
PALETTE = {"normal": "#4C9BE8", "fraud": "#E84C4C"}
FIG_DPI  = 130

def random_oversample(X, y, random_state=42):
  
    rng = np.random.RandomState(random_state)
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()

    X_parts = []
    y_parts = []

    for cls in classes:
        idx = np.where(y == cls)[0]
        if len(idx) < max_count:
            
            extra_idx = rng.choice(idx, size=max_count - len(idx), replace=True)
            idx = np.concatenate([idx, extra_idx])
        X_parts.append(X[idx])
        y_parts.append(y[idx])

    X_res = np.vstack(X_parts)
    y_res = np.concatenate(y_parts)

    
    perm = rng.permutation(len(y_res))
    return X_res[perm], y_res[perm]


def random_undersample(X, y, random_state=42):

    rng = np.random.RandomState(random_state)
    classes, counts = np.unique(y, return_counts=True)
    min_count = counts.min()

    X_parts = []
    y_parts = []

    for cls in classes:
        idx = np.where(y == cls)[0]
        if len(idx) > min_count:
            idx = rng.choice(idx, size=min_count, replace=False)
        X_parts.append(X[idx])
        y_parts.append(y[idx])

    X_res = np.vstack(X_parts)
    y_res = np.concatenate(y_parts)

    perm = rng.permutation(len(y_res))
    return X_res[perm], y_res[perm]



print("=" * 70)
print("1. DATA LOADING & EXPLORATION")
print("=" * 70)

df = pd.read_csv("creditcard.csv")

print(f"\nDataset Shape     : {df.shape}")
print(f"Columns           : {list(df.columns)}")
print(f"\nMissing Values    : {df.isnull().sum().sum()} total")
print(f"\nData Types        :\n{df.dtypes.value_counts()}")
print(f"\nBasic Statistics (Amount & Time):")
print(df[["Time", "Amount"]].describe())

class_counts = df["Class"].value_counts()
class_pct    = df["Class"].value_counts(normalize=True) * 100
print("\nClass Distribution:")
print(f"  Normal (0) : {class_counts[0]:>7,}  ({class_pct[0]:.3f}%)")
print(f"  Fraud (1)  : {class_counts[1]:>7,}  ({class_pct[1]:.3f}%)")
print(f"\n  ⚠ Imbalance Ratio ≈ {class_counts[0]//class_counts[1]}:1")


fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Bar Chart
bars = axes[0].bar(
    ["Normal (0)", "Fraud (1)"],
    class_counts.values,
    color=[PALETTE["normal"], PALETTE["fraud"]],
    edgecolor="white",
    width=0.5
)
axes[0].set_title("Class Distribution (Raw Counts)", fontweight="bold")
axes[0].set_ylabel("Number of Transactions")
for i, v in enumerate(class_counts.values):
    axes[0].text(i, v + 500, f"{v:,}", ha="center", fontweight="bold")

# Pie Chart
axes[1].pie(
    class_counts.values,
    labels=["Normal", "Fraud"],
    autopct="%1.2f%%",
    colors=[PALETTE["normal"], PALETTE["fraud"]],
    startangle=90,
    wedgeprops={"edgecolor": "white"}
)
axes[1].set_title("Class Distribution (Percentage)", fontweight="bold")

plt.suptitle("Figure 1 – Severe Class Imbalance in Credit Card Dataset",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("fig1_class_distribution.png", dpi=FIG_DPI, bbox_inches="tight")
plt.show()
print("\n[Figure 1 saved] Class distribution visualized.")


print("\n" + "=" * 70)
print("2. PREPROCESSING")
print("=" * 70)


scaler          = StandardScaler()
df["Amount_sc"] = scaler.fit_transform(df[["Amount"]])
df["Time_sc"]   = scaler.fit_transform(df[["Time"]])
df.drop(columns=["Amount", "Time"], inplace=True)

X = df.drop("Class", axis=1)
y = df["Class"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining set : {X_train.shape[0]:,} samples "
      f"| Fraud (train): {y_train.sum():,} ({y_train.mean()*100:.3f}%)")
print(f"Test set     : {X_test.shape[0]:,} samples "
      f"| Fraud (test)  : {y_test.sum():,}  ({y_test.mean()*100:.3f}%)")

X_train_np = X_train.values
y_train_np = y_train.values
X_test_np  = X_test.values
y_test_np  = y_test.values


print("\n" + "=" * 70)
print("3. DUMMY CLASSIFIER – Accuracy is Not Enough")
print("=" * 70)

dummy_preds  = np.zeros(len(y_test_np), dtype=int)
dummy_acc    = accuracy_score(y_test_np, dummy_preds)
dummy_recall = recall_score(y_test_np, dummy_preds)
dummy_f1     = f1_score(y_test_np, dummy_preds)

print(f"\n  Dummy Classifier (Always predicts 0 = Normal):")
print(f"    Accuracy  : {dummy_acc:.4f}  ← looks great but...")
print(f"    Recall    : {dummy_recall:.4f}  ← Detects ZERO fraud!")
print(f"    F1-Score  : {dummy_f1:.4f}")
print("\n  → In Fraud Detection, a missed fraud (False Negative)")
print("    is far more costly than a false alarm (False Positive).")
print("    Therefore: Recall & F1 are the real success metrics.")


def evaluate(name, y_true, y_pred, y_prob=None):
    
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_prob) if y_prob is not None else None

    print(f"\n  ── {name} ──")
    print(f"    Accuracy       : {acc:.4f}")
    print(f"    Precision      : {prec:.4f}")
    print(f"    Recall         : {rec:.4f}   ← Primary Metric")
    print(f"    F1-Score       : {f1:.4f}")
    if auc:
        print(f"    ROC-AUC        : {auc:.4f}")
    return dict(name=name, accuracy=acc, precision=prec,
                recall=rec, f1=f1, roc_auc=auc)


def plot_confusion_matrix(y_true, y_pred, title, ax):
    
    cm = confusion_matrix(y_true, y_pred)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")

    
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}",
                    ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Fraud"], fontsize=10)
    ax.set_yticklabels(["Normal", "Fraud"], fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

print("\n" + "=" * 70)
print("5. BASE DECISION TREE – No Balancing, Default Settings")
print("=" * 70)

dt_base = DecisionTreeClassifier(random_state=42)
dt_base.fit(X_train_np, y_train_np)

y_pred_base  = dt_base.predict(X_test_np)
y_prob_base  = dt_base.predict_proba(X_test_np)[:, 1]
res_base     = evaluate("Base (No Balancing)", y_test_np, y_pred_base, y_prob_base)

print("\n  Full Classification Report:")
print(classification_report(y_test_np, y_pred_base, target_names=["Normal", "Fraud"]))


print("\n" + "=" * 70)
print("6. OVERFITTING DEMONSTRATION – max_depth Sweep")
print("=" * 70)

depths        = [2, 4, 6, 8, 10, 15, 20, None]
depth_results = []

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train_np, y_train_np)
    train_f1  = f1_score(y_train_np, clf.predict(X_train_np), zero_division=0)
    test_f1   = f1_score(y_test_np,  clf.predict(X_test_np),  zero_division=0)
    train_rec = recall_score(y_train_np, clf.predict(X_train_np), zero_division=0)
    test_rec  = recall_score(y_test_np,  clf.predict(X_test_np),  zero_division=0)
    depth_results.append(dict(depth=str(d), train_f1=train_f1,
                              test_f1=test_f1, train_rec=train_rec,
                              test_rec=test_rec))
    print(f"  max_depth={str(d):>4} | Train F1={train_f1:.4f}  Test F1={test_f1:.4f}"
          f"  | Train Rec={train_rec:.4f}  Test Rec={test_rec:.4f}")

dr = pd.DataFrame(depth_results)


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (train_col, test_col, ylabel) in zip(
    axes,
    [("train_f1", "test_f1", "F1-Score"),
     ("train_rec", "test_rec", "Recall")]
):
    ax.plot(dr["depth"], dr[train_col], "o-", color=PALETTE["normal"],
            label="Train", linewidth=2)
    ax.plot(dr["depth"], dr[test_col],  "s--", color=PALETTE["fraud"],
            label="Test",  linewidth=2)
    ax.set_xlabel("max_depth (None = Unlimited)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(f"{ylabel}: Train vs Test", fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.05)

plt.suptitle("Figure 2 – Overfitting: As depth increases, Train metrics ↑ but Test plateaus/drops",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("fig2_overfitting.png", dpi=FIG_DPI, bbox_inches="tight")
plt.show()
print("\n[Figure 2 saved] Overfitting visualized.")


print("\n" + "=" * 70)
print("7. GINI vs ENTROPY COMPARISON")
print("=" * 70)

gini_results    = []
entropy_results = []

for d in [5, 10, 15, None]:
    for criterion, store in [("gini", gini_results), ("entropy", entropy_results)]:
        clf = DecisionTreeClassifier(criterion=criterion, max_depth=d, random_state=42)
        clf.fit(X_train_np, y_train_np)
        pred = clf.predict(X_test_np)
        prob = clf.predict_proba(X_test_np)[:, 1]
        store.append({
            "max_depth" : str(d),
            "criterion" : criterion,
            "recall"    : recall_score(y_test_np, pred, zero_division=0),
            "f1"        : f1_score(y_test_np, pred, zero_division=0),
            "roc_auc"   : roc_auc_score(y_test_np, prob),
        })

cmp = pd.DataFrame(gini_results + entropy_results).sort_values("max_depth")
print("\n  Gini vs Entropy (Test Set):")
print(cmp[["max_depth", "criterion", "recall", "f1", "roc_auc"]].to_string(index=False))

# ── Figure 3 – Gini vs Entropy Grouped Bar ────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
x     = np.arange(4)  # d=5, 10, 15, None
width = 0.35

for ax, metric in zip(axes, ["recall", "f1", "roc_auc"]):
    gini_vals    = [r[metric] for r in gini_results]
    entropy_vals = [r[metric] for r in entropy_results]
    ax.bar(x - width/2, gini_vals,    width, label="Gini",    color=PALETTE["normal"])
    ax.bar(x + width/2, entropy_vals, width, label="Entropy", color=PALETTE["fraud"])
    ax.set_xticks(x)
    ax.set_xticklabels(["d=5", "d=10", "d=15", "d=None"])
    ax.set_title(f"{metric.upper().replace('_',' ')}", fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.set_xlabel("max_depth")

plt.suptitle("Figure 3 – Gini vs Entropy: Recall / F1 / ROC-AUC",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("fig3_gini_vs_entropy.png", dpi=FIG_DPI, bbox_inches="tight")
plt.show()
print("\n[Figure 3 saved] Gini vs Entropy comparison visualized.")


print("\n" + "=" * 70)
print("8. CLASS IMBALANCE SOLUTIONS")
print("=" * 70)


print("\n  [8A] Manual Random Oversampling")
X_over, y_over = random_oversample(X_train_np, y_train_np, random_state=42)
print(f"        After -> Normal: {(y_over==0).sum():,}  Fraud: {(y_over==1).sum():,}")

dt_over = DecisionTreeClassifier(max_depth=10, criterion="gini", random_state=42)
dt_over.fit(X_over, y_over)
y_pred_over = dt_over.predict(X_test_np)
y_prob_over = dt_over.predict_proba(X_test_np)[:, 1]
res_over    = evaluate("Manual Oversampling (depth=10)", y_test_np, y_pred_over, y_prob_over)


print("\n  [8B] Manual Random Undersampling")
X_rus, y_rus = random_undersample(X_train_np, y_train_np, random_state=42)
print(f"        After -> Normal: {(y_rus==0).sum():,}  Fraud: {(y_rus==1).sum():,}")

dt_rus  = DecisionTreeClassifier(max_depth=10, criterion="gini", random_state=42)
dt_rus.fit(X_rus, y_rus)
y_pred_rus = dt_rus.predict(X_test_np)
y_prob_rus = dt_rus.predict_proba(X_test_np)[:, 1]
res_rus    = evaluate("Random Undersampling (depth=10)", y_test_np, y_pred_rus, y_prob_rus)


print("\n  [8C] class_weight='balanced' (Internal, no resampling)")
dt_cw  = DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42)
dt_cw.fit(X_train_np, y_train_np)
y_pred_cw = dt_cw.predict(X_test_np)
y_prob_cw = dt_cw.predict_proba(X_test_np)[:, 1]
res_cw    = evaluate("class_weight=balanced (depth=10)", y_test_np, y_pred_cw, y_prob_cw)


print("\n" + "=" * 70)
print("9. CONFUSION MATRIX HEATMAPS")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
configs = [
    (y_pred_base, "Base (No Balancing)"),
    (y_pred_over, "Manual Oversampling"),
    (y_pred_rus,  "Random Undersampling"),
    (y_pred_cw,   "class_weight=balanced"),
]
for ax, (pred, title) in zip(axes.flatten(), configs):
    plot_confusion_matrix(y_test_np, pred, title, ax)

plt.suptitle("Figure 4 – Confusion Matrices: Comparison of Balancing Strategies",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("fig4_confusion_matrices.png", dpi=FIG_DPI, bbox_inches="tight")
plt.show()
print("\n[Figure 4 saved] Confusion matrices visualized.")


print("\n" + "=" * 70)
print("10. ROC-AUC CURVES")
print("=" * 70)

roc_models = [
    ("Base",            y_prob_base, "#4C9BE8"),
    ("Oversampling",    y_prob_over, "#E84C4C"),
    ("Undersampling",   y_prob_rus,  "#4CE87A"),
    ("class_weight=bal",y_prob_cw,   "#E8A44C"),
]

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier (AUC=0.50)")

for label, prob, color in roc_models:
    fpr, tpr, _ = roc_curve(y_test_np, prob)
    auc_val = roc_auc_score(y_test_np, prob)
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{label}  (AUC={auc_val:.4f})")

ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
ax.set_title("Figure 5 – ROC-AUC Curves: All Models", fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
plt.tight_layout()
plt.savefig("fig5_roc_auc.png", dpi=FIG_DPI, bbox_inches="tight")
plt.show()


fig, ax = plt.subplots(figsize=(8, 6))
for label, prob, color in roc_models:
    prec_c, rec_c, _ = precision_recall_curve(y_test_np, prob)
    ap = average_precision_score(y_test_np, prob)
    ax.plot(rec_c, prec_c, color=color, linewidth=2,
            label=f"{label}  (AP={ap:.4f})")

baseline_precision = y_test_np.mean()
ax.axhline(y=baseline_precision, color="black", linestyle="--",
           label=f"Baseline (AP={baseline_precision:.4f})")
ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Figure 6 – Precision-Recall Curve (Better for Imbalanced Data)",
             fontsize=12, fontweight="bold")
ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig("fig6_pr_curve.png", dpi=FIG_DPI, bbox_inches="tight")
plt.show()


print("\n" + "=" * 70)
print("11. THRESHOLD TUNING")
print("=" * 70)

thresholds  = np.arange(0.05, 0.96, 0.01)
th_results  = []

for th in thresholds:
    pred_th = (y_prob_over >= th).astype(int)
    th_results.append({
        "threshold" : th,
        "precision" : precision_score(y_test_np, pred_th, zero_division=0),
        "recall"    : recall_score(y_test_np, pred_th, zero_division=0),
        "f1"        : f1_score(y_test_np, pred_th, zero_division=0),
    })

th_df = pd.DataFrame(th_results)

best_f1_row  = th_df.loc[th_df["f1"].idxmax()]
best_rec_row = th_df.loc[th_df["recall"].idxmax()]

print(f"\n  Default Threshold (0.50) Metrics:")
row_50 = th_df.loc[(th_df["threshold"] - 0.50).abs().idxmin()]
print(f"    Precision={row_50['precision']:.4f}  Recall={row_50['recall']:.4f}  F1={row_50['f1']:.4f}")

print(f"\n  Best Threshold by F1-Score : {best_f1_row['threshold']:.2f}")
print(f"    Precision={best_f1_row['precision']:.4f}  Recall={best_f1_row['recall']:.4f}  F1={best_f1_row['f1']:.4f}")

opt_th       = best_f1_row["threshold"]
y_pred_opt   = (y_prob_over >= opt_th).astype(int)
res_opt_th   = evaluate(f"Oversampling + Optimal Threshold ({opt_th:.2f})",
                        y_test_np, y_pred_opt, y_prob_over)


fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(th_df["threshold"], th_df["precision"], label="Precision", color="#4C9BE8", lw=2)
ax.plot(th_df["threshold"], th_df["recall"],    label="Recall",    color="#E84C4C", lw=2)
ax.plot(th_df["threshold"], th_df["f1"],        label="F1-Score",  color="#4CE87A", lw=2)
ax.axvline(x=0.50,   color="gray",   linestyle="--", lw=1.5, label="Default (0.50)")
ax.axvline(x=opt_th, color="#E8A44C", linestyle="-.", lw=2,
           label=f"Optimal F1 ({opt_th:.2f})")
ax.set_xlabel("Decision Threshold", fontsize=12)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Figure 7 – Threshold Tuning: Precision / Recall / F1 Trade-off",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.set_xlim([0.05, 0.95])
ax.set_ylim([0, 1.05])
plt.tight_layout()
plt.savefig("fig7_threshold_tuning.png", dpi=FIG_DPI, bbox_inches="tight")
plt.show()


print("\n" + "=" * 70)
print("12. STRATIFIED K-FOLD CROSS-VALIDATION (k=5)")
print("=" * 70)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


print("\n  Manual 5-fold CV (Oversampling): Preventing Data Leakage")

over_cv_f1     = []
over_cv_recall = []

X_arr = X.values
y_arr = y.values

for fold, (train_idx, val_idx) in enumerate(skf.split(X_arr, y_arr), 1):
    X_tr, X_val = X_arr[train_idx], X_arr[val_idx]
    y_tr, y_val = y_arr[train_idx], y_arr[val_idx]

    X_tr_over, y_tr_over = random_oversample(X_tr, y_tr, random_state=42)

    clf = DecisionTreeClassifier(max_depth=10, random_state=42)
    clf.fit(X_tr_over, y_tr_over)
    pred = clf.predict(X_val)

    fold_f1  = f1_score(y_val, pred, zero_division=0)
    fold_rec = recall_score(y_val, pred, zero_division=0)
    over_cv_f1.append(fold_f1)
    over_cv_recall.append(fold_rec)
    print(f"    Fold {fold} → F1={fold_f1:.4f}  Recall={fold_rec:.4f}")

print(f"\n  Oversampling CV Summary -> "
      f"F1: {np.mean(over_cv_f1):.4f} ± {np.std(over_cv_f1):.4f} | "
      f"Recall: {np.mean(over_cv_recall):.4f} ± {np.std(over_cv_recall):.4f}")


print("\n" + "=" * 70)
print("13. FEATURE IMPORTANCE (Oversampling Model)")
print("=" * 70)

feat_imp = pd.Series(dt_over.feature_importances_,
                     index=X.columns).sort_values(ascending=False)

print("\n  Top 15 Important Features:")
print(feat_imp.head(15).to_string())


fig, ax = plt.subplots(figsize=(12, 6))
top15  = feat_imp.head(15)
colors = plt.cm.Blues(np.linspace(0.4, 0.9, 15))
bars   = ax.barh(top15.index[::-1], top15.values[::-1], color=colors)
ax.set_xlabel("Feature Importance (Gini Decrease)", fontsize=12)
ax.set_title("Figure 8 – Top 15 Features (Oversampling Model, depth=10)",
             fontsize=12, fontweight="bold")
for bar, val in zip(bars, top15.values[::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("fig8_feature_importance.png", dpi=FIG_DPI, bbox_inches="tight")
plt.show()


print("\n" + "=" * 70)
print("14. FINAL MODEL COMPARISON TABLE")
print("=" * 70)

all_results = [res_base, res_over, res_rus, res_cw, res_opt_th]

summary = pd.DataFrame(all_results).set_index("name")
summary = summary[["accuracy", "precision", "recall", "f1", "roc_auc"]]
summary.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
summary = summary.round(4)

print("\n" + summary.to_string())


fig, ax = plt.subplots(figsize=(14, 6))
x      = np.arange(len(summary))
width  = 0.17
colors = ["#4C9BE8", "#E84C4C", "#4CE87A", "#E8A44C", "#A44CE8"]

for i, (col, color) in enumerate(zip(summary.columns, colors)):
    ax.bar(x + i * width, summary[col], width, label=col, color=color)

ax.set_xticks(x + width * 2)
ax.set_xticklabels(summary.index, rotation=15, ha="right", fontsize=9)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Figure 9 – Final Model Comparison: All Metrics",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10, loc="upper right")
plt.tight_layout()
plt.savefig("fig9_final_comparison.png", dpi=FIG_DPI, bbox_inches="tight")
plt.show()


print("\n" + "=" * 70)
print("=" * 70)
print("=" * 70)
print("=" * 70)