import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os 

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
RANDOM_STATE=42


##Load data and build sample x gene matrices
GBM_meth = pd.read_csv("GBM_Methy_aligned.csv", index_col=0)
GBM_rna  = pd.read_csv("GBM_mRNA_aligned.csv", index_col=0)
LGG_meth = pd.read_csv("LGG_Methy_aligned.csv", index_col=0)
LGG_rna  = pd.read_csv("LGG_mRNA_aligned.csv", index_col=0)

genes_all = (
    set(GBM_meth.index)
    .intersection(GBM_rna.index)
    .intersection(LGG_meth.index)
    .intersection(LGG_rna.index)
)
genes_all = sorted(list(genes_all))
print("Common genes :", len(genes_all))

GBM_meth_g = GBM_meth.loc[genes_all].T
GBM_rna_g  = GBM_rna.loc[genes_all].T
LGG_meth_g = LGG_meth.loc[genes_all].T
LGG_rna_g  = LGG_rna.loc[genes_all].T

GBM_meth_g["Tumor"] = "GBM"
LGG_meth_g["Tumor"] = "LGG"
GBM_rna_g["Tumor"]  = "GBM"
LGG_rna_g["Tumor"]  = "LGG"

meth_all = pd.concat([GBM_meth_g, LGG_meth_g], axis=0)
rna_all  = pd.concat([GBM_rna_g,  LGG_rna_g],  axis=0)

y = meth_all["Tumor"]
y_bin = (y == "GBM").astype(int).values

X_meth_beta = meth_all.drop(columns=["Tumor"]).copy()
X_rna = rna_all.drop(columns=["Tumor"]).copy()

# Methylaytion: from beta to M-values + missingness filtering
X_meth_beta = X_meth_beta.clip(1e-6, 1 - 1e-6)
X_meth_M = np.log2(X_meth_beta / (1 - X_meth_beta))

print("NaN tot methylation:", int(X_meth_M.isna().sum().sum()))
print("NaN tot RNA:", int(X_rna.isna().sum().sum()))

# Keep features present in at least 90% samples (controls missingness)
min_non_nan = int(0.9 * X_meth_M.shape[0]) 
keep = X_meth_M.columns[X_meth_M.notna().sum(axis=0) >= min_non_nan]

X_meth_M = X_meth_M[keep]

# Final common feature space between methylation and RNA
genes_final = sorted(list(set(X_meth_M.columns).intersection(X_rna.columns)))
X_meth_M = X_meth_M[genes_final]
X_rna = X_rna[genes_final]

print("Final features:", len(genes_final))
print("X_meth_M:", X_meth_M.shape, "X_rna:", X_rna.shape)

# QC: PCA outlier check (unsupervised)
def pca_outliers(X, q=0.999, title=""):
    # Impute+scale only to build a stable PCA embedding for QC
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("pca", PCA(n_components=2, random_state=0))])
    Z = pipe.fit_transform(X)

    # squared standardized distance in PCA space
    Zs = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-12)
    d2 = (Zs**2).sum(axis=1)
    thr = np.quantile(d2, q)

    outs = X.index[d2 > thr]

    plt.figure()
    plt.scatter(Z[:, 0], Z[:, 1], alpha=0.7)
    if len(outs):
        m = X.index.isin(outs)
        plt.scatter(Z[m, 0], Z[m, 1], marker="x", s=90)
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title(title or f"PCA outlier check (q={q})")
    plt.show()
    
    print(f"[{title}] Outliers: {len(outs)} / {len(X)} (q={q})")
    return outs

out_rna  = pca_outliers(X_rna,    q=0.999, title="mRNA")
out_meth = pca_outliers(X_meth_M, q=0.999, title="Methylation")


from sklearn.manifold import MDS
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, r2_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.inspection import permutation_importance
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.linear_model import LogisticRegression, ElasticNetCV

# UNSUPERVISED: PCA / MDS / KMeans
def pca_embed(X, n=2, rs=42):
    "Impute (median) + scale + PCA embedding"
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("pca", PCA(n_components=n, random_state=rs))])
    return pipe.fit_transform(X)

def scatter2(Z, y, title, xlabel="PC1", ylabel="PC2"):
    "2D scatter colored by tumor label"
    plt.figure()
    for t in ["GBM", "LGG"]:
        m = (y == t).to_numpy()
        plt.scatter(Z[m, 0], Z[m, 1], label=t)
    plt.legend(); plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title)
    plt.savefig(f"{title.lower().replace(' ','_').replace('(','').replace(')','').replace('-','_')}.png")
    plt.show()
    

## PCA plots
rna_pc2  = pca_embed(X_rna,    n=2)
meth_pc2 = pca_embed(X_meth_M, n=2)

scatter2(rna_pc2,  y, "PCA - mRNA")
scatter2(meth_pc2, y, "PCA - Methylation (M-values)")

#MDS on distances (unsupervised). Impute only to compute distances

X_rna_imp = X_rna.fillna(X_rna.median())
D_rna = pairwise_distances(X_rna_imp, metric="correlation")

rna_mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42).fit_transform(D_rna)
scatter2(rna_mds, y, "MDS (1-corr) - mRNA", xlabel="Dim1", ylabel="Dim2")

#KMeans clustering on first 5 PCs 
rna_pc10 = pca_embed(X_rna, n=10)          
Z5 = rna_pc10[:, :5]                       

clusters = KMeans(n_clusters=2, random_state=42, n_init="auto").fit_predict(Z5)
print("Silhouette (mRNA):", silhouette_score(Z5, clusters))

clusters_s = pd.Series(clusters, index=X_rna.index, name="cluster")  # align with samples
print(pd.crosstab(clusters_s, y))

# SUPERVISED: ElasticNet Logistic Regression (GBM vs LGG)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def run_elasticnet_logreg(X, y, name, var_thr, test_size=0.3, l1_ratio=0.5, thr=0.5):
    #Train/test split for an external holdout evaluation
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)

    clf = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=var_thr)), # removes near-constant features
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=l1_ratio,
            max_iter=20000, tol=1e-3))])
    # CV is performed on TRAIN ONLY (test is untouched)
    cv_auc = cross_val_score(clf, Xtr, ytr, cv=cv, scoring="roc_auc")
    print(f"{name} CV AUC mean±std: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}")

    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    print(f"{name} TEST AUC: {roc_auc_score(yte, p):.3f}")

    # Confusion matrix at fixed threshold (0.5 by default)
    cm = confusion_matrix(yte, (p >= thr).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=["LGG", "GBM"]).plot()
    plt.title(f"Confusion matrix - {name} (threshold {thr})")
    plt.show()
    

    # Coefficient magnitude as model-based importance (after variance filter)
    mask = clf.named_steps["var"].get_support()
    feat = X.columns[mask]
    coef = clf.named_steps["clf"].coef_[0]
    top10 = pd.Series(coef, index=feat).abs().sort_values(ascending=False).head(10)

    print(f"Top 10 {name} features (|coef|):")
    print(top10)

    return clf, top10

# Run both models
clf_rna,  top_rna  = run_elasticnet_logreg(X_rna,     y_bin, "mRNA",        var_thr=0.01)
clf_meth, top_meth = run_elasticnet_logreg(X_meth_M,  y_bin, "Methylation", var_thr=0.001)

#FEATURE IMPORTANCE on Methylation
def split_train_rep_test(X, y, rep_size=0.2, test_size=0.2, rs=42):
    """Stratified split in 3 sets: train / replication / test."""
    Xtr, Xtmp, ytr, ytmp = train_test_split(
        X, y, test_size=rep_size + test_size, stratify=y, random_state=rs)
    frac_test = test_size / (rep_size + test_size)
    Xrep, Xte, yrep, yte = train_test_split(
        Xtmp, ytmp, test_size=frac_test, stratify=ytmp, random_state=rs)
    return Xtr, Xrep, Xte, ytr, yrep, yte

def elasticnet_importance(X, y, name="Methylation", var_thr=0.001, top_n=10,
                          rep_size=0.2, test_size=0.2, l1_ratio=0.5, rs=42):
    # split train/rep/test (rep = "replication" holdout)
    Xtr, Xrep, Xte, ytr, yrep, yte = split_train_rep_test(X, y, rep_size, test_size, rs)

    # model pipeline (unsupervised preprocessing + supervised classifier)
    model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=var_thr)),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=l1_ratio,
            max_iter=20000, tol=1e-3, random_state=rs))]).fit(Xtr, ytr)

    # Evaluate on rep + test (both untouched by training)
    p_rep = model.predict_proba(Xrep)[:, 1]
    p_te  = model.predict_proba(Xte)[:, 1]
    print(f"\n[{name}] Replication AUC: {roc_auc_score(yrep, p_rep):.4f}")
    print(f"[{name}] Test AUC:        {roc_auc_score(yte,  p_te):.4f}")

    # Keep feature names consistent with variance filtering
    mask = model.named_steps["var"].get_support()
    feat = X.columns[mask]
    coef = model.named_steps["clf"].coef_.ravel()

    coef_df = (pd.DataFrame({"gene": feat, "coefficient": coef})
                 .assign(abs_coefficient=lambda d: d["coefficient"].abs())
                 .sort_values("abs_coefficient", ascending=False))

    # Sign tells direction: positive -> GBM (since y_bin=1 for GBM)
    top = coef_df.head(top_n).sort_values("coefficient")  # sort by sign for nicer barh
    colors = np.where(top["coefficient"] > 0, "#27c7d6", "#4eb41f")  # GBM vs LGG direction

    plt.figure()
    plt.barh(top["gene"], top["coefficient"], color=colors)
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("ElasticNet coefficient (standardized)")
    plt.title(f"Top {top_n} {name} features (GBM vs LGG)")
    plt.show()
    
    return model, coef_df

model_meth_imp, coef_rank_meth = elasticnet_importance(
    X_meth_M, y_bin, name="Methylation", var_thr=0.001, top_n=10, rs=RANDOM_STATE)

print(coef_rank_meth.head(10))

# CROSS-OMICS: predict RNA structure (PCs) from methylation. Fit PCA on TRAIN only (no leakage)

idx_tr, idx_te = train_test_split(
    X_rna.index, test_size=0.3, stratify=y_bin, random_state=RANDOM_STATE)

Xtr_r, Xte_r = X_rna.loc[idx_tr], X_rna.loc[idx_te]
Xtr_m, Xte_m = X_meth_M.loc[idx_tr], X_meth_M.loc[idx_te]

pca_struct = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler()),
    ("pca", PCA(n_components=5, random_state=RANDOM_STATE))])

Ytr_pc = pca_struct.fit_transform(Xtr_r) # fit only on train
Yte_pc = pca_struct.transform(Xte_r)

print("Explained variance (train PCA):",
      pca_struct.named_steps["pca"].explained_variance_ratio_)

# One ElasticNet regressor per PC (trained on methylation)
alphas = np.logspace(-2, 1, 25)

reg = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler()),
    ("reg", ElasticNetCV(
        l1_ratio=0.5, alphas=alphas, cv=5,
        max_iter=50000, tol=1e-3, random_state=RANDOM_STATE))])

test_r2 = []
for i in range(Ytr_pc.shape[1]):
    reg.fit(Xtr_m, Ytr_pc[:, i])
    pred = reg.predict(Xte_m)
    test_r2.append(r2_score(Yte_pc[:, i], pred))

test_r2 = np.array(test_r2)
print("TEST R² per PC (meth -> mRNA PCs):", test_r2.tolist())
print("TEST R² mean:", float(test_r2.mean()))

# ROBUSTNESS: clustering stability (silhouette across seeds)
Z = rna_pc10[:, :5]  # cluster space (PC1-PC5)
seeds = [0, 1, 2, 3, 4, 10, 42, 99]

sil = np.array([
    silhouette_score(Z, KMeans(n_clusters=2, random_state=s, n_init="auto").fit_predict(Z))
    for s in seeds])

print("Silhouette over seeds mean±std:", float(sil.mean()), float(sil.std()))
print("Silhouette values:", sil.tolist())

# SANITY CHECK: permutation test (labels shuffled)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_perm = np.random.RandomState(42).permutation(y_bin)

auc_perm_meth = cross_val_score(
    clf_meth, X_meth_M, y_perm,
    cv=cv, scoring="roc_auc", n_jobs=-1)

print("Permutation CV AUC (methylation) mean±std:",
      float(auc_perm_meth.mean()), float(auc_perm_meth.std()))


