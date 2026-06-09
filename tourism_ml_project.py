"""
Global Tourism & Travel Trends — ML Project
Supervised:   Linear Regression  -> predict total_trip_spend_usd
              Logistic Regression -> predict repeat_visitor (Yes/No)
Unsupervised: K-Means Clustering -> discover travel behaviour segments
Lab 07 & Lab 08 approach (DHA Suffa University, CS-3103L)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import os

OUT = "./outputs"
os.makedirs(OUT, exist_ok=True)

np.random.seed(42)

# ── HELPER FUNCTIONS ──────────────────────────────────────────

def train_test_split_np(X, y, test_frac=0.2, seed=42, stratify=None):
    rng = np.random.default_rng(seed)
    if stratify is None:
        idx = rng.permutation(len(X))
        cut = int(len(X)*(1-test_frac))
        return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]
    classes = np.unique(stratify)
    tr_i, te_i = [], []
    for c in classes:
        ci = np.where(stratify==c)[0]
        ci = rng.permutation(ci)
        cut = int(len(ci)*(1-test_frac))
        tr_i.extend(ci[:cut]); te_i.extend(ci[cut:])
    tr_i = np.array(tr_i); te_i = np.array(te_i)
    return X[tr_i], X[te_i], y[tr_i], y[te_i]

def scale(Xtr, Xte):
    mu = Xtr.mean(0); s = Xtr.std(0); s[s==0]=1
    return (Xtr-mu)/s, (Xte-mu)/s, mu, s

# Metrics
def MAE(y,p):  return np.mean(np.abs(y-p))
def RMSE(y,p): return np.sqrt(np.mean((y-p)**2))
def R2(y,p):   ss_r=np.sum((y-p)**2); ss_t=np.sum((y-y.mean())**2); return 1-ss_r/ss_t
def accuracy(y,p):   return np.mean(y==p)
def precision(y,p):
    tp=np.sum((y==1)&(p==1)); fp=np.sum((y==0)&(p==1))
    return tp/(tp+fp) if tp+fp>0 else 0.0
def recall(y,p):
    tp=np.sum((y==1)&(p==1)); fn=np.sum((y==1)&(p==0))
    return tp/(tp+fn) if tp+fn>0 else 0.0
def f1(y,p):
    pr=precision(y,p); re=recall(y,p)
    return 2*pr*re/(pr+re) if pr+re>0 else 0.0
def conf_matrix(y,p):
    return np.array([[np.sum((y==0)&(p==0)), np.sum((y==0)&(p==1))],
                     [np.sum((y==1)&(p==0)), np.sum((y==1)&(p==1))]])
def roc_auc(y, prob):
    threshs = np.sort(np.unique(prob))[::-1]
    tprs=[0.]; fprs=[0.]
    pos=np.sum(y==1); neg=np.sum(y==0)
    for t in threshs:
        p=(prob>=t).astype(int)
        tprs.append(np.sum((y==1)&(p==1))/pos)
        fprs.append(np.sum((y==0)&(p==1))/neg)
    tprs.append(1.); fprs.append(1.)
    auc = abs(np.trapezoid(tprs, fprs))
    return auc, np.array(fprs), np.array(tprs)

# ── MODELS ───────────────────────────────────────────────────

class LinearReg:
    """Gradient-descent Linear Regression (numerically stable)"""
    def __init__(self, lr=0.01, n_iter=1000):
        self.lr=lr; self.n_iter=n_iter
    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d); self.b = 0.0
        for _ in range(self.n_iter):
            p = X@self.w + self.b
            e = p - y
            self.w -= self.lr * (X.T@e)/n
            self.b -= self.lr * e.mean()
    def predict(self, X): return X@self.w + self.b

class LogisticReg:
    """Gradient-descent Logistic Regression"""
    def __init__(self, lr=0.1, n_iter=500):
        self.lr=lr; self.n_iter=n_iter
    def _sig(self, z): return 1/(1+np.exp(-np.clip(z,-250,250)))
    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d); self.b = 0.0
        for _ in range(self.n_iter):
            p = self._sig(X@self.w + self.b)
            e = p - y
            self.w -= self.lr * (X.T@e)/n
            self.b -= self.lr * e.mean()
    def predict_proba(self, X): return self._sig(X@self.w + self.b)
    def predict(self, X, thr=0.5): return (self.predict_proba(X)>=thr).astype(int)

class KMeans:
    def __init__(self, k=4, n_iter=300, seed=42):
        self.k=k; self.n_iter=n_iter; self.seed=seed
    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        centers = X[rng.choice(len(X), self.k, replace=False)]
        for _ in range(self.n_iter):
            dists = np.array([np.sum((X-c)**2, axis=1) for c in centers])
            lbls  = np.argmin(dists, axis=0)
            new_c = np.array([X[lbls==k].mean(0) if (lbls==k).any() else centers[k]
                              for k in range(self.k)])
            if np.allclose(centers, new_c): break
            centers = new_c
        self.centers_=centers; self.labels_=lbls
        self.inertia_=sum(np.sum((X[lbls==k]-centers[k])**2) for k in range(self.k))
        return self

# ── 1. LOAD ───────────────────────────────────────────────────
print("="*60); print("STEP 1: Load Dataset"); print("="*60)
df = pd.read_csv("./global_tourism_travel_trends.csv")
print(f"Shape: {df.shape}")
print(f"Missing:\n{df.isnull().sum()[df.isnull().sum()>0].to_string()}")

# ── 2. PREPROCESS ─────────────────────────────────────────────
print("\n"+"="*60); print("STEP 2: Preprocessing"); print("="*60)
df2 = df.drop(columns=['trip_id','origin_country','destination_country']).copy()

# Fix chained assignment — use loc
for col in df2.select_dtypes('float64').columns:
    df2[col] = df2[col].fillna(df2[col].median())
for col in df2.select_dtypes('object').columns:
    df2[col] = df2[col].fillna(df2[col].mode()[0])

# Binary maps
for col in ['travel_insurance','repeat_visitor','eco_friendly_choices']:
    df2[col] = df2[col].map({'Yes':1,'No':0}).astype(float)
df2['social_media_shared'] = df2['social_media_shared'].map({'Yes':1,'No':0,'Instagram':1,'Facebook':1,'Twitter/X':1,'Multiple Platforms':1,'None':0}).fillna(1).astype(float)

# One-hot encode
cat_cols = ['season','travel_purpose','traveler_type','transport_mode',
            'accommodation_type','visa_type','booking_channel',
            'local_transport_used','overall_satisfaction','safety_perception',
            'language_barrier','wifi_satisfaction','currency_satisfaction',
            'health_safety_compliance','would_recommend']
df_enc = pd.get_dummies(df2, columns=cat_cols, drop_first=True)

# Convert all bool cols to int
bool_cols = df_enc.select_dtypes(bool).columns
df_enc[bool_cols] = df_enc[bool_cols].astype(int)

# Drop any remaining NaN
df_enc = df_enc.dropna()
print(f"Encoded shape: {df_enc.shape}  |  Any NaN: {df_enc.isnull().any().any()}")

# ── 3. EDA ────────────────────────────────────────────────────
print("\n"+"="*60); print("STEP 3: EDA"); print("="*60)
fig, axes = plt.subplots(2, 3, figsize=(16,10))

axes[0,0].hist(df['total_trip_spend_usd'].dropna(), bins=40, color='steelblue', edgecolor='white')
axes[0,0].set_title('Total Trip Spend Distribution'); axes[0,0].set_xlabel('USD'); axes[0,0].set_ylabel('Count')

ps = df.groupby('travel_purpose')['total_trip_spend_usd'].mean().sort_values(ascending=False)
axes[0,1].bar(range(len(ps)), ps.values, color='coral', edgecolor='white')
axes[0,1].set_xticks(range(len(ps))); axes[0,1].set_xticklabels(ps.index, rotation=45, ha='right', fontsize=7)
axes[0,1].set_title('Avg Spend by Travel Purpose'); axes[0,1].set_ylabel('USD')

rr = df.groupby('traveler_type')['repeat_visitor'].apply(lambda x:(x=='Yes').mean()).sort_values(ascending=False)
axes[0,2].bar(range(len(rr)), rr.values, color='seagreen', edgecolor='white')
axes[0,2].set_xticks(range(len(rr))); axes[0,2].set_xticklabels(rr.index, rotation=30, ha='right', fontsize=8)
axes[0,2].set_title('Repeat Visitor Rate by Type'); axes[0,2].set_ylabel('Rate')

axes[1,0].scatter(df['duration_nights'], df['total_trip_spend_usd'], alpha=0.3, s=8, color='darkorange')
axes[1,0].set_title('Duration vs Total Spend'); axes[1,0].set_xlabel('Nights'); axes[1,0].set_ylabel('USD')

tb = df.groupby('transport_mode')['budget_per_person_usd'].mean().sort_values(ascending=False)
axes[1,1].bar(range(len(tb)), tb.values, color='mediumpurple', edgecolor='white')
axes[1,1].set_xticks(range(len(tb))); axes[1,1].set_xticklabels(tb.index, rotation=30, ha='right', fontsize=8)
axes[1,1].set_title('Budget per Person by Transport'); axes[1,1].set_ylabel('USD')

rc = df['trip_rating'].value_counts().sort_index()
axes[1,2].bar(rc.index, rc.values, color='gold', edgecolor='white')
axes[1,2].set_title('Trip Rating Distribution (1-5)'); axes[1,2].set_xlabel('Rating'); axes[1,2].set_ylabel('Count')

plt.suptitle('Global Tourism — Exploratory Data Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()

num_cols = ['year','month','num_travelers','duration_nights','advance_booking_days',
            'budget_per_person_usd','total_trip_spend_usd','restaurant_spend_per_day_usd',
            'attractions_visited','carbon_footprint_kg_co2','trip_rating']
plt.figure(figsize=(12,8))
sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, linewidths=0.5)
plt.title('Correlation Heatmap (Numeric Features)', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("EDA plots saved.")

# ── PART A: LINEAR REGRESSION ─────────────────────────────────
print("\n"+"="*60); print("PART A: LINEAR REGRESSION — Predict total_trip_spend_usd"); print("="*60)

TARGET = 'total_trip_spend_usd'
EXCLUDE = [TARGET, 'repeat_visitor']
X_r = df_enc.drop(columns=[c for c in EXCLUDE if c in df_enc.columns]).values.astype(float)
y_r = df_enc[TARGET].values.astype(float)
fnames_r = df_enc.drop(columns=[c for c in EXCLUDE if c in df_enc.columns]).columns.tolist()
print(f"Features: {X_r.shape[1]}  Samples: {X_r.shape[0]}")

Xtr_r, Xte_r, ytr_r, yte_r = train_test_split_np(X_r, y_r, test_frac=0.2, seed=42)
Xtr_r_sc, Xte_r_sc, _, _ = scale(Xtr_r, Xte_r)
print(f"Train: {len(Xtr_r)}  Test: {len(Xte_r)}")

lr = LinearReg(lr=0.01, n_iter=1000)
lr.fit(Xtr_r_sc, ytr_r)
yp_tr_r = lr.predict(Xtr_r_sc)
yp_te_r = lr.predict(Xte_r_sc)

tr_mae = MAE(ytr_r,yp_tr_r); tr_rmse = RMSE(ytr_r,yp_tr_r); tr_r2 = R2(ytr_r,yp_tr_r)
te_mae = MAE(yte_r,yp_te_r); te_rmse = RMSE(yte_r,yp_te_r); te_r2 = R2(yte_r,yp_te_r)
tr_mse = tr_rmse**2; te_mse = te_rmse**2

print(f"\n  [Train] MAE={tr_mae:,.2f}  MSE={tr_mse:,.2f}  RMSE={tr_rmse:,.2f}  R2={tr_r2:.4f}")
print(f"  [Test ] MAE={te_mae:,.2f}  MSE={te_mse:,.2f}  RMSE={te_rmse:,.2f}  R2={te_r2:.4f}")

top10 = np.argsort(np.abs(lr.w))[::-1][:10]
print("\nTop 10 features by coefficient magnitude:")
for i in top10:
    print(f"  {fnames_r[i]:<45} {lr.w[i]:+.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14,5))
for ax, yt, yp, lbl in zip(axes,[ytr_r,yte_r],[yp_tr_r,yp_te_r],['Training','Test']):
    ax.scatter(yt, yp, alpha=0.3, s=8, color='steelblue')
    lims=[min(yt.min(),yp.min()), max(yt.max(),yp.max())]
    ax.plot(lims,lims,'r--',lw=1.5,label='Perfect fit')
    ax.set_xlabel('Actual (USD)'); ax.set_ylabel('Predicted (USD)')
    ax.set_title(f'Actual vs Predicted — {lbl} Set'); ax.legend()
plt.suptitle('Linear Regression: Total Trip Spend Prediction', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/regression_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()

resid = yte_r - yp_te_r
plt.figure(figsize=(8,5))
plt.scatter(yp_te_r, resid, alpha=0.3, s=8, color='darkorange')
plt.axhline(0, color='red', linestyle='--', lw=1.5)
plt.xlabel('Predicted (USD)'); plt.ylabel('Residual (Actual − Predicted)')
plt.title('Residual Plot — Linear Regression Test Set', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/regression_residuals.png', dpi=150, bbox_inches='tight')
plt.close()

top10_feats = [fnames_r[i] for i in top10]
top10_coefs = [lr.w[i] for i in top10]
colors_fi = ['coral' if c<0 else 'steelblue' for c in top10_coefs[::-1]]
plt.figure(figsize=(10,5))
plt.barh(top10_feats[::-1], top10_coefs[::-1], color=colors_fi)
plt.xlabel('Coefficient Value')
plt.title('Top 10 Feature Coefficients — Linear Regression', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/regression_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Regression plots saved.")

# ── PART B: LOGISTIC REGRESSION ───────────────────────────────
print("\n"+"="*60); print("PART B: LOGISTIC REGRESSION — Predict repeat_visitor"); print("="*60)

EXCL_C = ['repeat_visitor', 'total_trip_spend_usd']
X_c = df_enc.drop(columns=[c for c in EXCL_C if c in df_enc.columns]).values.astype(float)
y_c = df_enc['repeat_visitor'].values.astype(int)
fnames_c = df_enc.drop(columns=[c for c in EXCL_C if c in df_enc.columns]).columns.tolist()
print(f"Features: {X_c.shape[1]}  Samples: {X_c.shape[0]}")
print(f"Class balance — 0 (Not Repeat): {(y_c==0).sum()}  1 (Repeat): {(y_c==1).sum()}")

Xtr_c, Xte_c, ytr_c, yte_c = train_test_split_np(X_c, y_c, test_frac=0.2, seed=42, stratify=y_c)
Xtr_c_sc, Xte_c_sc, _, _ = scale(Xtr_c, Xte_c)
print(f"Train: {len(Xtr_c)}  Test: {len(Xte_c)}")

log = LogisticReg(lr=0.1, n_iter=500)
log.fit(Xtr_c_sc, ytr_c.astype(float))
yp_c  = log.predict(Xte_c_sc)
prob_c = log.predict_proba(Xte_c_sc)

acc_v  = accuracy(yte_c, yp_c)
prec_v = precision(yte_c, yp_c)
rec_v  = recall(yte_c, yp_c)
f1_v   = f1(yte_c, yp_c)
auc_v, fprs, tprs = roc_auc(yte_c, prob_c)
cm_v   = conf_matrix(yte_c, yp_c)

print(f"\n  Accuracy : {acc_v:.4f}")
print(f"  Precision: {prec_v:.4f}")
print(f"  Recall   : {rec_v:.4f}")
print(f"  F1-Score : {f1_v:.4f}")
print(f"  ROC-AUC  : {auc_v:.4f}")
print(f"\nConfusion Matrix:")
print(f"  TN={cm_v[0,0]}  FP={cm_v[0,1]}")
print(f"  FN={cm_v[1,0]}  TP={cm_v[1,1]}")

# Confusion matrix heatmap
fig, ax = plt.subplots(figsize=(6,5))
im = ax.imshow(cm_v, cmap='Blues')
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(['Not Repeat (0)','Repeat (1)'], fontsize=11)
ax.set_yticklabels(['Not Repeat (0)','Repeat (1)'], fontsize=11)
ax.set_xlabel('Predicted Label', fontsize=12); ax.set_ylabel('Actual Label', fontsize=12)
ax.set_title('Confusion Matrix — Logistic Regression\n(Predict: Repeat Visitor)', fontweight='bold')
for i in range(2):
    for j in range(2):
        lbl = f"{cm_v[i,j]}\n({'TN' if i==0 and j==0 else 'FP' if i==0 else 'FN' if j==0 else 'TP'})"
        ax.text(j, i, lbl, ha='center', va='center', fontsize=14, fontweight='bold',
                color='white' if cm_v[i,j]>cm_v.max()/2 else 'black')
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(f'{OUT}/classification_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

# ROC curve
plt.figure(figsize=(7,5))
plt.plot(fprs, tprs, color='steelblue', lw=2, label=f'ROC Curve (AUC = {auc_v:.3f})')
plt.plot([0,1],[0,1],'r--',lw=1.5, label='Random Classifier')
plt.fill_between(fprs, tprs, alpha=0.1, color='steelblue')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Curve — Logistic Regression (Repeat Visitor)', fontweight='bold')
plt.legend(); plt.tight_layout()
plt.savefig(f'{OUT}/classification_roc_curve.png', dpi=150, bbox_inches='tight')
plt.close()

# Metrics bar
fig, ax = plt.subplots(figsize=(8,4))
mnames=['Accuracy','Precision','Recall','F1-Score','ROC-AUC']
mvals=[acc_v, prec_v, rec_v, f1_v, auc_v]
bars=ax.bar(mnames, mvals, color=['steelblue','coral','seagreen','gold','mediumpurple'], edgecolor='white')
ax.set_ylim(0,1.15)
for b,v in zip(bars,mvals): ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, f'{v:.3f}', ha='center', fontweight='bold', fontsize=11)
ax.axhline(0.5, color='red', linestyle='--', alpha=0.4, label='Baseline (0.5)')
ax.set_title('Classification Metrics — Logistic Regression', fontweight='bold')
ax.set_ylabel('Score'); ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT}/classification_metrics_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("Classification plots saved.")

# ── PART C: K-MEANS CLUSTERING ────────────────────────────────
print("\n"+"="*60); print("PART C: K-MEANS CLUSTERING — Travel Behaviour Segments"); print("="*60)

cl_feats = ['duration_nights','budget_per_person_usd','total_trip_spend_usd',
            'advance_booking_days','attractions_visited','carbon_footprint_kg_co2',
            'restaurant_spend_per_day_usd','num_travelers','trip_rating']
Xcl = df[cl_feats].dropna().values.astype(float)
mu_cl=Xcl.mean(0); s_cl=Xcl.std(0); s_cl[s_cl==0]=1
Xcl_sc=(Xcl-mu_cl)/s_cl
print(f"Samples: {len(Xcl)}  Features: {len(cl_feats)}")

inertias=[]
for k in range(2,11):
    km=KMeans(k=k,seed=42); km.fit(Xcl_sc)
    inertias.append(km.inertia_)
    print(f"  k={k}  inertia={km.inertia_:,.0f}")

plt.figure(figsize=(8,5))
plt.plot(range(2,11), inertias, marker='o', color='steelblue', lw=2)
plt.xlabel('Number of Clusters k'); plt.ylabel('Inertia (WCSS)')
plt.title('Elbow Method — Selecting Optimal k', fontweight='bold')
plt.xticks(range(2,11)); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT}/kmeans_elbow.png', dpi=150, bbox_inches='tight')
plt.close()

K=4
km_f=KMeans(k=K,seed=42); km_f.fit(Xcl_sc)
Xdf=pd.DataFrame(Xcl, columns=cl_feats); Xdf['Cluster']=km_f.labels_
summ=Xdf.groupby('Cluster')[cl_feats].mean().round(2)
szs=Xdf['Cluster'].value_counts().sort_index()
print(f"\nCluster Summary (k={K}):")
print(summ.to_string())
print(f"\nCluster Sizes: {dict(szs)}")

CMAP=['steelblue','coral','seagreen','mediumpurple']
fig, axes = plt.subplots(1,2,figsize=(14,5))
for c in range(K):
    m=Xdf['Cluster']==c
    axes[0].scatter(Xdf.loc[m,'budget_per_person_usd'],Xdf.loc[m,'duration_nights'],
                    alpha=0.4,s=12,color=CMAP[c],label=f'Cluster {c}')
axes[0].set_xlabel('Budget per Person (USD)'); axes[0].set_ylabel('Duration (Nights)')
axes[0].set_title('Clusters: Budget vs Duration'); axes[0].legend()
for c in range(K):
    m=Xdf['Cluster']==c
    axes[1].scatter(Xdf.loc[m,'total_trip_spend_usd'],Xdf.loc[m,'attractions_visited'],
                    alpha=0.4,s=12,color=CMAP[c],label=f'Cluster {c}')
axes[1].set_xlabel('Total Spend (USD)'); axes[1].set_ylabel('Attractions Visited')
axes[1].set_title('Clusters: Total Spend vs Attractions'); axes[1].legend()
plt.suptitle('K-Means Clustering — Travel Behaviour Segments (k=4)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/kmeans_clusters.png', dpi=150, bbox_inches='tight')
plt.close()

fig,axes=plt.subplots(2,2,figsize=(14,10))
mp=['budget_per_person_usd','duration_nights','total_trip_spend_usd','attractions_visited']
mt=['Avg Budget / Person (USD)','Avg Duration (Nights)','Avg Total Spend (USD)','Avg Attractions Visited']
for ax,col,t in zip(axes.flatten(),mp,mt):
    ax.bar(range(K), summ[col], color=CMAP, edgecolor='white')
    ax.set_xticks(range(K)); ax.set_xticklabels([f'Cluster {i}' for i in range(K)])
    ax.set_title(t); ax.set_ylabel(t)
plt.suptitle('Cluster Profile Comparison', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/kmeans_profiles.png', dpi=150, bbox_inches='tight')
plt.close()
print("Clustering plots saved.")

# ── FINAL SUMMARY ─────────────────────────────────────────────
print("\n"+"="*60); print("FINAL RESULTS SUMMARY"); print("="*60)
print(f"\n[A] LINEAR REGRESSION — Predict Total Trip Spend")
print(f"    Train: MAE=${tr_mae:,.2f}  RMSE=${tr_rmse:,.2f}  R2={tr_r2:.4f}")
print(f"    Test:  MAE=${te_mae:,.2f}  RMSE=${te_rmse:,.2f}  R2={te_r2:.4f}")
print(f"\n[B] LOGISTIC REGRESSION — Predict Repeat Visitor")
print(f"    Accuracy={acc_v:.4f}  Precision={prec_v:.4f}  Recall={rec_v:.4f}  F1={f1_v:.4f}  AUC={auc_v:.4f}")
print(f"    CM: TN={cm_v[0,0]} FP={cm_v[0,1]} FN={cm_v[1,0]} TP={cm_v[1,1]}")
print(f"\n[C] K-MEANS (k={K}) — Cluster Profiles:")
for c in range(K):
    r=summ.loc[c]
    print(f"    Cluster {c} (n={szs[c]}): Budget=${r['budget_per_person_usd']:,.0f}  "
          f"Duration={r['duration_nights']:.1f}n  Spend=${r['total_trip_spend_usd']:,.0f}  "
          f"Attractions={r['attractions_visited']:.1f}")
print("\nAll plots saved.")