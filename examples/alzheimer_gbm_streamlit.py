"""
Alzheimer genetiği + Gradient Boosting — CANLI eğitim görselleştirmesi.

GBM'in ağaç ağaç nasıl öğrendiğini gözünle görürsün:
- Her yeni ağaç eklendikçe AUC nasıl değişiyor
- Tahmin dağılımı nasıl iki tepeli hale geliyor
- İlk karar ağaçları nasıl görünüyor
"""

import os
import sys
import time
import types

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.tree import plot_tree


def _fallback_ui():
    """Minimal stand-in for ``brainnn.ui`` when the package is not available."""
    palette = {
        "accent": "#264653", "ink": "#1f2933", "muted": "#5b6770", "faint": "#9aa7ad",
        "rule": "#e3e6e8", "grid": "#eeeeee", "surface": "#fafafa",
    }
    series = ["#264653", "#2a9d8f", "#e9a23b", "#e76f51", "#6d597a", "#8d99ae"]
    semantic = {"reference": "#2a9d8f", "contrast": "#e63946", "good": "#2a9d8f",
                "bad": "#c8553d", "neutral": "#aab4ba"}

    def section(title, caption=None, step=None):
        st.header(f"{step}  {title}" if step else title)
        if caption:
            st.caption(caption)

    return types.SimpleNamespace(
        PALETTE=palette, SERIES=series, SEMANTIC=semantic,
        apply_theme=lambda: None, section=section, footnote=st.caption,
    )


# The demo lives in examples/; the shared theme is in the repo's src/.
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src")
if os.path.isdir(_SRC):
    sys.path.insert(0, os.path.abspath(_SRC))
try:
    from brainnn import ui
except Exception:  # package or module missing: use the local copy of the palette
    ui = _fallback_ui()

st.set_page_config(page_title="GBM canlı eğitim: Alzheimer", layout="wide")
ui.apply_theme()

# Matplotlib counterpart of the shared Plotly template: white background,
# light grid, no top/right spines, the same series colours.
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": ui.PALETTE["rule"],
    "axes.labelcolor": ui.PALETTE["ink"],
    "axes.titlecolor": ui.PALETTE["ink"],
    "axes.titlesize": 11,
    "axes.titleweight": "medium",
    "axes.titlelocation": "left",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.prop_cycle": plt.cycler(color=ui.SERIES),
    "grid.color": ui.PALETTE["grid"],
    "grid.linewidth": 0.8,
    "xtick.color": ui.PALETTE["muted"],
    "ytick.color": ui.PALETTE["muted"],
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "text.color": ui.PALETTE["ink"],
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.8,
})

# Each colour stands for the same thing on every chart.
C_TRAIN = ui.SERIES[5]
C_TEST = ui.SERIES[0]
C_HEALTHY = ui.SEMANTIC["reference"]
C_PATIENT = ui.SEMANTIC["contrast"]
C_LINEAR = ui.SERIES[0]
C_INTERACT = ui.SERIES[2]
C_NOISE = ui.SEMANTIC["neutral"]
C_REF = ui.PALETTE["muted"]

st.title("Gradient boosting: ağaç ağaç öğrenme")
st.caption(
    "Her ağaç eklendikçe modelin test başarımı, tahmin dağılımı ve SNP önem skorları "
    "nasıl değişiyor."
)
st.markdown(
    "**Bu sayfa ne gösteriyor.** Veri sentetiktir: SNP'ler ve hastalık etiketi bu sayfada "
    "rastgele üretilir, gerçek hasta verisi kullanılmaz. Hangi SNP'lerin sinyal taşıdığı "
    "önceden bilinir, çünkü sinyal veriye elle gömülmüştür. Kurgu, 2025'te Nature "
    "Communications'ta yayımlanan bir çalışmadaki yaklaşımı küçük ölçekte taklit eder; "
    "buradaki AUC değerleri o çalışmanın sonuçları değildir ve Alzheimer riski hakkında "
    "bir şey söylemez."
)

with st.sidebar:
    st.header("Sentetik evren")
    n_people = st.slider("Kişi sayısı", 1000, 10000, 4000, step=1000)
    n_snps = st.slider("SNP sayısı", 50, 500, 200, step=50)
    maf = st.slider("Riskli varyant sıklığı (MAF)", 0.05, 0.50, 0.25)

    st.header("Hastalık mantığı")
    n_linear = st.slider("Lineer sinyal sayısı", 2, 10, 5)
    n_interact = st.slider("Etkileşim çifti sayısı", 0, 4, 2)
    interact_weight = st.slider("Etkileşim gücü", 0.0, 2.0, 1.2)

    st.header("GBM hiperparametreleri")
    n_trees = st.slider("Toplam ağaç sayısı", 20, 300, 100, step=10)
    max_depth = st.slider("Ağaç derinliği", 1, 5, 3)
    lr = st.select_slider("Öğrenme hızı", [0.03, 0.05, 0.1, 0.2, 0.3], value=0.1)

    st.header("Animasyon")
    delay = st.slider("Her kare arası bekleme (sn)", 0.0, 0.3, 0.05)
    train_btn = st.button("Eğitimi başlat", type="primary", use_container_width=True)

# --- veri üretimi ---
rng = np.random.default_rng(42)
X = rng.binomial(2, maf, size=(n_people, n_snps)).astype(np.float32)

linear_snps = rng.choice(n_snps, size=n_linear, replace=False).tolist()
linear_weights = np.linspace(1.5, 0.3, n_linear)
interaction_pairs = [
    tuple(rng.choice(n_snps, size=2, replace=False).tolist())
    for _ in range(n_interact)
]

logit = np.zeros(n_people)
for snp, w in zip(linear_snps, linear_weights):
    logit += w * X[:, snp]
for (a, b) in interaction_pairs:
    logit += interact_weight * (X[:, a] > 0) * (X[:, b] > 0)
logit -= logit.mean() - (-1.5)
prob = 1 / (1 + np.exp(-logit))
y = rng.binomial(1, prob)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# --- klasik baseline (anlık) ---
prs = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
prs_auc = roc_auc_score(y_te, prs.predict_proba(X_te)[:, 1])

ui.section(
    "Veri ve temel model",
    "PRS burada tüm SNP'ler üzerinde lojistik regresyondur; GBM bu değerle karşılaştırılır.",
)
c1, c2, c3 = st.columns(3)
c1.metric("Hasta oranı", f"{y.mean():.1%}")
c2.metric("PRS (klasik) test AUC", f"{prs_auc:.3f}")
c3.metric("Veri", f"{n_people} kişi × {n_snps} SNP")

# --- canlı eğitim ---
ui.section("Eğitim")
if not train_btn:
    st.caption(
        "Başlamak için kenar çubuğundaki **Eğitimi başlat** düğmesine basın. Model bir "
        "kez eğitilir, ardından ağaçlar tek tek eklenerek her adımdaki durum gösterilir."
    )
    st.stop()

gbm = GradientBoostingClassifier(
    n_estimators=n_trees, max_depth=max_depth,
    learning_rate=lr, random_state=0
)

# Tek seferde eğit, sonra staged_predict_proba ile aşama aşama oynatacağız
with st.spinner(f"{n_trees} ağaçlı model eğitiliyor..."):
    gbm.fit(X_tr, y_tr)

# staged_predict_proba → her ağaç eklendikten sonraki tahminler
stages_te = list(gbm.staged_predict_proba(X_te))
stages_tr = list(gbm.staged_predict_proba(X_tr))

aucs_te = [roc_auc_score(y_te, p[:, 1]) for p in stages_te]
aucs_tr = [roc_auc_score(y_tr, p[:, 1]) for p in stages_tr]

# --- canlı görselleştirme ---
progress = st.progress(0, text="Ağaç 0 / " + str(n_trees))
status = st.empty()

top_row = st.columns([1, 1, 1])
auc_placeholder = top_row[0].empty()
dist_placeholder = top_row[1].empty()
roc_placeholder = top_row[2].empty()

tree_placeholder = st.empty()
importance_placeholder = st.empty()

interaction_snps = {s for p in interaction_pairs for s in p}

for i in range(n_trees):
    # 1) AUC grafiği — şimdiye kadar
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(range(1, i + 2), aucs_tr[:i + 1], label="Eğitim", color=C_TRAIN)
    ax.plot(range(1, i + 2), aucs_te[:i + 1], label="Test", color=C_TEST, linewidth=2)
    ax.axhline(prs_auc, linestyle="--", linewidth=1, color=C_REF,
               label=f"PRS {prs_auc:.3f}")
    ax.set_xlim(0, n_trees)
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Ağaç sayısı")
    ax.set_ylabel("AUC")
    ax.set_title(f"Ağaç {i+1}: test AUC {aucs_te[i]:.3f}")
    ax.legend(loc="lower right")
    auc_placeholder.pyplot(fig, clear_figure=True)
    plt.close(fig)

    # 2) Tahmin dağılımı
    fig, ax = plt.subplots(figsize=(5, 3.5))
    preds = stages_te[i][:, 1]
    ax.hist(preds[y_te == 0], bins=30, alpha=0.6, label="Sağlıklı", color=C_HEALTHY)
    ax.hist(preds[y_te == 1], bins=30, alpha=0.6, label="Hasta", color=C_PATIENT)
    ax.set_xlabel("Tahmin olasılığı")
    ax.set_ylabel("Kişi")
    ax.set_title("Test kümesinde tahmin dağılımı")
    ax.legend()
    dist_placeholder.pyplot(fig, clear_figure=True)
    plt.close(fig)

    # 3) ROC (canlı)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    fpr, tpr, _ = roc_curve(y_te, preds)
    ax.plot(fpr, tpr, linewidth=2, color=C_TEST,
            label=f"GBM, {i+1} ağaç: {aucs_te[i]:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=C_REF)
    ax.set_xlabel("Yanlış pozitif oranı")
    ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title("ROC eğrisi (test)")
    ax.legend(loc="lower right")
    roc_placeholder.pyplot(fig, clear_figure=True)
    plt.close(fig)

    # Her 10 ağaçta bir en son eklenen ağacı göster
    if i < 5 or i % 10 == 0 or i == n_trees - 1:
        fig, ax = plt.subplots(figsize=(14, 3.5))
        tree = gbm.estimators_[i, 0]
        plot_tree(
            tree, ax=ax, max_depth=max_depth,
            feature_names=[f"SNP{j}" for j in range(n_snps)],
            filled=False, impurity=False, rounded=False, fontsize=8,
        )
        ax.grid(False)
        ax.set_title(f"Ağaç {i+1}: önceki ağaçlardan kalan hataya uydurulur")
        tree_placeholder.pyplot(fig, clear_figure=True)
        plt.close(fig)

    # Her 5 ağaçta bir önem grafiği
    if i % 5 == 0 or i == n_trees - 1:
        # O ana kadarki ağaçların ortalama önem skoru
        imp = np.zeros(n_snps)
        for t in range(i + 1):
            imp += gbm.estimators_[t, 0].feature_importances_
        imp /= (i + 1)

        fig, ax = plt.subplots(figsize=(14, 2.8))
        ax.bar(range(n_snps), imp, color=C_NOISE, width=1.0, label="Gürültü")
        for k, snp in enumerate(linear_snps):
            ax.bar(snp, imp[snp], color=C_LINEAR, width=3,
                   label="Lineer (gömülü)" if k == 0 else "")
        for k, snp in enumerate(interaction_snps):
            ax.bar(snp, imp[snp], color=C_INTERACT, width=3,
                   label="Etkileşim (gömülü)" if k == 0 else "")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"SNP önem skoru, {i+1} ağaçtan sonra")
        ax.set_xlabel("SNP indeksi")
        ax.set_ylabel("Önem")
        ax.legend()
        importance_placeholder.pyplot(fig, clear_figure=True)
        plt.close(fig)

    progress.progress((i + 1) / n_trees, text=f"Ağaç {i+1} / {n_trees}")
    status.caption(
        f"Test AUC {aucs_te[i]:.3f}, eğitim AUC {aucs_tr[i]:.3f}, "
        f"PRS (klasik) {prs_auc:.3f}, fark {aucs_te[i] - prs_auc:+.3f}"
    )

    if delay > 0:
        time.sleep(delay)

ui.section(
    "Sonuç",
    f"{n_trees} ağaç eklendi. Fark, GBM test AUC değerinden PRS test AUC değerinin "
    "çıkarılmasıyla bulunur; tek bir sentetik veri kümesi ve tek bir bölme içindir.",
)
r1, r2, r3 = st.columns(3)
r1.metric("GBM test AUC", f"{aucs_te[-1]:.3f}")
r2.metric("PRS (klasik) test AUC", f"{prs_auc:.3f}")
r3.metric("Fark", f"{aucs_te[-1] - prs_auc:+.3f}")

# Final tablo
st.subheader("En önemli 15 SNP")
st.caption(
    "Tür sütunu, SNP'nin veriye gömülen sinyalin parçası olup olmadığını gösterir. "
    "Gürültü olarak işaretlenenler sinyal taşımaz."
)
imp = gbm.feature_importances_
top_idx = np.argsort(imp)[::-1][:15]
rows = []
for rank, idx in enumerate(top_idx, 1):
    if idx in linear_snps:
        tag = "Lineer (gömülü)"
    elif idx in interaction_snps:
        tag = "Etkileşim (gömülü)"
    else:
        tag = "Gürültü"
    rows.append({
        "Sıra": rank, "SNP": int(idx),
        "Önem": round(float(imp[idx]), 4), "Tür": tag
    })
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
