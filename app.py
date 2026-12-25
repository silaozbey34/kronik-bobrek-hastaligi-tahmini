import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.svm import SVC


# =========================
# WINSORIZER (Leakage Fix)
# =========================
class Winsorizer(BaseEstimator, TransformerMixin):
    """Aykırı değer kırpma (winsorize) işlemini sadece TRAIN verisine göre öğrenir,
    TEST'e aynı eşiklerle uygular. Data leakage engellenir.
    """
    def __init__(self, p: int = 0):
        self.p = int(p)
        self.lows_ = None
        self.highs_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.p <= 0:
            self.lows_ = None
            self.highs_ = None
            return self
        low_q = self.p
        high_q = 100 - self.p
        self.lows_ = np.nanpercentile(X, low_q, axis=0)
        self.highs_ = np.nanpercentile(X, high_q, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.p <= 0 or self.lows_ is None:
            return X
        return np.clip(X, self.lows_, self.highs_)


# =========================
# Streamlit Ayarları
# =========================
st.set_page_config(page_title="KBH Tahmin Sistemi", layout="wide")


# =========================
# Türkçe etiketler
# =========================
TR_LABELS = {
    "normal": "Normal",
    "abnormal": "Anormal",
    "present": "Var",
    "notpresent": "Yok",
    "yes": "Evet",
    "no": "Hayır",
    "good": "İyi",
    "poor": "Kötü",
}

def tr_option_label(v: str) -> str:
    """Selectbox'ta kullanıcıya görünen etiket."""
    if v is None:
        return ""
    s = str(v).strip().lower()
    if s in TR_LABELS:
        return f"{s} ({TR_LABELS[s]})"
    return s


# =========================
# Sayısal referans aralıkları (placeholder için)
# Not: Bunlar sunumda kullanıcıya rehberlik amaçlıdır.
# =========================
NUM_PLACEHOLDERS = {
    "age": "Örn: 18–80 (yıl)",
    "bp": "Örn: 60–90 (mmHg)",
    "sg": "Örn: 1.005–1.025",
    "al": "Örn: 0–5",
    "su": "Örn: 0–5",
    "bgr": "Örn: 70–140 (mg/dL)",
    "bu": "Örn: 10–50 (mg/dL)",
    "sc": "Örn: 0.6–1.3 (mg/dL)",
    "sod": "Örn: 135–145 (mEq/L)",
    "pot": "Örn: 3.5–5.1 (mEq/L)",
    "hemo": "Örn: 12–17 (g/dL)",
    "pcv": "Örn: 36–50 (%)",
    "wc": "Örn: 4000–11000 (cells/cumm)",
    "rc": "Örn: 4.0–6.0 (million/cmm)",
}

# Kullanıcı yanlış yazarsa düşmesin diye
def parse_float_or_default(x: str, default: float) -> float:
    try:
        if x is None:
            return default
        s = str(x).strip().replace(",", ".")
        if s == "":
            return default
        return float(s)
    except Exception:
        return default


# =========================
# Yardımcı Fonksiyonlar
# =========================
def find_dataset_path() -> str | None:
    candidates = ["ckd.csv", os.path.join("data", "ckd.csv"), os.path.join(".", "ckd.csv")]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def load_raw_df(path: str) -> pd.DataFrame:
    """CKD csv bazen bozuk satır içerir → on_bad_lines=skip ile oku."""
    try:
        return pd.read_csv(path, engine="python", sep=",", on_bad_lines="skip")
    except Exception:
        return pd.read_csv(path, engine="python", sep=";", on_bad_lines="skip")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    # ckd.csv'de akyuvar ve alyuvar sayilari wbcc/rbcc adiyla geciyor
    return df.rename(columns={"wbcc": "wc", "rbcc": "rc"})


def clean_string_col(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.replace("\t", "", regex=False)
        .str.strip()
        .str.lower()
        .replace({"nan": np.nan, "none": np.nan, "?": np.nan})
    )


def to_binary_class(y: pd.Series) -> pd.Series:
    y = clean_string_col(y)
    return y.map(lambda v: 1 if v in ["ckd", "1", "yes", "true"] else 0)


def cast_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    # CKD verisinde bazı sütunlar hep sayısal olmalıdır.
    # ? gibi karakterler yüzünden object görünebilirler.
    forced_numeric = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"]
    
    numeric_cols = []
    cat_cols = []
    
    for c in X.columns:
        if c in forced_numeric:
            numeric_cols.append(c)
        else:
            # Eğer forced_numeric listesinde değilse ve object ise kategoriktir.
            if pd.api.types.is_numeric_dtype(X[c]):
                numeric_cols.append(c)
            else:
                cat_cols.append(c)
    return numeric_cols, cat_cols


def build_preprocessor(numeric_cols, cat_cols, missing_strategy: str, scaling: str, outlier_p: int):
    num_imp = SimpleImputer(strategy="mean" if missing_strategy == "Ortalama (mean)" else "median")

    if scaling == "Yok":
        scaler = "passthrough"
    elif scaling == "StandardScaler":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()

    numeric_pipe = Pipeline([
        ("imputer", num_imp),
        ("winsor", Winsorizer(p=outlier_p)),
        ("scaler", scaler)
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", cat_pipe, cat_cols)
        ],
        remainder="drop"
    )


def get_models(knn_k: int, rf_trees: int, svc_c: float):
    return {
        "Lojistik Regresyon": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=rf_trees, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=knn_k),
        "SVM (RBF)": SVC(C=svc_c, probability=True),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def safe_metrics_from_cv(scores: dict, name: str) -> dict:
    def mean(key):
        arr = scores.get(f"test_{key}")
        return float(np.nanmean(arr)) if arr is not None else np.nan

    return {"Model": name, "Accuracy": mean("accuracy"), "Precision": mean("precision"), "Recall": mean("recall"), "F1": mean("f1")}


def evaluate_models(X: pd.DataFrame, y: pd.Series, preprocessor, models: dict, cv_folds: int) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    rows = []
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1"}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        scores = cross_validate(pipe, X, y, cv=skf, scoring=scoring, n_jobs=None)
        rows.append(safe_metrics_from_cv(scores, name))

    return pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)


def pick_best_model_and_fit(X: pd.DataFrame, y: pd.Series, preprocessor, models: dict, cv_folds: int):
    metrics_df = evaluate_models(X, y, preprocessor, models, cv_folds)
    best_name = metrics_df.loc[0, "Model"]
    best_clf = models[best_name]
    best_pipe = Pipeline([("prep", preprocessor), ("model", best_clf)])
    best_pipe.fit(X, y)
    return best_pipe, best_name, metrics_df


def plot_metrics_bar(metrics_df: pd.DataFrame):
    labels = metrics_df["Model"].tolist()
    acc = metrics_df["Accuracy"].tolist()
    prec = metrics_df["Precision"].tolist()
    rec = metrics_df["Recall"].tolist()
    f1 = metrics_df["F1"].tolist()

    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 1.5 * width, acc, width, label="Accuracy")
    ax.bar(x - 0.5 * width, prec, width, label="Precision")
    ax.bar(x + 0.5 * width, rec, width, label="Recall")
    ax.bar(x + 1.5 * width, f1, width, label="F1")

    ax.set_title("Modellere Göre Metrikler")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    st.pyplot(fig)


def plot_class_distribution(y: pd.Series):
    vc = y.value_counts().sort_index()
    labels = ["notckd(0)", "ckd(1)"]
    values = [int(vc.get(0, 0)), int(vc.get(1, 0))]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(labels, values)
    ax.set_title("Sınıf Dağılımı (CKD / notCKD)")
    ax.set_ylabel("Kayıt Sayısı")
    ax.grid(axis="y", alpha=0.2)
    st.pyplot(fig)


def plot_roc_curves(X: pd.DataFrame, y: pd.Series, preprocessor, models: dict):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([0, 1], [0, 1], linestyle="--")

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)

        if hasattr(pipe.named_steps["model"], "predict_proba"):
            prob = pipe.predict_proba(X_test)[:, 1]
        else:
            scores = pipe.decision_function(X_test)
            prob = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

    ax.set_title("ROC Eğrisi (Test Seti Üzerinde)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(alpha=0.2)
    st.pyplot(fig)


def ensure_patients_csv(path="patients.csv"):
    if not os.path.exists(path):
        df0 = pd.DataFrame(columns=["tarih_saat", "hasta_adi", "tahmin", "kbh_olasilik_yuzde", "risk_seviyesi"])
        df0.to_csv(path, index=False)


def append_patient_record(record: dict, path="patients.csv"):
    ensure_patients_csv(path)
    df0 = pd.read_csv(path)
    df0 = pd.concat([df0, pd.DataFrame([record])], ignore_index=True)
    df0.to_csv(path, index=False)


def load_patients(path="patients.csv") -> pd.DataFrame:
    ensure_patients_csv(path)
    return pd.read_csv(path)


def risk_level_from_prob(p: float) -> str:
    if p >= 0.70:
        return "Yüksek"
    if p >= 0.40:
        return "Orta"
    return "Düşük"


# =========================
# Sidebar
# =========================
st.sidebar.title("Menü")
sunum_modu = st.sidebar.toggle("Sunum Modu", value=True, help="Sunumda ayarları kilitler")

page = st.sidebar.radio("Sayfa", ["Ana Sayfa", "Modelleme & Grafikler", "Tek Hasta Tahmini"], index=0)

st.sidebar.markdown("---")
st.sidebar.markdown("### Ön İşleme Ayarları")
missing_strategy = st.sidebar.selectbox("Eksik değer doldurma", ["Ortalama (mean)", "Medyan (median)"], index=0, disabled=sunum_modu)
scaling = st.sidebar.selectbox("Ölçekleme", ["Yok", "StandardScaler", "MinMaxScaler"], index=1, disabled=sunum_modu)
outlier_p = st.sidebar.slider("Aykırı değer kırpma (%)", 0, 10, 2, 1, disabled=sunum_modu)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Ayarları")
cv_folds = st.sidebar.slider("CV Fold", 2, 5, 3, disabled=sunum_modu)
knn_k = st.sidebar.slider("KNN k", 3, 21, 5, step=2, disabled=sunum_modu)
rf_trees = st.sidebar.slider("RF Ağaç Sayısı", 50, 200, 100, step=50, disabled=sunum_modu)
svc_c = st.sidebar.slider("SVM C", 0.1, 5.0, 1.0, step=0.1, disabled=sunum_modu)

st.sidebar.markdown("---")
st.sidebar.info("Not: Bu çıktı teşhis değildir; karar destek amaçlıdır.")


# =========================
# Veri Yükle & Hazırla
# =========================
dataset_path = find_dataset_path()
if dataset_path is None:
    st.error("ckd.csv bulunamadı. Lütfen aynı klasöre kopyala veya data/ckd.csv olarak ekle.")
    st.stop()

df_raw = load_raw_df(dataset_path)
df = normalize_columns(df_raw)

if "class" not in df.columns:
    possible = [c for c in df.columns if "class" in c]
    if possible:
        df = df.rename(columns={possible[0]: "class"})
    else:
        st.error("Veri setinde 'class' sütunu bulunamadı.")
        st.stop()

for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]):
        df[c] = clean_string_col(df[c])

y = to_binary_class(df["class"])
df_feat = df.drop(columns=["class"])

# Temizlik sonrası sayısal-kategorik ayrımı
numeric_cols, cat_cols = split_feature_types(df_feat)
df_feat = cast_numeric(df_feat, numeric_cols)
X_full = df_feat.copy()

preprocessor = build_preprocessor(numeric_cols, cat_cols, missing_strategy, scaling, outlier_p)
models = get_models(knn_k, rf_trees, svc_c)


# =========================
# Demo verileri
# =========================
DEMO_CKD = {
    "age": 58, "bp": 90, "sg": 1.010, "al": 3, "su": 2,
    "bgr": 180, "bu": 80, "sc": 4.2, "sod": 128, "pot": 5.8,
    "hemo": 9.5, "pcv": 28, "wc": 12000, "rc": 3.2,
    "rbc": "abnormal", "pc": "abnormal", "pcc": "present", "ba": "present",
    "htn": "yes", "dm": "yes", "cad": "yes",
    "appet": "poor", "pe": "yes", "ane": "yes"
}

DEMO_NOTCKD = {
    "age": 35, "bp": 75, "sg": 1.020, "al": 0, "su": 0,
    "bgr": 95, "bu": 18, "sc": 0.9, "sod": 140, "pot": 4.2,
    "hemo": 14.0, "pcv": 42, "wc": 8000, "rc": 5.0,
    "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
    "htn": "no", "dm": "no", "cad": "no",
    "appet": "good", "pe": "no", "ane": "no"
}


def default_numeric_value(col: str) -> float:
    s = X_full[col]
    m = np.nanmean(s.values.astype(float))
    return float(m) if np.isfinite(m) else 0.0


def default_cat_value(col: str) -> str:
    s = X_full[col].dropna()
    if len(s) == 0:
        return ""
    mode = s.mode()
    return str(mode.iloc[0]) if len(mode) else str(s.iloc[0])


def init_inputs_in_session():
    # numeric string inputlar için
    for c in numeric_cols:
        key = f"in_{c}"
        if key not in st.session_state:
            if c in X_full.columns:
                st.session_state[key] = ""  # boş kalsın, placeholder gözüksün
    for c in cat_cols:
        key = f"in_{c}"
        if key not in st.session_state:
            if c in X_full.columns:
                st.session_state[key] = str(default_cat_value(c))


def apply_demo(demo: dict):
    for c in numeric_cols:
        if c in demo:
            st.session_state[f"in_{c}"] = str(demo[c])
    for c in cat_cols:
        if c in demo:
            st.session_state[f"in_{c}"] = str(demo[c])


def build_one_row_from_session() -> dict:
    one = {}
    for c in numeric_cols:
        default = default_numeric_value(c) if c in X_full.columns else 0.0
        raw = st.session_state.get(f"in_{c}", "")
        one[c] = parse_float_or_default(raw, default)
    for c in cat_cols:
        one[c] = str(st.session_state.get(f"in_{c}", default_cat_value(c)))
    return one


def run_prediction(hasta_adi: str):
    best_pipe, best_name, _metrics_df = pick_best_model_and_fit(X_full, y, preprocessor, models, cv_folds)

    one = build_one_row_from_session()
    X_one = pd.DataFrame([one])

    pred = int(best_pipe.predict(X_one)[0])

    if hasattr(best_pipe.named_steps["model"], "predict_proba"):
        prob = float(best_pipe.predict_proba(X_one)[0, 1])
    else:
        score = float(best_pipe.decision_function(X_one)[0])
        prob = 1 / (1 + np.exp(-score))

    risk = risk_level_from_prob(prob)

    st.session_state["last_result"] = {"model": best_name, "pred": pred, "prob": prob, "risk": risk}

    rec = {
        "tarih_saat": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hasta_adi": hasta_adi.strip(),
        "tahmin": pred,
        "kbh_olasilik_yuzde": round(prob * 100, 2),
        "risk_seviyesi": risk,
    }
    append_patient_record(rec)


# =========================
# Sayfalar
# =========================
if page == "Ana Sayfa":
    st.title("KBH (CKD) Tahmin Sistemi")
    st.write("Bu uygulama, CKD veri seti üzerinde modelleri karşılaştırır ve tek hasta girdisiyle tahmin üretir.")

    st.markdown("### Veri Seti Özeti")
    st.write(f"Toplam kayıt: **{len(df)}**")
    st.write(f"Toplam sütun: **{df.shape[1]}** (24 özellik + class)")

    plot_class_distribution(y)

    st.markdown("### Hızlı Akış")
    st.write("1) Veri seti yüklenir ve temizlenir\n2) Modeller karşılaştırılır\n3) Tek hasta için tahmin üretilir\n4) Kayıt alınır (patients.csv)")

elif page == "Modelleme & Grafikler":
    st.title("Modelleme & Grafikler")

    st.markdown("### Model Karşılaştırma Tablosu")
    metrics_df = evaluate_models(X_full, y, preprocessor, models, cv_folds)
    st.dataframe(metrics_df.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1"]}))

    best_model_name = metrics_df.loc[0, "Model"]
    st.success(f"🏆 En iyi model (F1): {best_model_name}")

    st.markdown("### Metrik Grafiği")
    plot_metrics_bar(metrics_df)

    st.markdown("### ROC Eğrisi (Test Seti Üzerinde)")
    plot_roc_curves(X_full, y, preprocessor, models)

    st.markdown("### Confusion Matrix (En iyi model ile)")
    X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.25, stratify=y, random_state=42)
    best_pipe = Pipeline([("prep", preprocessor), ("model", models[best_model_name])])
    best_pipe.fit(X_train, y_train)
    y_pred = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["notckd(0)", "ckd(1)"])
    ax.set_yticklabels(["notckd(0)", "ckd(1)"])
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    st.pyplot(fig)

elif page == "Tek Hasta Tahmini":
    st.title("Tek Hasta Tahmini")
    init_inputs_in_session()

    st.markdown("### Hasta Bilgileri")
    hasta_adi = st.text_input("Hasta Adı", value=st.session_state.get("hasta_adi", ""))
    st.session_state["hasta_adi"] = hasta_adi

    st.markdown("### Demo Butonları")
    c1, c2, c3 = st.columns([1, 1, 2])

    with c1:
        if st.button("✅ CKD VAR DEMO"):
            apply_demo(DEMO_CKD)
            run_prediction(hasta_adi)

    with c2:
        if st.button("✅ CKD YOK DEMO"):
            apply_demo(DEMO_NOTCKD)
            run_prediction(hasta_adi)

    with c3:
        if st.button("🔍 Tahmin Et"):
            run_prediction(hasta_adi)

    st.markdown("---")

    # Form alanları
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Sayısal Değerler")
        for c in numeric_cols:
            if c in X_full.columns:
                ph = NUM_PLACEHOLDERS.get(c, "Örn: uygun değer")
                st.text_input(
                    label=c,
                    key=f"in_{c}",
                    placeholder=ph
                )

    with col2:
        st.markdown("#### Kategorik Değerler")
        for c in cat_cols:
            if c in X_full.columns:
                uniq = [u for u in X_full[c].dropna().unique().tolist() if str(u).strip() != ""]
                uniq = sorted(list(set(map(str, uniq))))
                if len(uniq) == 0:
                    st.text_input(label=c, key=f"in_{c}", placeholder="Örn: yes/no, normal/abnormal")
                else:
                    cur = str(st.session_state.get(f"in_{c}", default_cat_value(c)))
                    if cur and cur not in uniq:
                        uniq = [cur] + uniq
                    st.selectbox(
                        label=c,
                        options=uniq,
                        key=f"in_{c}",
                        format_func=tr_option_label
                    )

    st.markdown("---")
    st.markdown("## Tahmin Sonucu")

    if "last_result" in st.session_state and st.session_state["last_result"] is not None:
        r = st.session_state["last_result"]
        st.info(f"Seçilen Model: **{r['model']}**")
        st.write(f"Sonuç: **{'CKD(1)' if r['pred'] == 1 else 'notCKD(0)'}**")
        st.write(f"KBH Olasılık: **%{r['prob'] * 100:.2f}**")
        st.write(f"Risk Seviyesi: **{r['risk']}**")
        st.success("✅ Tahmin üretildi ve kayıt eklendi (patients.csv)")
    else:
        st.warning("Henüz tahmin yapılmadı. Demo butonlarından birine basabilir veya 'Tahmin Et' diyebilirsin.")

    st.markdown("---")
    st.markdown("### Kayıtlı Hastalar")
    st.dataframe(load_patients())


