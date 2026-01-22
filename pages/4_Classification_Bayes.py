import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
from fractions import Fraction
import plotly.express as px

# =========================
# HÀM TIỆN ÍCH
# =========================
def to_fraction(number, max_denominator=100):
    if number == 1.0:
        return "1/1"
    if number == 0.0:
        return "0/1"
    try:
        frac = Fraction(number).limit_denominator(max_denominator)
        return f"{frac.numerator}/{frac.denominator}"
    except:
        return f"{number:.6f}"

def compute_feature_prob(X_encoded, y_encoded, encoder, class_labels, laplace=False):
    n_features = X_encoded.shape[1]
    n_classes = len(class_labels)
    feature_cond_prob = []
    for j in range(n_features):
        categories = encoder.categories_[j]
        n_cat = len(categories)
        prob_matrix = np.zeros((n_classes, n_cat), dtype=float)
        for c_idx in range(n_classes):
            rows = np.where(y_encoded == c_idx)[0]
            total = len(rows)
            col = X_encoded[rows, j] if total > 0 else np.array([])
            for k in range(n_cat):
                freq = np.sum(col == k)
                if laplace:
                    prob_matrix[c_idx, k] = (freq + 1) / (total + n_cat)
                else:
                    prob_matrix[c_idx, k] = freq / total if total > 0 else 0.0
        feature_cond_prob.append(prob_matrix)
    return feature_cond_prob

def compute_class_prior(y_encoded, class_labels, laplace=False):
    n_classes = len(class_labels)
    counts = np.bincount(y_encoded, minlength=n_classes)
    if laplace:
        counts = counts + 1
        total = np.sum(counts)
    else:
        total = np.sum(counts)
    return counts / total

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="Naive Bayes Step-by-Step", layout="wide")
st.title("📊 Naive Bayes ")

csv_file = st.file_uploader("Chọn file CSV", type=["csv"])
if csv_file:
    df = pd.read_csv(csv_file).apply(lambda c: c.astype(str).str.strip())
    st.subheader("Dữ liệu đầu vào")
    st.dataframe(df)

    target = st.selectbox("Chọn cột nhãn (target)", df.columns)
    X = df.drop(columns=[target])
    y = df[target]
    feature_names = X.columns.tolist()
    laplace = st.checkbox("Sử dụng Laplace smoothing?", value=False)

    encoder = OrdinalEncoder()
    X_encoded = encoder.fit_transform(X.values)
    cat = y.astype('category')
    y_encoded = cat.cat.codes.to_numpy()
    class_labels = list(cat.cat.categories)

    class_prior = compute_class_prior(y_encoded, class_labels, laplace)
    feature_cond_prob = compute_feature_prob(X_encoded, y_encoded, encoder, class_labels, laplace)

    # ----- Bảng P(C)
    st.subheader("📌 Xác suất lớp P(C)")
    df_prior = pd.DataFrame({
        "Lớp": class_labels,
        "P(C) phân số": [to_fraction(p) for p in class_prior],
        "P(C) decimal": [f"{p:.4f}" for p in class_prior]
    })
    st.dataframe(df_prior)

    # ----- Nhập dữ liệu kiểm tra
    st.subheader("📝 Nhập dữ liệu kiểm tra (ENTER để bỏ qua)")
    test_data = {}
    for j, feature in enumerate(feature_names):
        allowed = list(map(str, encoder.categories_[j]))
        val = st.text_input(f"{feature} ({', '.join(allowed)})", "")
        test_data[feature] = val.strip() if val.strip() != "" else None

    # ----- Tính P(C|X)
    if st.button("⚡ Tính P(C|X) từng bước"):
        # Bảng xác suất điều kiện P(Xj|C)
        st.subheader("🧮 Bảng xác suất điều kiện P(Xj|C) ")
        cond_table = pd.DataFrame(columns=class_labels)
        for j, feature in enumerate(feature_names):
            v = test_data[feature]
            if v is None:
                continue
            if v not in encoder.categories_[j]:
                st.warning(f"Giá trị '{v}' không tồn tại trong feature '{feature}'")
                continue
            row = {}
            idx = list(map(str, encoder.categories_[j])).index(v)
            for i, cls in enumerate(class_labels):
                p = feature_cond_prob[j][i][idx]
                row[cls] = f"{to_fraction(p)} → {p:.4f}"
            cond_table.loc[feature] = row
        st.dataframe(cond_table)

        # Posterior Step-by-Step
        st.subheader("🧮Bảng hậu nghiệm Posterior ")
        table_data = []
        posterior_values = []
        for i, label in enumerate(class_labels):
            row = {"Lớp": label}
            prod = class_prior[i]
            for j, feature in enumerate(feature_names):
                v = test_data[feature]
                if v is None or v not in encoder.categories_[j]:
                    p = 1.0
                    display = "Bỏ qua → 1.0"
                else:
                    idx = list(map(str, encoder.categories_[j])).index(v)
                    p = feature_cond_prob[j][i][idx]
                    display = f"{to_fraction(p)} → {p:.4f}"
                row[feature] = display
                prod *= p
            row["P(C)"] = f"{to_fraction(class_prior[i])} → {class_prior[i]:.4f}"
            posterior_values.append(prod)
            row["Tích từng bước"] = f"{prod:.4f}"
            table_data.append(row)

        posterior_values = np.array(posterior_values)
        posterior_values /= np.sum(posterior_values)
        for idx, label in enumerate(class_labels):
            table_data[idx]["Tích từng bước"] += f" (P hậu nghiệm: {posterior_values[idx]:.4f})"

        st.dataframe(pd.DataFrame(table_data))
        st.success(f"→ Dự đoán cuối cùng: {class_labels[np.argmax(posterior_values)]}")

        # ----- Biểu đồ trực quan Posterior
        st.subheader("📈 Posterior Probability Chart")
        df_chart = pd.DataFrame({
            "Lớp": class_labels,
            "Posterior Probability": posterior_values
        })
        fig = px.bar(df_chart, x="Lớp", y="Posterior Probability", text="Posterior Probability",
                    color="Lớp", color_discrete_sequence=px.colors.qualitative.Bold)
        fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        fig.update_layout(yaxis=dict(range=[0, 1]), uniformtext_minsize=8, uniformtext_mode='hide')
        st.plotly_chart(fig, use_container_width=True)
