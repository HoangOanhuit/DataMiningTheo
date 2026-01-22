import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import pytesseract
import plotly.express as px

# Nếu Windows: khai báo location Tesseract
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


pytesseract.pytesseract.tesseract_cmd = r"D:\Installed_Progams\tesseract\tesseract.exe"


# =====================================================
# OCR Converter
# =====================================================
import re
def extract_points_from_image(img):
    img = Image.open(img)
    text = pytesseract.image_to_string(img)
    
    rows = []
    
    # Regex tối ưu: Tìm kiếm {số, số} hoặc {số số} hoặc {số; số} 
    # với khoảng trắng linh hoạt
    regex = r"\{?\s*([0-9\.\-]+)\s*[,\s;]+\s*([0-9\.\-]+)\s*\}?"
    
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
            
        # Tìm kiếm theo regex mới. re.search sẽ tìm cặp số đầu tiên trong dòng.
        match = re.search(regex, line)
        
        if match:
            try:
                # Group 1 là x, Group 2 là y
                x, y = float(match.group(1)), float(match.group(2))
                rows.append([x, y])
            except ValueError:
                # Bỏ qua nếu không phải là số hợp lệ
                continue
    
    if not rows:
        return None
    
    df = pd.DataFrame(rows, columns=["x", "y"])
    return df

# =====================================================
# Euclidean distance
# =====================================================
def euclidean(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


# =====================================================
# Tính K-Means từng bước
# =====================================================
def kmeans_stepwise(X, k, init_centroids=None, max_iter=50):
    n = len(X)
    d = X.shape[1]

    if init_centroids is None:
        centroids = X[np.random.choice(n, k, replace=False)]
    else:
        centroids = init_centroids

    history = []

    for iteration in range(max_iter):
        # ---- Compute distance matrix ----
        distances = np.zeros((n, k))
        for i in range(n):
            for c in range(k):
                distances[i, c] = euclidean(X[i], centroids[c])

        # ---- Assignment ----
        U = np.zeros((n, k))
        labels = np.argmin(distances, axis=1)
        for i in range(n):
            U[i, labels[i]] = 1

        # ---- Save history ----
        history.append({
            "iteration": iteration,
            "distances": distances.copy(),
            "U": U.copy(),
            "centroids": centroids.copy()
        })

        # ---- Update centroids ----
        new_centroids = centroids.copy()
        for c in range(k):
            assigned = X[labels == c]
            if len(assigned) > 0:
                new_centroids[c] = assigned.mean(axis=0)

        # ---- Convergence test ----
        if np.allclose(new_centroids, centroids):
            history.append({
                "iteration": iteration + 1,
                "distances": distances.copy(),
                "U": U.copy(),
                "centroids": new_centroids.copy()
            })
            break

        centroids = new_centroids

    final_labels = labels
    return history, final_labels, centroids


# =====================================================
# STREAMLIT UI
# =====================================================
st.set_page_config(page_title="K-Means Stepwise", layout="wide")
st.title("📌 K-Means Clustering ")

# Input method
method = st.radio("Chọn kiểu nhập dữ liệu:",
                  ["Nhập tay", "OCR ảnh", "CSV upload"], horizontal=True)

df = None

# Manual input
if method == "Nhập tay":
    txt = st.text_area("Nhập dạng mỗi dòng: x y", "1 2\n2 3\n8 8\n9 9")
    try:
        df = pd.DataFrame([list(map(float, row.split())) for row in txt.split("\n")],
                          columns=["x", "y"])
    except:
        st.error("Sai định dạng!")

# OCR input
elif method == "OCR ảnh":
    img = st.file_uploader("Upload ảnh chứa tọa độ", type=["png", "jpg"])
    if img:
        df = extract_points_from_image(img)
        if df is None:
            st.error("OCR thất bại!")
        else:
            st.success("OCR thành công!")

# CSV input
elif method == "CSV upload":
    csv = st.file_uploader("Chọn file CSV", type=["csv"])
    if csv:
        df = pd.read_csv(csv).select_dtypes(include=[np.number])
        st.success("CSV đã load!")

if df is not None:

    st.subheader("📌 Dữ liệu đầu vào")
    df_display = df.copy()
    df_display.index = [f"x{i}" for i in range(1, len(df_display) + 1)]

    st.dataframe(df_display)

    k = st.slider("Chọn K", min(2, len(df)), min(10, len(df)), 2)


    init_centroids = None
    
use_u0 = st.checkbox("Tôi muốn nhập U₀ (ma trận nhị phân theo hàng = cụm)")

init_centroids = None
U0_matrix = None

if df is not None:
    X = df.values
    n = len(df)
else:
    st.warning("⚠️ Dữ liệu chưa hợp lệ. Vui lòng nhập tay, upload CSV hoặc OCR thành công.")
    st.stop() 

# Nếu user nhập U0
if use_u0:
    st.write("📌 Nhập U₀ – mỗi dòng là 1 cụm (c1, c2, ...), mỗi cột là điểm (x1, x2, ...)")
    st.write("Ví dụ với 2 cụm và 4 điểm:")
    st.code("1 0 0 0\n0 1 1 1")

    txt = st.text_area("Nhập U₀:")

    try:
        U0_raw = np.array([[int(v) for v in row.split()] for row in txt.split("\n") if row.strip()])

        if U0_raw.shape != (k, n):
            st.error(f"⚠️ U₀ phải có dạng ({k} hàng x {n} cột)")
        else:
            st.success("✔ U₀ hợp lệ!")

            # hiển thị lại như người nhập
            st.write("📌 U₀ bạn nhập (cụm → điểm):")
            st.dataframe(
                pd.DataFrame(
                    U0_raw,
                    index=[f"c{i+1}" for i in range(k)],
                    columns=[f"x{j+1}" for j in range(n)]
                )
            )

            # đổi sang n x k
            U0_matrix = U0_raw.T

            # tính centroids ban đầu
            init_centroids = []
            for c in range(k):
                assigned = X[U0_matrix[:, c] == 1]
                if len(assigned) > 0:
                    init_centroids.append(assigned.mean(axis=0))
                else:
                    init_centroids.append(df.sample(1).values[0])

            init_centroids = np.array(init_centroids)

    except:
        st.error("⚠️ U₀ không hợp lệ – chỉ dùng 0/1 cách nhau bởi khoảng trắng")

else:
    # ======= auto create U0 ==========
    st.info("⚙ Không nhập U₀ → hệ thống tự sinh")

    U0_matrix = np.zeros((n, k), dtype=int)

    for i in range(n):
        U0_matrix[i, np.random.randint(0, k)] = 1

    # hiển thị
    st.write("📌 U₀ tự sinh:")
    st.dataframe(
        pd.DataFrame(
            U0_matrix.T,
            index=[f"c{i+1}" for i in range(k)],
            columns=[f"x{j+1}" for j in range(n)]
        )
    )

    # tính centroids ban đầu
    init_centroids = []
    for c in range(k):
        assigned = X[U0_matrix[:, c] == 1]
        if len(assigned) > 0:
            init_centroids.append(assigned.mean(axis=0))
        else:
            init_centroids.append(df.sample(1).values[0])

    init_centroids = np.array(init_centroids)

# ========= Nút RUN đúng vị trí ===========
if st.button("⚙️ RUN"):
    history, labels, final_centroids = kmeans_stepwise(X, k, init_centroids)

    st.success("✔ Chạy xong K-Means")

    point_labels = [f"x{i + 1}" for i in range(n)]
    cluster_labels = [f"c{j + 1}" for j in range(k)]

    # ===== Hiển thị quá trình từng vòng =====
    for h in history:
        st.write(f"### 🔄 Iteration {h['iteration']}")

        st.write("📌 Distance matrix (Điểm → cụm)")
        st.dataframe(pd.DataFrame(h["distances"],
                                  index=point_labels,
                                  columns=cluster_labels))

        st.write("📌 U matrix")
        st.dataframe(pd.DataFrame(h["U"],
                                  index=point_labels,
                                  columns=cluster_labels))

        st.write("📌 Centroids")
        st.dataframe(pd.DataFrame(h["centroids"],
                                  index=cluster_labels,
                                  columns=df.columns))

        st.write("---")

    # ======= Visualization ==========
    df["Cluster"] = labels
    st.subheader("📊 Visualization")

    fig = px.scatter(
        df,
        x=df.columns[0],
        y=df.columns[1],
        color="Cluster",
        color_discrete_sequence=px.colors.qualitative.Bold,
        opacity=1.0  
    )
    fig.update_traces(marker=dict(size=12, line=dict(width=1, color="black")))

    fig.add_scatter(
        x=final_centroids[:, 0],
        y=final_centroids[:, 1],
        mode="markers+text",
        marker=dict(size=14, symbol="x"),
        text=[f"C{c + 1}" for c in range(k)],
        name="Centroids"
    )

    st.plotly_chart(fig, use_container_width=True)
