import streamlit as st
import pandas as pd
import re
from itertools import combinations
from io import StringIO
from PIL import Image 
import pytesseract
import plotly.graph_objects as go
import plotly.express as px
from collections import defaultdict
from graphviz import Digraph


# Cấu hình Tesseract (uncomment và điều chỉnh theo hệ điều hành)
# Windows:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# Linux/Mac thường tự động tìm thấy
# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="Freequent Itemset", layout="wide")
st.title("📊 Tập Phổ biến (Frequent Itemset) và Luật Kết hợp (Association Rule)")

st.markdown("""
### Giới thiệu
Lý thuyết tập phổ biến (Frequent Itemset) được sử dụng để:
- Phân tích nhóm các mục thường xuyên xuất hiện cùng nhau
- Áp dụng khai thác luật kết hợp (Association Rule) để biết:
    - Phân tích hành vi
    - Hỗ trợ dự đoán xu hướng
    - Hỗ trợ ra quyết định
""")
# =========================
# UTILITY FUNCTIONS
# =========================
df = None
style = None

def detect_structure(df):
    """Phát hiện định dạng của dữ liệu"""
    if df.shape[1] > 1:
        values = df.iloc[:, 1:].astype(str).stack().unique()
        if set(values).issubset({"0", "1"}):
            return "matrix"
        else:
            return "rows2"

    elif df.shape[1] == 1:
        col = df.columns[0]
        values = df[col].astype(str).str.strip().tolist()
        row_pat = re.compile(r"^[A-Za-z]+\d+\s*\(.*\)$")
        if all(row_pat.match(v) for v in values):
            return "rows1"
    
    return "unknown"

def normalize_text(text: str) -> str:
    text = text.replace("¡", "i").replace("ii", "i1").replace("l", "i").replace(".", ",")
    text = re.sub(r"\b0(\d+)\(", r"o\1(", text)  # fix 01( → o1(
    text = re.sub(r"\b0([1-9])\b", r"o\1", text)  # fix 03 → o3
    
    # Special case: plain digits misread for item codes
    text = re.sub(r"\b1\b", "i1", text)
    text = re.sub(r"\b2\b", "i2", text)
    text = re.sub(r"\b3\b", "i3", text)
    text = re.sub(r"\b4\b", "i4", text)
    text = re.sub(r"\b5\b", "i5", text)
    text = re.sub(r"\b6\b", "i6", text)

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_clean_lines(ocr_df):
    valid = ocr_df[(ocr_df["conf"] > 0) & (ocr_df["text"].notnull())]
    lines = (
        valid.groupby("line_num")["text"]
        .apply(lambda x: " ".join(x.astype(str).str.strip()))
        .tolist()
    )
    return [line.strip() for line in lines if line.strip()]



def extract_data_from_image(img_file):
    """
    Trích xuất bảng dữ liệu từ OCR
    Trả về dataframe và style của data
    """
    try:
        img = Image.open(img_file)

        # Layout-aware OCR
        ocr_df = pytesseract.image_to_data(img, lang='vie+eng', output_type=pytesseract.Output.DATAFRAME)
        lines = extract_clean_lines(ocr_df)
        lines = [normalize_text(line) for line in lines]

        # --- Try rows1 format ---
        df_rows1 = pd.DataFrame(lines, columns=["line"])
        style = detect_structure(df_rows1)
        if style == "rows1" and lines:
            st.success("✅ Dữ liệu dạng rows1")
            return df_rows1, style

        # --- Try rows2 format ---
        try:
            # Remove header line if present
            if lines and ("Mã hàng" in lines[0] or "Đơn hàng" in lines[0]):
                lines = lines[1:]

            if lines and re.match(r"^i\d+", lines[0].strip()):
                raise ValueError("Looks like matrix header, skip rows2")

            df_rows2 = pd.DataFrame([line.split() for line in lines], columns=["Mã hóa đơn", "Mã hàng"])
            df_rows2 = df_rows2.map(lambda x: x.strip())

            style = detect_structure(df_rows2)
            if style == "rows2":
                st.success("✅ Dữ liệu dạng rows2")
                return df_rows2, style
        except Exception as e:
            pass

        # --- No matrix format ---
        # --- If none matched ---
        st.error("❌ Không nhận diện được định dạng dữ liệu.")
        return None, "unknown"

    except Exception as e:
        st.error(f"Lỗi OCR: {str(e)}")
        return None, "error"

    
    
def get_rows_from_matrix(data):
    """Tạo ra dòng dữ liệu từ ma trận"""
    n = len(next(iter(data.values())))  # number of rows
    rows = []
    for idx in range(n):
        row = {col for col, values in data.items() if values[idx] == 1}
        rows.append(row)
    return [{item.strip() for item in r} for r in rows]

def get_rows_from_rows1(df):
    """Tạo ra dòng dữ liệu từ dòng dữ liệu dạng rows1"""
    rows = []
    for line in df["line"]:
        m = re.match(r"^[A-Za-z]+\d+\((.*?)\)$", line.strip())
        if m:
            items = {s.strip() for s in m.group(1).split(",")}
            rows.append(items)
            
    return rows

def get_rows_from_rows2(df):
    """Tạo ra dòng dữ liệu từ dòng dữ liệu dạng rows2"""
    return list(df.groupby(df.columns[0])[df.columns[1]].apply(set))

    
def get_matrix(data):
    """Tạo ra ma trận từ dòng dữ liệu"""
    items = sorted({i.strip() for row in data for i in row})
    matrix = {item: [] for item in items}
    for row in data:
        clean_row = {i.strip() for i in row}
        for item in items:
            matrix[item].append(1 if item in clean_row else 0)
    
    return matrix

def create_matrix_dataframe(data, index_labels=None):
    """Tạo ma trận từ dataframe dạng rows"""
    matrix = get_matrix(data)
    n_rows = len(next(iter(matrix.values())))
    # Use provided transaction labels; fallback to o1..oN
    if index_labels is None:
        index_labels = [f"o{i+1}" for i in range(n_rows)]
    df = pd.DataFrame(matrix, index=index_labels)
    return df

def recover_rows2_header_as_data(df):
    """Lấy dòng đầu tiên làm dữ liệu trong rows2"""
    # Build the missing first row from current column names
    first_row = pd.DataFrame([[df.columns[0], df.columns[1]]], columns=df.columns)
    # Prepend it to the DataFrame
    df_fixed = pd.concat([first_row, df], ignore_index=True)
    # Rename columns to canonical names
    df_fixed.columns = ["object", "item"]
    # Strip whitespace
    df_fixed["object"] = df_fixed["object"].astype(str).str.strip()
    df_fixed["item"]   = df_fixed["item"].astype(str).str.strip()
    return df_fixed

# =========================
# DATA INPUT
# =========================
st.header("📂 Nhập dữ liệu")

input_method = st.radio(
    "Chọn phương thức nhập liệu:",
    ["CSV Upload", "OCR từ ảnh", "Nhập thủ công"],
    horizontal= True
)



# ====== CSV Upload ======
if input_method == "CSV Upload":
    csv_file = st.file_uploader("📁 Chọn file CSV", type=["csv"], key="csv_uploader")
    
    if csv_file:
        try:
            # Try matrix style
            df = pd.read_csv(csv_file)
            style = detect_structure(df)
            st.success("✅ Đã tải file CSV thành công!")
            if style == "matrix":
                st.success("✅ Dữ liệu dạng matrix")
            elif style == "rows2":
                st.success("✅ Dữ liệu dạng rows2")
                
        except Exception as e:
            # Fallback: rows style
            csv_file.seek(0)
            df = pd.read_table(csv_file, header=None, names=["line"])
            style = detect_structure(df)
            if style == "rows1":
                st.success("✅ Đã tải file CSV thành công!")
                st.success("✅ Dữ liệu dạng rows1")
            else:
                st.error(f"❌ Lỗi khi đọc file CSV: {str(e)}")


# ====== OCR từ ảnh ======
if input_method == "OCR từ ảnh":
    st.info("📸 Upload ảnh chứa bảng dữ liệu. Đảm bảo ảnh rõ nét, và theo 2 dạng dữ liệu sau.")
    st.code("""   Dạng rows1           |      Dạng rows2
o1(i1, i2, i3, i4)      |    Mã ..., Mã...
o2(i1, i2, i3)          |        o1, i2
o3(i2, i3, i4, i5, i6)  |        o2, i3
o4(i1, i2, i4, i5, i6)  |        o2, i4""")
    
    file = st.file_uploader("Upload ảnh (PNG, JPG)", type=["png", "jpg", "jpeg"], key="img_uploader")
    
    if file:
        col1, col2 = st.columns([1, 2])
        with col1: 
            st.image(file, caption="Ảnh đã upload", width="stretch")
        
        with col2:
            if st.button("🔍 Thực hiện OCR", key="ocr_button"):
                with st.spinner("Đang xử lý OCR..."):
                    df, style = extract_data_from_image(file)
                    
                    if df is not None:
                        st.success("✅ OCR thành công!")
                    else:
                        st.error("❌ OCR thất bại! Vui lòng thử lại với ảnh rõ hơn hoặc sử dụng phương thức khác.")

# ====== Nhập thủ công ======
if input_method == "Nhập thủ công":
    st.info("✍️ Nhập dữ liệu theo 3 dạng ví dụ bên dưới.")
    
    st.write("**Ví dụ format (3 dạng format):**")
    st.code("""_, i1, i2, i3, i4 | o1(i1, i2, i3, i4)    | o1, i1
o1, 1, 0, 1, 1    | o2(i1, i2, i3)        | o1, i2
o2, 0, 0, 1, 2    | o3(i2, i3, i4, i5, i6)| o2, i3
o3, 1, 1, 1, 1    | o4(i1, i2, i4, i5, i6)| o2, i4""")
    
    manual_input = st.text_area(
        "Nhập dữ liệu",
        height=200,
        placeholder="_, i1, i2, i3, i4, i5, i6 (i là các items)\no1, 1, 1, 1, 1, 0, 0\no2, 1, 1, 1, 0, 0, 0...(o là các tập chứa i)\n|HOẶC|\no1(i1, i2, i3, i4)\no2(i1, i2, i3)...\n|HOẶC|\no1, i1\no1, i3\no2, i4\no3, i2..."
    )
    
    if manual_input.strip():
        try:
            df = pd.read_csv(StringIO(manual_input))
            style = detect_structure(df)
            print(df)
            if style == 'rows2':
                df = pd.read_csv(StringIO(manual_input), header=None, names=["Mã hóa đơn","Mã hàng"])
            st.success("✅ Đã nhập dữ liệu thành công!")
            if style == "matrix":
                st.success("✅ Dữ liệu dạng matrix")
            elif style == "rows2":
                st.success("✅ Dữ liệu dạng rows2")
        except Exception as e:
            df = pd.read_table(StringIO(manual_input), header=None, names=["line"])
            style = detect_structure(df)
            if style == "rows1":
                st.success("✅ Đã nhập dữ liệu thành công!")
                st.success("✅ Dữ liệu dạng rows1")
            else:
                st.error(f"❌ Lỗi format dữ liệu: {str(e)}")

st.sidebar.subheader("✍️ Nhập ngưỡng Minimum support")
input_minsupp = st.sidebar.slider(
    "Nhập ngưỡng Minsupp | Ngưỡng Minsupp mặc định là 0.4 | 0 <= minsupp <= 1",
    min_value=0.0,
    max_value=1.0,
    step=0.01,
    value=0.4
)

# Thêm ô nhập trực tiếp số
input_minsupp = st.sidebar.number_input(
    "Hoặc nhập trực tiếp Minsupp",
    min_value=0.0,
    max_value=1.0,
    step=0.01,
    value=input_minsupp
)

# Sidebar cho Minimum confidence
st.sidebar.subheader("✍️ Nhập ngưỡng Minimum confidence")
input_conf = st.sidebar.slider(
    "Nhập ngưỡng Minconf | Ngưỡng Minconf mặc định là 0.7 | 0 <= minconf <= 1",
    min_value=0.0,
    max_value=1.0,
    step=0.01,
    value=0.7
)

# Thêm ô nhập trực tiếp số
input_conf = st.sidebar.number_input(
    "Hoặc nhập trực tiếp Minconf",
    min_value=0.0,
    max_value=1.0,
    step=0.01,
    value=input_conf
)

            
# =========================
# FREQUENT ITEMSET AND ASSCOCIATION RULE FUNCTIONS
# =========================
def support_count(itemset, data):
    """Đếm các ứng cử viên trong data"""
    return sum(1 for i in data if itemset.issubset(i))

def support(itemset, data):
    """Tính support cho các thành viên trong itemset"""
    return support_count(itemset, data) / len(data)
    
    
def generate_candidates(prevList, k):
    """Tạo ứng cử viên có số lượng k phần tử"""
    items = set()
    prevList = list(prevList)
    for i in range(len(prevList)):
        for j in range(i+1, len(prevList)):
            union = prevList[i] | prevList[j]
            if len(union) == k:
                # subsets are from union, check if subsets in prevList
                requirements = all(frozenset(sub) in prevList for sub in combinations(union, k-1))
                if requirements:
                    items.add(frozenset(union))

    return items           

def find_frequent(data:list, min_support=input_minsupp):
    """Tìm các tập phổ biến"""
    Result = []
    
    # Lấy các tập 1 phần tử từ dữ liệu dòng
    items = sorted({item for row in data for item in row})
    r1 = {frozenset([i]) : support(frozenset([i]),data) for i in items}
    r1 = {item: sp for item, sp in r1.items() if sp >=  min_support}

    if not r1:
        return
    Result.append(r1)
    
    k = 2
    prevList = set(r1.keys())
    while prevList:
        currentList = generate_candidates(prevList, k)
        roundR = {}
        for item in currentList:
            s = support(item, data)
            if s >= min_support:
                roundR[item] = s
        if not roundR:
            break
        
        Result.append(roundR)
        prevList = set(roundR.keys())
        k += 1

    return Result
        
def find_max_frequent_itemset(result:list):
    """Tìm các tập phổ biến tối đại"""
    maxFreItem = []
    all_itemsets = {itemset: support for group in result for itemset, support in group.items()}
    
    for itemset in all_itemsets.keys():
        is_subset = any(itemset < other for other in all_itemsets.keys() if itemset != other)
        if not is_subset:
            maxFreItem.append({itemset : all_itemsets[itemset]})
    
    return maxFreItem

def generate_association_rules(max_itemset:list, data, min_conf=input_conf, min_lift=None):
    """Tìm ra các luật lệ kết hợp từ các cặp phổ biến tối đại"""
    rules = []
    for group in max_itemset:
        for itemset, sup_xy in group.items():
            if len(itemset) < 2:
                continue
            
            items = list(itemset)
            for i in range(1, len(items)):
                for x_tuple in combinations(items, i):
                    x = frozenset(x_tuple)
                    y = itemset - x
                    if not y:
                        continue
                    
                    sup_x = support(x, data)
                    sup_y = support(y, data)
                    
                    conf = sup_xy / sup_x if sup_x > 0 else 0.0
                    lift = sup_xy / sup_y if sup_y > 0 else 0.0
                    
                    if conf >= min_conf and (min_lift is None or lift >= min_lift):
                        rules.append({
                            "X": x,
                            "Y": y,
                            "conf": conf,
                            "lift": lift
                        })
            
    return rules

# =========================
# DISPLAY FUNCTIONS
# =========================
def group_frequent_itemsets(result):
    """Nhóm kết quả theo số phần tử"""
    grouped = defaultdict(list)
    for itemset, supp in result.items():
        grouped[len(itemset)].append((set(itemset), supp))
    return dict(sorted(grouped.items()))

def format_itemset(itemset):
    """Định dạng xuất dữ liệu của từng tập phổ biến ra UI"""
    return "{" + ",".join(sorted(itemset)) + "}"

def show_result(result: list):
    """Xuất tất cả các tập phổ biến ra UI"""

    # ✅ GỘP list[dict] → dict
    merged = {}
    for level in result:
        merged.update(level)

    grouped_sets = group_frequent_itemsets(merged)

    for k, itemsets in grouped_sets.items():
        st.markdown(f"##### 🔹 Các tập phổ biến có **{k} phần tử**")

        line = []
        for items, supp in itemsets:
            # dùng HTML span để tăng kích thước chữ, không xuống dòng
            line.append(f"<span style='font-size:40px; font-weight:bold; color:black'>{format_itemset(items)}</span>")

        st.markdown(", ".join(line), unsafe_allow_html=True)

def show_result1(result: list):
    """Xuất tất cả các tập phổ biến tối đại ra UI"""

    # ✅ GỘP list[dict] → dict
    merged = {}
    for group in result:
        merged.update(group)

    # ✅ Nhóm theo số phần tử
    grouped_sets = group_frequent_itemsets(merged)

    for k, itemsets in grouped_sets.items():
        st.markdown(f"##### 🔹 Các tập phổ biến tối đại có **{k} phần tử**")

        line = []
        for items, supp in itemsets:
            # hiển thị to, đậm, kèm support
            line.append(
                f"<span style='font-size:40px; font-weight:bold;color:black'>{format_itemset(items)}</span>"
                f" <span style='font-size:20px;'>(supp={supp:.2f})</span>"
            )

        st.markdown(", ".join(line), unsafe_allow_html=True)




def show_rules(rules:list):
    """Xuất các luật kết hợp ra UI (style lớn – đậm – rõ ràng)"""

    if not rules:
        st.info("⚠️ Không có luật kết hợp nào thỏa ngưỡng.")
        return

    for r in rules:
        rule_html = f"""
        <div style="margin-bottom:12px;">
            <span style="font-size:40px; font-weight:bold; color:#1f77b4;">
                {format_itemset(r['X'])}
            </span>
            <span style="font-size:26px; font-weight:bold; margin:0 10px;">
                →
            </span>
            <span style="font-size:40px; font-weight:bold; color:#d62728;">
                {format_itemset(r['Y'])}
            </span> 
            <span style="font-size:20px; color:#333;">
            &nbsp;&nbsp;&nbsp;| &nbsp;&nbsp;&nbsp;(conf = {r['conf']:.2f} , lift = {r['lift']:.2f})
            </span>
        </div>
        """

        st.markdown(rule_html, unsafe_allow_html=True)

def visualize_itemsets(itemsets, max_itemsets):
    """Vẽ sơ đồ các tập phổ biến"""
    # Flatten all itemsets
    all_sets = {}
    for level in itemsets:
        all_sets.update(level)

    labels = []
    node_colors = []
    set_to_index = {}
    supports = []

    for s, support in all_sets.items():
        # Short label: only items
        label = ",".join(sorted(s))
        labels.append(label)
        supports.append(f"{support:.2f}")
        set_to_index[s] = len(labels) - 1

        # Highlight max itemsets
        if any(s == list(m.keys())[0] for m in max_itemsets):
            node_colors.append("crimson")
        else:
            node_colors.append("lightblue")

    # Build edges: connect each itemset to its immediate subsets
    sources, targets, values = [], [], []
    for s, support in all_sets.items():
        if len(s) > 1:
            for elem in s:
                subset = frozenset(s - {elem})
                if subset in all_sets:
                    sources.append(set_to_index[s])
                    targets.append(set_to_index[subset])
                    values.append(support)

    # Create Sankey diagram
    fig = go.Figure(data=[go.Sankey(
        orientation="v",  # top-down layout
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=labels,
            color=node_colors,
            customdata=supports,
            hovertemplate="%{label}<br>Support: %{customdata}<extra></extra>"
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values
        )
    )])

    fig.update_layout(
        title_text="Frequent Itemsets Hierarchy",
        font=dict(size=16, color="black", family="Arial Bold"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=700
    )

    return fig

def draw_itemset_graphviz(itemsets, max_itemsets):
    """
    Vẽ sơ đồ phân cấp các tập phổ biến theo phong cách Graphviz
    """

    # Gộp tất cả itemsets
    all_sets = {}
    for level in itemsets:
        all_sets.update(level)

    dot = Digraph(format="png")
    dot.attr(rankdir="TB", bgcolor="white")

    pastel_colors = ["#BBDEFB", "#C8E6C9", "#FFF9C4", "#D1C4E9"]
    node_ids = {}
    counter = 0

    def get_node_id(s):
        nonlocal counter
        if s not in node_ids:
            node_ids[s] = f"n{counter}"
            counter += 1
        return node_ids[s]

    # Tập maximal
    maximal_sets = {list(m.keys())[0] for m in max_itemsets}

    # 1️⃣ Vẽ node
    for s, support in all_sets.items():
        nid = get_node_id(s)
        label = f"{{{','.join(sorted(s))}}}\n(supp={support:.2f})"

        level = len(s) - 1
        fill = pastel_colors[level] if level < len(pastel_colors) else pastel_colors[-1]

        if s in maximal_sets:
            dot.node(
                nid, label,
                shape="box",
                style="filled",
                fillcolor="#FFCDD2",
                color="crimson",
                fontname="Courier New",
                fontsize="12"
            )
        else:
            dot.node(
                nid, label,
                shape="ellipse",
                style="filled",
                fillcolor=fill,
                color="gray",
                fontname="Courier New",
                fontsize="11"
            )

    # 2️⃣ Vẽ cạnh: tập lớn → tập con trực tiếp
    for s in all_sets:
        if len(s) > 1:
            for elem in s:
                subset = frozenset(s - {elem})
                if subset in all_sets:
                    dot.edge(
                        get_node_id(s),
                        get_node_id(subset),
                        color="gray"
                    )

    return dot

def build_matrix_for_itemsets(rows, itemsets):
    """Tạo dataframe ma trận cho danh sách itemset"""
    data = []
    for idx, row in enumerate(rows):
        record = {}
        for it in itemsets:
            record[format_itemset(it)] = 1 if it.issubset(row) else 0
        data.append(record)

    df = pd.DataFrame(data)
    df.index = [f"o{i+1}" for i in range(len(rows))]
    return df

def find_frequent1(data: list, min_support=input_minsupp):
    """
    Apriori có giải thích từng bước:
    - In tập ứng cử
    - Vẽ ma trận
    - Tính support từng tập
    """

    Result = []
    n = len(data)

    st.markdown("## 🧠 Thuật toán Apriori – Diễn giải từng bước")

    # =========================
    # 🔹 BƯỚC 1: 1-ITEMSET
    # =========================
    st.markdown("### 🔹 Bước 1: Sinh các tập có **1 phần tử**")

    items = sorted({item for row in data for item in row})
    c1 = [frozenset([i]) for i in items]

    st.markdown("**📌 Các tập ứng cử C₁:**")
    st.markdown(", ".join(f"`{format_itemset(i)}`" for i in c1))

    # Ma trận
    st.markdown("**📊 Ma trận nhị phân cho C₁:**")
    df_c1 = build_matrix_for_itemsets(data, c1)
    st.dataframe(df_c1)

    # Tính support
    l1 = {}
    st.markdown("**✍️ Tính support:**")

    for it in c1:
        count = support_count(it, data)
        sup = count / n
        status = "✅ phổ biến" if sup >= min_support else "❌ không phổ biến"

        st.markdown(
            f"- `{format_itemset(it)}` = {count} / {n} = **{sup:.2f}** → {status}"
        )

        if sup >= min_support:
            l1[it] = sup

    if not l1:
        st.warning("⚠️ Không có tập phổ biến nào ở bước 1")
        return []

    Result.append(l1)

    # =========================
    # 🔁 CÁC BƯỚC k ≥ 2
    # =========================
    k = 2
    prevList = set(l1.keys())

    while prevList:
        st.markdown(f"### 🔹 Bước {k}: Sinh các tập có **{k} phần tử**")

        # Sinh ứng cử
        candidates = generate_candidates(prevList, k)
        if not candidates:
            st.info("⛔ Không sinh được tập ứng cử mới → dừng")
            break

        st.markdown("**📌 Các tập ứng cử:**")
        st.markdown(", ".join(f"`{format_itemset(i)}`" for i in candidates))

        # Ma trận
        st.markdown("**📊 Ma trận nhị phân:**")
        df_ck = build_matrix_for_itemsets(data, candidates)
        st.dataframe(df_ck)

        # Tính support
        lk = {}
        st.markdown("**✍️ Tính support:**")

        for it in candidates:
            count = support_count(it, data)
            sup = count / n
            status = "✅ phổ biến" if sup >= min_support else "❌ không phổ biến"

            st.markdown(
                f"- `{format_itemset(it)}` = {count} / {n} = **{sup:.2f}** → {status}"
            )

            if sup >= min_support:
                lk[it] = sup

        if not lk:
            st.info("⛔ Không còn tập phổ biến → dừng thuật toán")
            break

        Result.append(lk)
        prevList = set(lk.keys())
        k += 1

    st.success("✅ Hoàn thành thuật toán Apriori")
    return Result

def generate_association_rules1(
    max_itemset: list,
    data: list,
    min_conf: float,
    min_lift=None
):
    """
    Sinh luật kết hợp kèm giải thích từng bước:
    - Liệt kê luật
    - Tính support(X), support(Y), support(X∪Y)
    - Tính confidence, lift
    - Kết luận đạt / không đạt
    """

    rules = []
    n = len(data)

    st.markdown("## 🧠 Sinh luật kết hợp – Giải thích từng bước")

    for group in max_itemset:
        for itemset, sup_xy in group.items():

            if len(itemset) < 2:
                continue

            st.markdown(
                f"### 🔹 Xét tập phổ biến tối đại: **{format_itemset(itemset)}**"
            )
            st.markdown(
                f"- Support({format_itemset(itemset)}) = **{sup_xy:.2f}**"
            )

            items = list(itemset)

            for i in range(1, len(items)):
                for x_tuple in combinations(items, i):
                    X = frozenset(x_tuple)
                    Y = itemset - X

                    if not Y:
                        continue

                    sup_x = support(X, data)
                    sup_y = support(Y, data)

                    conf = sup_xy / sup_x if sup_x > 0 else 0
                    lift = sup_xy / sup_y if sup_y > 0 else 0

                    # ==== HIỂN THỊ DIỄN GIẢI ====
                    st.markdown(
                        f"""
                        **Luật:** `{format_itemset(X)} → {format_itemset(Y)}`
                        - supp(X ∪ Y) = {sup_xy:.2f}
                        - supp(X) = {sup_x:.2f}
                        - supp(Y) = {sup_y:.2f}

                        👉 **conf** = {sup_xy:.2f} / {sup_x:.2f} = **{conf:.2f}**  
                        👉 **lift** = {sup_xy:.2f} / {sup_y:.2f} = **{lift:.2f}**
                        """
                    )

                    # ==== KIỂM TRA NGƯỠNG ====
                    if conf >= min_conf and (min_lift is None or lift >= min_lift):
                        st.success("✅ Luật thỏa ngưỡng → ĐƯỢC CHẤP NHẬN")

                        rules.append({
                            "X": X,
                            "Y": Y,
                            "conf": conf,
                            "lift": lift
                        })
                    else:
                        st.error("❌ Luật KHÔNG thỏa ngưỡng → BỊ LOẠI")

                    st.markdown("---")

    st.success("🎯 Hoàn thành sinh luật kết hợp")
    return rules
# =========================
# SOLUTION DISPLAY
# =========================            
if df is not None:
    # st.header("📌 Kết quả")
    # st.markdown("""## 📈 Ma trận nhị phân""")
    style = detect_structure(df)
    rows = []
    if (style == "matrix"):
        first_col_name = df.columns[0]
        df_items = df.set_index(first_col_name)
        # st.table(df_items)
        data = df_items.to_dict(orient='list')
        rows = get_rows_from_matrix(data)
    
    if (style == "rows1"):
        rows = get_rows_from_rows1(df)
        df_items = create_matrix_dataframe(rows)
        # st.table(df_items)
    
    if (style == "rows2"):
        # df = recover_rows2_header_as_data(df)
        rows = get_rows_from_rows2(df)
        df_items = create_matrix_dataframe(rows)
        # st.table(df_items)
            
    if rows:
        result = find_frequent(rows)
        st.title(f"""📌 Các tập phổ biến thỏa ngưỡng minsupp={input_minsupp}""")
        show_result(result)
        with st.expander("🧠 Xem chi tiết thuật toán Apriori từng bước", expanded=False):
            explain_result = find_frequent1(rows, input_minsupp)
        
        st.title(f"""🏆 Các tập phổ biến tối đại thỏa ngưỡng minsupp={input_minsupp}""")
        max_itemset = find_max_frequent_itemset(result)
        fig = visualize_itemsets(result, max_itemset)
        
        
        st.markdown("""### 📈 Biểu đồ các tập phổ biến""")
        dot = draw_itemset_graphviz(result, max_itemset)
        st.graphviz_chart(dot)
        with st.expander("🔽 Nhấn để xem / ẩn biểu đồ trace", expanded=False):
            st.plotly_chart(fig, width="stretch")

        st.markdown("""### 🗂️ Các tập phổ biến tối đại""")
        show_result1(max_itemset)
        
        st.title(f""" ⚖️ Luật kết hợp từ các tập phổ biến tối đại với ngưỡng mincof={input_conf}""")
        rules = generate_association_rules(max_itemset, rows)
        show_rules(rules)
        with st.expander("🧠 Xem chi tiết cách sinh luật kết hợp"):
            explain_rules = generate_association_rules1(
                max_itemset,
                rows,
                input_conf
            )
else:
    st.warning("⚠️  Vui lòng chọn phương thức nhập dữ liệu ở trên để bắt đầu")
    
    # Hiển thị ví dụ
    st.subheader("📝 Ví dụ định dạng dữ liệu")
    
    tab1, tab2, tab3 = st.tabs(["Định dạng CSV", "Hướng dẫn OCR", "Định dạng Nhập thủ công"])
    
    with tab1:
        st.write("**Có 3 dạng dữ liệu CSV**")
        st.write("*Dạng 1: Ma trận (Matrix)*")
        example_df1 = pd.DataFrame({
            'i1': ['1', '0', '0', '1', '1', '0'],
            'i2': ['0', '1', '1', '1', '1', '0'],
            'i3': ['1', '0', '1', '1', '1', '1'],
            'i4': ['1', '1', '0', '1', '1', '1'],
        })
        example_df1.index = [f"o{i+1}" for i in range(len(example_df1))]
        st.dataframe(example_df1)
        file_path = "pages/sample_for_testing/frequent_itemset/sample_matrix.csv"
        with open(file_path, "rb") as f:
            file_bytes = f.read()
        st.download_button(
            label="⬇️ Tải CSV mẫu Matrix",
            data=file_bytes,
            file_name="sample_data_matrix.csv",
            mime="text/csv"
        )
        
        st.write("*Dạng 2: Dòng 1 (Rows1)*")
        st.code("""o1(i1, i2, i3, i4)
o2(i1, i2, i3)
o3(i2, i3, i4, i5, i6)
o4(i1, i2, i4, i5, i6)
o5(i2, i4, i6)
o6(i1, i2, i4, i5, i6)""")
        
        file_path = "pages/sample_for_testing/frequent_itemset/sample_rows_1.csv"
        with open(file_path, "rb") as f:
            file_bytes = f.read()
        st.download_button(
            label="⬇️ Tải CSV mẫu Rows1",
            data=file_bytes,
            file_name="sample_data_rows1.csv",
            mime="text/csv"
        )
        
        st.write("*Dạng 3: Dòng 2 (Rows2)*")
        st.code("""Mã hóa đơn, Mã hàng
o1, i1
o1, i2
o1, i3
o2, i2
o2, i3
o2, i4""")
        
        file_path = "pages/sample_for_testing/frequent_itemset/sample_rows_2.csv"
        with open(file_path, "rb") as f:
            file_bytes = f.read()
        st.download_button(
            label="⬇️ Tải CSV mẫu Rows2",
            data=file_bytes,
            file_name="sample_data_rows2.csv",
            mime="text/csv"
        )
    
    with tab2:
        st.write("**📸 Hướng dẫn sử dụng OCR:**")
        st.markdown("""
        1. **Chụp/scan ảnh bảng dữ liệu** với các yêu cầu:
            - Ảnh rõ nét, không bị mờ
            - Bảng có đường kẻ rõ ràng
            - Font chữ đọc được (tránh chữ viết tay)
            - Hình ảnh cần đúng định dạng Rows1 và Rows2, dạng Ma trận không thể sử dụng được.

        2. **Upload ảnh** vào ứng dụng
        
        3. **Nhấn nút "Thực hiện OCR"**
        
        4. **Kiểm tra kết quả** - nếu OCR không chính xác, có thể:
            - Chụp lại ảnh với chất lượng tốt hơn
            - Sử dụng phương thức "Tải file CSV" hoặc "Nhập thủ công"

        **💡 Lưu ý:**
        - OCR hoạt động tốt nhất với ảnh chụp từ slide, PDF, hoặc bảng in
        - Tránh ảnh bị nghiêng, thiếu sáng, hoặc có nhiễu
        - Tesseract cần được cài đặt trên hệ thống máy tính
        """)
        
        st.write("*Dạng 1: Dòng 1 (Rows1)*")
        st.code("""o1(i1, i2, i3, i4)
o2(i1, i2, i3)
o3(i2, i3, i4, i5, i6)
o4(i1, i2, i4, i5, i6)
o5(i2, i4, i6)
o6(i1, i2, i4, i5, i6)""")
        file_path = "pages/sample_for_testing/frequent_itemset/OCR2.png"
        with open(file_path, "rb") as f:
            file_bytes = f.read()

        st.download_button(
            label="⬇️ Tải ảnh OCR mẫu Rows1",
            data=file_bytes,
            file_name="sample_OCR_rows1.png",   
            mime="image/png"              
        )
        
        st.write("*Dạng 2: Dòng 2 (Rows2)*")
        data = pd.DataFrame({
            "Mã hóa đơn": ["o1", "o1", "o1", "o2", "o2", "o2"],
            "Mã hàng": ["i1", "i2", "i3", "i2", "i3", "i4"]
        })
        st.table(data)

        file_path = "pages/sample_for_testing/frequent_itemset/OCR3.png"
        with open(file_path, "rb") as f:
            file_bytes = f.read()

        st.download_button(
            label="⬇️ Tải ảnh OCR mẫu Rows2",
            data=file_bytes,
            file_name="sample_OCR_rows2.png",   
            mime="image/png"              
        )

    
    with tab3:
        st.write("**Có 3 dạng dữ liệu CSV**")
        st.write("*Dạng 1: Ma trận (Matrix)*")
        code_snippet = """,i1, i2, i3, i4
o1, 1, 1, 1, 0
o2, 0, 1, 1, 1
o3, 0, 1, 1, 1
o4, 1, 1, 1, 0
o5, 0, 0, 1, 1"""
        st.code(code_snippet)


        
        st.write("*Dạng 2: Dòng 1 (Rows1)*")
        code_snippet1 = """o1(i1, i2, i3, i4)
o2(i1, i2, i3)
o3(i2, i3, i4, i5, i6)
o4(i1, i2, i4, i5, i6)
o5(i2, i4, i6)
o6(i1, i2, i4, i5, i6)"""
        st.code(code_snippet1)
        
        
        st.write("*Dạng 3: Dòng 2 (Rows2)*")
        code_snippet2 = """o1, i1
o1, i2
o1, i3
o2, i2
o2, i3
o2, i4
o3, i2
o3, i3
o3, i4
o4, i1
o4, i2
o4, i3
o5, i3
o5, i4"""
        st.code(code_snippet2)
        
    st.markdown("""
    ---
    **Giải thích:**
    - Các dữ liệu cần đúng **định dạng đã nêu** 
    - Các i là các **các phần tử** (Items) được đánh số i1, i2, i3... 
    - Các o là các **tập chứa** (Object) được đánh số o1, o2, o3...
    - Với dữ liệu **Nhập thủ công**, không nhập dòng tiêu đề như **Mã hàng, Đơn hàng** như trong tập tin CSV.
    """)
