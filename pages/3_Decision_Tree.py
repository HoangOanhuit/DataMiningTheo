import streamlit as st
import pandas as pd
import numpy as np
import random
from graphviz import Digraph
from PIL import Image
import pytesseract

# ================================
# CSS — TABLE HEADER GREY COLOR
# ================================
st.markdown("""
<style>
thead tr th {
    background-color: #e6e6e6 !important;
    color: black !important;
}
</style>
""", unsafe_allow_html=True)

# ================================
# Utility functions
# ================================
def entropy(column):
    vals, counts = np.unique(column, return_counts=True)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))

def gini(column):
    vals, counts = np.unique(column, return_counts=True)
    probs = counts / counts.sum()
    return float(1 - np.sum(probs**2))

def compute_gains(df, features, target):
    #Tính entropy tổng , vd E(S) = 0.94029
    total_ent = entropy(df[target])
    entropy_details = {}
    gain_table = {}
    weighted_entropy_table = {}
    
    # Duyệt từng thuộc tính vd Outlook
    for attr in features:
        # values: các giá trị thuộc tính, vd Sunny, Overcast, Rain là giá trị của Outlook
        values = df[attr].unique()
        weighted_ent = 0.0
        ent_detail = {}
        # Duyệt từng giá trị của thuộc tính. vd Sunny
        for v in values:
            # Lấy tập con có attr = v, vd Outlook = Sunny (5 dòng)
            subset = df[df[attr]==v]
            # Tính entropy của tập con
            e = entropy(subset[target])
            # ent_detail lưu chi tiết entropy từng giá trị của attr. vd Sunny: 0.97095, Overcast:0, Rain:0.97095
            ent_detail[v] = float(e)
            # Tính entropy có trọng số E(attr) vd E(Outlook) = (5/14)*0.97095 + 4/14*0 + 5/14*0.97095 = 0.69354
            weighted_ent += (len(subset)/len(df))*e
        # Lưu chi tiết entropy từng giá trị của attr vào entropy_details dictionary. vd Outlook: {Sunny:0.97095, Overcast:0, Rain:0.97095}, Temp: {...}
        entropy_details[attr] = ent_detail
        weighted_entropy_table[attr] = float(weighted_ent)
        # Tính gain = E(S) - E(attr). vd Gain(Outlook) = 0.94029 - 0.69354 = 0.24675
        gain_table[attr] = float(total_ent - weighted_ent)
        
    return float(total_ent), gain_table, entropy_details, weighted_entropy_table

def compute_gini(df, features, target):
    total_gini = gini(df[target])
    gini_table = {}
    value_table = {}
    for attr in features:
        values = df[attr].unique()
        weighted_gini = 0.0
        val_detail = {}
        for v in values:
            subset = df[df[attr]==v]
            g = gini(subset[target])
            proportion = len(subset)/len(df)
            weighted_gini += proportion*g
            val_detail[v] = {"Measure": g, "Count": len(subset), "Proportion": proportion}
        gini_table[attr] = weighted_gini
        value_table[attr] = val_detail
    return float(total_gini), gini_table, value_table

def choose_best_attribute(gain_table):
    if not gain_table:
        return None
    max_gain = max(gain_table.values())
    # Lọc ra các thuộc tính có gain bằng max_gain . dùng 1e-12 để tránh sai số float
    candidates = [k for k,v in gain_table.items() if abs(v - max_gain)<1e-12]
    # Chọn ngẫu nhiên một trong số đó nếu có nhiều hơn 1
    return random.choice(candidates)

def choose_best_gini(gini_table):
    if not gini_table:
        return None
    min_gini = min(gini_table.values())
    candidates = [k for k,v in gini_table.items() if abs(v - min_gini)<1e-12]
    return random.choice(candidates)

# ================================
# ID3 Algorithm
# ================================
def id3_stepwise(df, features, target, criterion="Information gain", branch_name=None, depth=0, steps=None):
    # Base cases kiểm tra dừng
    if steps is None:
        steps=[]
        
    # Nếu tất cả cùng lớp thì dừng
    if len(df[target].unique())==1:
        return {"Leaf": df[target].iloc[0]}, steps
    
    # Nếu không còn thuộc tính nào để chia tiếp thì dừng
    if not features:
        return {"Leaf": df[target].mode().iloc[0]}, steps

    # Xét theo trường hợp tính theo Information Gain 
    if criterion=="Information gain":
        # Compute gains .vd kết quả: Outlook: total_entropy = E(S) = 0.94029. , gain_table, entropy_details (entropy từng giá trị của từng thuộc tính)
        total_ent, gain_table, entropy_details, weighted_entropy_table = compute_gains(df, features, target)
        best_attr = choose_best_attribute(gain_table)
        
        # Prepare entropy table của thuộc tính được chọn only (vd Outlook)
        ent_table = []
        for val, e in entropy_details[best_attr].items():
            subset = df[df[best_attr]==val]
            ent_table.append({
                "Value": val,
                # "Count": len(subset),
                # "Proportion": len(subset)/len(df),
                "Gain": e
            })
        steps.append({
            "depth": depth,
            "branch_name": branch_name,
            "row_count": len(df),
            "total_entropy": total_ent,
            "gain_table": gain_table,
            "entropy_table": ent_table,
            "entropy_details": entropy_details,
            "weighted_entropy_table": weighted_entropy_table,
            "chosen_attribute": best_attr
        })
    else: # Gini
        total_gini, gain_table, value_table = compute_gini(df, features, target)
        best_attr = choose_best_gini(gain_table)
        steps.append({
            "depth": depth,
            "branch_name": branch_name,
            "row_count": len(df),
            "total_measure": total_gini,
            "measure_table": gain_table,
            "value_table": value_table[best_attr],
            "chosen_attribute": best_attr
        })

    tree = {best_attr:{}}
    # Những thuộc tính còn lại để chia tiếp
    remaining = [f for f in features if f != best_attr]

    # Duyệt từng giá trị của thuộc tính được chọn   
    for v in df[best_attr].unique():
        subset = df[df[best_attr]==v]
        # Nếu tập con rỗng thì tạo lá với giá trị mode của target
        if subset.empty:
            tree[best_attr][v] = {"Leaf": df[target].mode().iloc[0]}
        else:
            subtree, steps = id3_stepwise(
                subset, remaining, target, criterion=criterion,
                branch_name=f"{best_attr} = {v}", depth=depth+1, steps=steps
            )
            tree[best_attr][v] = subtree
    return tree, steps

def predict_from_tree(tree, sample):
    node = tree
    while True:
        if "Leaf" in node:
            return node["Leaf"]
        attr = next(iter(node))
        branches = node[attr]
        v = sample.get(attr)
        if v not in branches:
            return f"Không thể dự đoán: '{v}' không tồn tại trong nhánh '{attr}'"
        node = branches[v]

# ================================
# Draw Graphviz Tree
# ================================
def draw_graphviz(tree):
    dot = Digraph(format="png")
    counter = {"id":0}
    pastel_colors = ["#FFCDD2","#C8E6C9","#BBDEFB","#FFF9C4","#D1C4E9","#FFECB3"]
    def node_id():
        cid = counter["id"]
        counter["id"]+=1
        return f"n{cid}"

    def add_node(subtree, parent=None, edge=None, level=0):
        if "Leaf" in subtree:
            nid = node_id()
            leaf_value = subtree["Leaf"]
            font_color = "#E53935" if str(leaf_value).lower()=="no" else "#43A047"
            dot.node(nid, f"{leaf_value}", shape="box", style="filled", fillcolor="white", color="gray", fontcolor=font_color)
            if parent:
                dot.edge(parent, nid, label=str(edge))
            return nid
        attr = next(iter(subtree))
        nid = node_id()
        fill_color = pastel_colors[level] if level<len(pastel_colors) else pastel_colors[-1]
        dot.node(nid, attr, shape="ellipse", style="filled", fillcolor=fill_color, color="none", fontcolor="black")
        if parent:
            dot.edge(parent, nid, label=str(edge))
        for val, child in subtree[attr].items():
            add_node(child, nid, val, level+1)
        return nid
    add_node(tree)
    return dot

# ================================
# Chuyển hình ảnh sang DataFrame
# ================================
def image_to_dataframe(img_file, delimiter="\t"):
    """
    Chuyển dữ liệu từ hình ảnh sang pandas DataFrame chuẩn 

    Args:
        img_file: đường dẫn file hình hoặc file-like object
        delimiter: ký tự tách cột, mặc định tab. OCR có thể dùng khoảng trắng/tab

    Returns:
        df: pandas DataFrame chuẩn hoá
    """
    # 1. Mở hình
    img = Image.open(img_file)

    # 2. OCR đọc text
    raw_text = pytesseract.image_to_string(img)

    # 3. Chia thành dòng
    lines = raw_text.strip().split("\n")
    # Loại bỏ dòng rỗng
    lines = [line for line in lines if line.strip() != ""]

    # 4. Chia thành cột (dựa trên delimiter hoặc khoảng trắng)
    data = []
    for line in lines:
        # Nếu dùng tab, dễ tách hơn
        if delimiter in line:
            row = [x.strip() for x in line.split(delimiter)]
        else:
            # Nếu không có tab, tách bằng khoảng trắng nhiều ký tự
            row = [x.strip() for x in line.split()]
        if row:
            data.append(row)

    if not data:
        raise ValueError("Không trích xuất được dữ liệu từ hình.")

    # 5. Chuẩn hoá số cột theo header
    header = data[0]
    num_cols = len(header)
    cleaned_rows = []

    for row in data[1:]:
        # Thiếu cột -> điền None
        if len(row) < num_cols:
            row += [None]*(num_cols - len(row))
        # Dư cột -> cắt bớt
        elif len(row) > num_cols:
            row = row[:num_cols]
        cleaned_rows.append(row)

    # 6. Tạo DataFrame
    df = pd.DataFrame(cleaned_rows, columns=header)

    # 7. Xoá khoảng trắng dư
    df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)

    return df

# ================================
# Prepare Data
# ================================
def prepare_dataframe(df):
    df1 = df.copy()
    for col in df1.columns:
        df1[col] = df1[col].astype(str).str.strip()
    return df1

# ================================
# Extract rules from tree
# ================================
def extract_rules(tree, current_conditions=None):
    if current_conditions is None:
        current_conditions = {}
    rules = []
    if "Leaf" in tree:
        rules.append((current_conditions.copy(), tree["Leaf"]))
        return rules
    attr = next(iter(tree))
    for val, subtree in tree[attr].items():
        current_conditions[attr] = val
        rules.extend(extract_rules(subtree, current_conditions))
        current_conditions.pop(attr)
    return rules


# ================================
# STREAMLIT UI
# ================================
st.set_page_config(page_title="ID3 Decision Tree" , layout="wide")
st.title("📊 Phân lớp bằng Cây Quyết Định ")

if "df" not in st.session_state:
    st.session_state.df = None
if "prediction_values" not in st.session_state:
    st.session_state.prediction_values = {}

# 1. DATA INPUT
st.subheader("🔹 1. Tải dữ liệu")
uploaded = st.file_uploader("**Upload File (CSV, Excel)**", type=["csv","xlsx"])
uploaded_image = st.file_uploader("**Upload Hình ảnh (PNG, JPG, JPEG)**", type=["png","jpg","jpeg"])
use_demo = st.button("**Dùng dữ liệu mẫu**")

# Dùng hình upload
if uploaded_image:
    df = image_to_dataframe(uploaded_image)
    st.session_state.df = df


# Dùng dataset mẫu
if use_demo:
    st.session_state.df = pd.DataFrame({
        "Outlook":["Sunny","Sunny","Overcast","Rain","Rain","Rain","Overcast","Sunny","Sunny","Rain","Sunny","Overcast","Overcast","Rain"],
        "Temp":["Hot","Hot","Hot","Mild","Cool","Cool","Cool","Mild","Cool","Mild","Mild","Mild","Hot","Mild"],
        "Humidity":["High","High","High","High","Normal","Normal","Normal","High","Normal","Normal","Normal","High","Normal","High"],
        "Wind":["Weak","Strong","Weak","Weak","Weak","Strong","Weak","Weak","Weak","Strong","Strong","Strong","Weak","Strong"],
        "Play":["No","No","Yes","Yes","No","Yes","Yes","Yes","Yes","Yes","Yes","Yes","Yes","No"]
    })
    
# Dùng file upload
if uploaded:
    st.session_state.df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)

# Lưu vào session_state
df = st.session_state.df

# Hiển thị bảng dữ liệu nếu có
if df is not None:
    st.dataframe(df)
else:
    st.warning("Hãy upload file, hình, hoặc dùng dữ liệu mẫu để tiếp tục.")

# 2. SELECT TARGET & FEATURES
st.subheader("🔹 2. Chọn Target & Features")
cols = df.columns.tolist() if df is not None else []
target = st.selectbox("**Chọn target:**", cols)
features = st.multiselect("**Chọn features:**", [c for c in cols if c!=target], default=[c for c in cols if c!=target])
# disabled=(df is None)

# 3. SELECT CRITERION
st.subheader("🔹 3. Chọn tiêu chí phân nhánh")
criterion = st.selectbox("**Chọn độ đo dùng để phân nhánh:**", ["Information gain","Gini index"])


# 4. PREDICTION INPUT
st.subheader("🔹 4. Chọn yêu cầu dự đoán")
prediction_input={}
if df is not None and features:
    for f in features:
        values = df[f].unique().tolist()
        prediction_input[f] = st.selectbox(f"Giá trị cho thuộc tính  `{f}`:", values, disabled=(df is None))
st.session_state.prediction_values = prediction_input

# 5. RUN 
run = st.button("🚀 **Run**")
st.subheader("🔹 5. Kết quả chạy thuật toán và dự đoán")

if run:
    st.markdown(f"#### 🔮 Các bước tính toán theo {criterion}")
    with st.expander("Xem chi tiết", expanded=False):
        # Build full tree and collect steps
        tree, steps = id3_stepwise(df, features, target, criterion=criterion)

        # Show root
        root_step = steps[0]
        st.markdown(f"#### 🎯 Bước 1 — Root ({criterion})")
        if criterion=="Information gain":
            st.write(f"**Entropy I(S)** = `{root_step['total_entropy']:.4f}`")
            
            gain_df_root = pd.DataFrame({
                "Attribute": list(root_step["gain_table"].keys()),
                "Entropy": [f"{abs(round(root_step['weighted_entropy_table'][attr], 4)):.4f}" 
                           for attr in root_step["gain_table"].keys()],
                "Information Gain": list(root_step["gain_table"].values())
            }).sort_values(by="Information Gain", ascending=False).reset_index(drop=True)
            
            gain_df_root["Information Gain"] = gain_df_root["Information Gain"].map(lambda x:f"{abs(round(x, 4)):.4f}")
            st.table(gain_df_root)
            ent_df = pd.DataFrame(root_step["entropy_table"])
            ent_df["Gain"] = ent_df["Gain"].map(lambda x:f"{abs(round(x, 4)):.4f}")
            
            st.write(f"**Thuộc tính được chọn:** `{root_step['chosen_attribute']}`")

            
        else:
            st.info(f"Gini(D) = {root_step['total_measure']:.4f}  — (n = {root_step['row_count']})")
            gdf = pd.DataFrame({
                "Attribute": list(root_step["measure_table"].keys()),
                "Gini index": list(root_step["measure_table"].values())
            }).sort_index().reset_index(drop=True)
            gdf["Gini index"] = gdf["Gini index"].map(lambda x:f"{abs(round(x, 4)):.4f}")
            st.table(gdf)
            st.write(f"**Thuộc tính được chọn:** `{root_step['chosen_attribute']}`")

        # Show other steps by depth
        steps_by_depth={}
        for step in steps[1:]:
            steps_by_depth.setdefault(step["depth"],[]).append(step)
        for depth in sorted(steps_by_depth.keys()):
            step_number = depth + 1
            first_attr = steps_by_depth[depth][0]["chosen_attribute"]
            st.markdown(f"#### 🎯 Bước {step_number} — Node (depth = {depth})")
            for node_step in steps_by_depth[depth]:
                branch_label = node_step["branch_name"] or f"{first_attr} (root)"
                st.info(f"###### {branch_label} ")
                # (n = {node_step['row_count']}) bỏ phần này
                if criterion=="Information gain":
                    st.write(f"**Entropy I(S_node)** = `{node_step['total_entropy']:.4f}`")
                    gdf = pd.DataFrame({
                        "Attribute": list(node_step["gain_table"].keys()),
                        "Entropy": [f"{abs(round(node_step['weighted_entropy_table'][attr], 4)):.4f}" for attr in node_step["gain_table"].keys()],
                        "Information Gain": list(node_step["gain_table"].values())
                    })
                    gdf["Information Gain"] = gdf["Information Gain"].map(lambda x:f"{abs(round(x, 4)):.4f}")
                    st.write("**Bảng Gain:**")
                    st.table(gdf)
                    ent_df = pd.DataFrame(node_step["entropy_table"])
                    ent_df["Gain"] = ent_df["Gain"].map(lambda x:f"{abs(round(x, 4)):.4f}")
                    
                    # Show chosen attribute for node
                    st.write(f"**Thuộc tính được chọn:** `{node_step['chosen_attribute']}`")

                else:
                    st.write(f"**Gini(Node)** = `{node_step['total_measure']:.4f}`")
                    gdf = pd.DataFrame({
                        "Attribute": list(node_step["measure_table"].keys()),
                        "Gini index": list(node_step["measure_table"].values())
                    }).reset_index(drop=True)
                    gdf["Gini index"] = gdf["Gini index"].map(lambda x:f"{abs(round(x, 4)):.4f}")
                    st.write("**Gini từng thuộc tính:**")
                    st.table(gdf)
                    val_df = pd.DataFrame([
                        {"Value": k,"Gini index":v["Measure"]}
                        for k,v in node_step["value_table"].items()
                    ])
                    val_df["Gini index"] = val_df["Gini index"].map(lambda x:f"{abs(round(x, 4)):.4f}")
                    
                    # ,"Count":v["Count"],"Proportion":v["Proportion"]
                    
                    # Show chosen attribute for node
                    st.write(f"**Thuộc tính được chọn:** `{node_step['chosen_attribute']}`")

                st.markdown("---")

        # RULES EXTRACTION
        st.markdown("#### 🎯 Phát biểu luật từ cây quyết định ")
        rules = extract_rules(tree)
        for cond_dict, leaf in rules:
            cond_text = ", ".join([f"{k} = `{v}`" for k, v in cond_dict.items()])
            st.write(f"**- Nếu {cond_text} thì {target} = `{leaf}`**")
        
    # PREDICTION RESULT
    st.markdown("#### 🔮 Kết quả dự đoán")
    input_values = st.session_state.prediction_values
    prediction = predict_from_tree(tree, input_values)
    conditions_text = ", ".join([f"{k} = {v}" for k,v in input_values.items()])
    st.success(f" **Nếu {conditions_text} thì {target} = {prediction}**")

    # TREE VISUAL
    st.markdown(f"#### 🔮 Minh họa Cây quyết định theo {criterion}") 
    g = draw_graphviz(tree) 
    st.graphviz_chart(g)

