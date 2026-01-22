import streamlit as st
import pandas as pd
import numpy as np
from itertools import combinations
import plotly.graph_objects as go
from fractions import Fraction
from PIL import Image
import pytesseract
import re

# Cấu hình Tesseract (uncomment và điều chỉnh theo hệ điều hành)
# Windows:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# Linux/Mac thường tự động tìm thấy

# =========================
# HÀM TIỆN ÍCH
# =========================
def to_fraction(number, max_denominator=100):
    """Chuyển số thập phân sang phân số"""
    if number == 1.0:
        return "1/1"
    if number == 0.0:
        return "0/1"
    try:
        frac = Fraction(number).limit_denominator(max_denominator)
        return f"{frac.numerator}/{frac.denominator}"
    except:
        return f"{number:.6f}"

def extract_table_from_image(img):
    """
    Trích xuất bảng dữ liệu từ ảnh sử dụng OCR
    Trả về DataFrame hoặc None nếu thất bại
    """
    try:
        img = Image.open(img)
        text = pytesseract.image_to_string(img, lang='vie+eng')
        
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        if not lines:
            return None
        
        # Dòng đầu tiên là header
        header_line = lines[0]
        # Tách theo nhiều ký tự phân cách khả dĩ
        headers = re.split(r'[\s|,;]+', header_line)
        headers = [h.strip() for h in headers if h.strip()]
        
        # Các dòng còn lại là data
        data_rows = []
        for line in lines[1:]:
            if not line:
                continue
            # Tách dữ liệu
            values = re.split(r'[\s|,;]+', line)
            values = [v.strip() for v in values if v.strip()]
            
            if len(values) == len(headers):
                data_rows.append(values)
        
        if not data_rows:
            return None
        
        df = pd.DataFrame(data_rows, columns=headers)
        return df
        
    except Exception as e:
        st.error(f"Lỗi OCR: {str(e)}")
        return None

# =========================
# ROUGH SET FUNCTIONS
# =========================
def compute_indiscernibility(df, attributes):
    """
    Tính quan hệ bất khả phân biệt IND(B)
    Trả về: danh sách các lớp tương đương
    """
    if not attributes:
        return [df.index.tolist()]
    
    # Group theo các thuộc tính
    grouped = df.groupby(list(attributes)).groups
    equivalence_classes = [list(indices) for indices in grouped.values()]
    
    return equivalence_classes

def compute_lower_approximation(equivalence_classes, target_set):
    """
    Tính xấp xỉ dưới B_(X)
    Chứa các lớp tương đương hoàn toàn nằm trong X
    """
    lower_approx = []
    for eq_class in equivalence_classes:
        if all(idx in target_set for idx in eq_class):
            lower_approx.extend(eq_class)
    return sorted(set(lower_approx))

def compute_upper_approximation(equivalence_classes, target_set):
    """
    Tính xấp xỉ trên B^(X)
    Chứa các lớp tương đương có ít nhất 1 phần tử trong X
    """
    upper_approx = []
    for eq_class in equivalence_classes:
        if any(idx in target_set for idx in eq_class):
            upper_approx.extend(eq_class)
    return sorted(set(upper_approx))

def compute_boundary(upper_approx, lower_approx):
    """
    Tính vùng biên BN_B(X) = B^(X) - B_(X)
    """
    return sorted(set(upper_approx) - set(lower_approx))

def compute_accuracy(lower_approx, upper_approx):
    """
    Tính độ chính xác α_B(X) = |B_(X)| / |B^(X)|
    """
    if len(upper_approx) == 0:
        return 0.0
    return len(lower_approx) / len(upper_approx)

def compute_positive_region(df, condition_attrs, decision_attr):
    """
    Tính vùng dương POS_B(D)
    """
    # Lấy các lớp quyết định
    decision_classes = df.groupby(decision_attr).groups
    
    # Tính IND(B)
    eq_classes = compute_indiscernibility(df, condition_attrs)
    
    positive_region = []
    for dec_class in decision_classes.values():
        dec_set = list(dec_class)
        lower = compute_lower_approximation(eq_classes, dec_set)
        positive_region.extend(lower)
    
    return sorted(set(positive_region))

def compute_dependency_degree(df, condition_attrs, decision_attr):
    """
    Tính độ phụ thuộc γ_B(D) = |POS_B(D)| / |U|
    """
    pos_region = compute_positive_region(df, condition_attrs, decision_attr)
    return len(pos_region) / len(df)

def find_all_reducts(df, decision_attr):
    """
    Tìm tất cả các reduct
    Một reduct là tập con tối thiểu của thuộc tính điều kiện
    mà vẫn bảo toàn vùng dương
    """
    condition_attrs = [col for col in df.columns if col != decision_attr]
    
    # Tính POS với tất cả thuộc tính
    full_pos = set(compute_positive_region(df, condition_attrs, decision_attr))
    
    reducts = []
    
    # Kiểm tra từ tập con nhỏ nhất
    for size in range(1, len(condition_attrs) + 1):
        for subset in combinations(condition_attrs, size):
            subset_list = list(subset)
            subset_pos = set(compute_positive_region(df, subset_list, decision_attr))
            
            # Kiểm tra xem subset có bảo toàn vùng dương không
            if subset_pos == full_pos:
                # Kiểm tra tính tối thiểu
                is_minimal = True
                for attr in subset:
                    reduced = [a for a in subset_list if a != attr]
                    if reduced:
                        reduced_pos = set(compute_positive_region(df, reduced, decision_attr))
                        if reduced_pos == full_pos:
                            is_minimal = False
                            break
                
                if is_minimal:
                    reducts.append(subset_list)
        
        # Nếu đã tìm được reduct, không cần tìm tập lớn hơn
        if reducts:
            break
    
    return reducts

def compute_core(reducts):
    """
    Tính CORE - giao của tất cả các reduct
    """
    if not reducts:
        return []
    
    core = set(reducts[0])
    for reduct in reducts[1:]:
        core = core.intersection(set(reduct))
    
    return sorted(list(core))

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="Rough Set & Reduct", layout="wide")
st.title("📊 Tập thô (Rough Set) & Reduct")

st.markdown("""
### Giới thiệu
Lý thuyết tập thô (Rough Set Theory) được sử dụng để:
- Phân tích dữ liệu có độ không chắc chắn
- Rút gọn thuộc tính (feature reduction)
- Tìm luật quyết định
- Phân tích phụ thuộc thuộc tính
""")

# ===== CHỌN PHƯƠNG THỨC NHẬP LIỆU =====
st.subheader("📂 Nhập dữ liệu")

input_method = st.radio(
    "Chọn phương thức nhập liệu:",
    ["CSV Upload", "OCR từ ảnh", "Nhập thủ công"],
    horizontal=True
)

df = None

# ===== CSV UPLOAD =====
if input_method == "CSV Upload":
    csv_file = st.file_uploader("📁 Chọn file CSV", type=["csv"], key="csv_uploader")
    
    if csv_file:
        try:
            df = pd.read_csv(csv_file)
            # Xử lý dữ liệu: strip và convert to string
            for col in df.columns:
                df[col] = df[col].astype(str).str.strip()
            st.success("✅ Đã tải file CSV thành công!")
        except Exception as e:
            st.error(f"❌ Lỗi khi đọc file CSV: {str(e)}")

# ===== OCR TỪ ẢNH =====
elif input_method == "OCR từ ảnh":
    st.info("📸 Upload ảnh chứa bảng dữ liệu. Đảm bảo ảnh rõ nét, có header và các dòng dữ liệu.")
    
    img_file = st.file_uploader("Upload ảnh (PNG, JPG)", type=["png", "jpg", "jpeg"], key="img_uploader")
    
    if img_file:
        # Hiển thị ảnh preview
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(img_file, caption="Ảnh đã upload", use_container_width=True)
        
        with col2:
            if st.button("🔍 Thực hiện OCR", key="ocr_button"):
                with st.spinner("Đang xử lý OCR..."):
                    df = extract_table_from_image(img_file)
                    
                    if df is not None:
                        st.success("✅ OCR thành công!")
                        # Xử lý dữ liệu
                        for col in df.columns:
                            df[col] = df[col].astype(str).str.strip()
                    else:
                        st.error("❌ OCR thất bại! Vui lòng thử lại với ảnh rõ hơn hoặc sử dụng phương thức khác.")

# ===== NHẬP THỦ CÔNG =====
elif input_method == "Nhập thủ công":
    st.info("✍️ Nhập dữ liệu dạng bảng. Mỗi dòng là một record, các giá trị cách nhau bởi dấu phẩy hoặc tab.")
    
    st.write("**Ví dụ format (dòng đầu là header):**")
    st.code("""Tuổi,Thu_nhập,Sinh_viên,Tín_dụng,Mua_máy
≤30,Cao,Không,Tốt,Không
≤30,Cao,Không,Xuất_sắc,Không
31-40,Cao,Không,Tốt,Có""")
    
    manual_input = st.text_area(
        "Nhập dữ liệu:",
        height=200,
        placeholder="Tuổi,Thu_nhập,Sinh_viên,Tín_dụng,Mua_máy\n≤30,Cao,Không,Tốt,Không\n..."
    )
    
    if manual_input.strip():
        try:
            from io import StringIO
            df = pd.read_csv(StringIO(manual_input))
            # Xử lý dữ liệu
            for col in df.columns:
                df[col] = df[col].astype(str).str.strip()
            st.success("✅ Đã nhập dữ liệu thành công!")
        except Exception as e:
            st.error(f"❌ Lỗi format dữ liệu: {str(e)}")

# ===== HIỂN THỊ DỮ LIỆU =====

if df is not None:
    st.subheader("📋 Dữ liệu đầu vào")
    
    # Đánh index theo o1, o2, o3...
    df_display = df.copy()
    df_display.index = [f"o{i+1}" for i in range(len(df))]
    st.dataframe(df_display)
    
    # ===== CHỌN THUỘC TÍNH =====
    st.subheader("⚙️ Cấu hình")
    
    decision_attr = st.selectbox("Chọn thuộc tính quyết định (Decision)", df.columns)
    condition_attrs = [col for col in df.columns if col != decision_attr]
    
    selected_attrs = st.multiselect(
        "Chọn tập thuộc tính điều kiện B để phân tích",
        condition_attrs,
        default=condition_attrs
    )
    
    if not selected_attrs:
        st.warning("⚠️ Vui lòng chọn ít nhất 1 thuộc tính điều kiện")
        st.stop()
    
    # ===== PHÂN TÍCH XẤP XỈ TẬP HỢP =====
    st.subheader("🔍 1. Phân tích xấp xỉ tập hợp")
    
    # Chọn tập X cần phân tích
    st.write("**Chọn lớp quyết định X để phân tích:**")
    decision_values = df[decision_attr].unique()
    selected_decision = st.selectbox("Giá trị quyết định", decision_values)
    
    # Tìm các object có decision = selected_decision
    target_set = df[df[decision_attr] == selected_decision].index.tolist()
    target_set_names = [f"o{i+1}" for i in target_set]
    
    st.write(f"**Tập X = {{{', '.join(target_set_names)}}}** (các đối tượng có {decision_attr} = {selected_decision})")
    
    # Tính IND(B)
    eq_classes = compute_indiscernibility(df, selected_attrs)
    
    st.write(f"**IND({{{', '.join(selected_attrs)}}}):**")
    eq_classes_display = []
    for i, eq_class in enumerate(eq_classes):
        eq_names = [f"o{idx+1}" for idx in eq_class]
        eq_classes_display.append(f"{{{', '.join(eq_names)}}}")
    st.write(" ∪ ".join(eq_classes_display))
    
    # Tính xấp xỉ
    lower_approx = compute_lower_approximation(eq_classes, target_set)
    upper_approx = compute_upper_approximation(eq_classes, target_set)
    boundary = compute_boundary(upper_approx, lower_approx)
    accuracy = compute_accuracy(lower_approx, upper_approx)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Xấp xỉ dưới B_(X)", 
                  f"{{{', '.join([f'o{i+1}' for i in lower_approx])}}}" if lower_approx else "∅")
        st.caption("Chắc chắn thuộc X")
    
    with col2:
        st.metric("Xấp xỉ trên B^(X)", 
                  f"{{{', '.join([f'o{i+1}' for i in upper_approx])}}}" if upper_approx else "∅")
        st.caption("Có thể thuộc X")
    
    with col3:
        st.metric("Vùng biên BN_B(X)", 
                  f"{{{', '.join([f'o{i+1}' for i in boundary])}}}" if boundary else "∅")
        st.caption("Không chắc chắn")
    
    # Độ chính xác
    st.write(f"**Độ chính xác α_B(X) = {to_fraction(accuracy)} ≈ {accuracy:.4f}**")
    
    if accuracy == 1.0:
        st.success("✅ Tập X là **rõ (crisp)** vì vùng biên rỗng")
    else:
        st.warning("⚠️ Tập X là **thô (rough)** vì vùng biên khác rỗng")
    
    # ===== PHÂN TÍCH PHỤ THUỘC THUỘC TÍNH =====
    st.subheader("🔗 2. Phân tích phụ thuộc thuộc tính")
    
    # Tính vùng dương
    pos_region = compute_positive_region(df, selected_attrs, decision_attr)
    pos_region_names = [f"o{i+1}" for i in pos_region]
    
    st.write(f"**Vùng dương POS_B(D):**")
    st.write(f"{{{', '.join(pos_region_names)}}}" if pos_region_names else "∅")
    st.caption("Các đối tượng có thể phân lớp chắc chắn")
    
    # Độ phụ thuộc
    dependency = compute_dependency_degree(df, selected_attrs, decision_attr)
    st.write(f"**Độ phụ thuộc γ_B(D) = {len(pos_region)}/{len(df)} = {to_fraction(dependency)} ≈ {dependency:.4f}**")
    
    if dependency == 1.0:
        st.success(f"✅ **Phụ thuộc hoàn toàn**: D phụ thuộc hoàn toàn vào B")
    elif dependency > 0:
        st.info(f"ℹ️ **Phụ thuộc một phần**: D phụ thuộc một phần vào B ({dependency*100:.1f}%)")
    else:
        st.warning("⚠️ **Không phụ thuộc**: D không phụ thuộc vào B")
    
    # ===== TÌM REDUCT =====
    st.subheader("🎯 3. Tìm Reduct và Core")
    
    if st.button("⚡ Tìm tất cả Reduct"):
        with st.spinner("Đang tìm kiếm reducts..."):
            reducts = find_all_reducts(df, decision_attr)
            core = compute_core(reducts)
        
        st.write(f"**Tìm thấy {len(reducts)} reduct(s):**")
        
        for i, reduct in enumerate(reducts):
            st.write(f"{i+1}. Reduct: **{{{', '.join(reduct)}}}**")
            # Tính độ phụ thuộc để verify
            dep = compute_dependency_degree(df, reduct, decision_attr)
            st.caption(f"   γ = {dep:.4f}")
        
        st.write(f"**CORE (giao của tất cả reduct):**")
        if core:
            st.success(f"**{{{', '.join(core)}}}**")
            st.caption("Các thuộc tính không thể loại bỏ")
        else:
            st.info("∅ (Không có thuộc tính bắt buộc)")
        
        # Visualization
        if reducts:
            st.write("**📊 Biểu đồ so sánh Reduct:**")
            
            # Tạo biểu đồ
            fig = go.Figure()
            
            all_attrs = condition_attrs
            
            for i, reduct in enumerate(reducts):
                values = [1 if attr in reduct else 0 for attr in all_attrs]
                fig.add_trace(go.Bar(
                    name=f"Reduct {i+1}",
                    x=all_attrs,
                    y=values,
                    text=[attr if attr in reduct else '' for attr in all_attrs],
                    textposition='auto',
                ))
            
            fig.update_layout(
                title="So sánh các Reduct",
                xaxis_title="Thuộc tính",
                yaxis_title="Có trong Reduct",
                barmode='group',
                yaxis=dict(tickvals=[0, 1], ticktext=['Không', 'Có'])
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # ===== KIỂM TRA THỦ CÔNG =====
    st.subheader("🔧 4. Kiểm tra thủ công")
    
    test_attrs = st.multiselect(
        "Chọn tập thuộc tính để kiểm tra",
        condition_attrs,
        key="test_attrs"
    )
    
    if test_attrs:
        test_dep = compute_dependency_degree(df, test_attrs, decision_attr)
        test_pos = compute_positive_region(df, test_attrs, decision_attr)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Độ phụ thuộc", f"{to_fraction(test_dep)} ≈ {test_dep:.4f}")
        
        with col2:
            st.metric("Kích thước vùng dương", f"{len(test_pos)}/{len(df)}")
        
        # So sánh với full attributes
        full_dep = compute_dependency_degree(df, condition_attrs, decision_attr)
        if test_dep == full_dep:
            st.success("✅ Tập này bảo toàn độ phụ thuộc (có thể là reduct hoặc super-reduct)")
        else:
            st.warning(f"⚠️ Độ phụ thuộc thấp hơn tập đầy đủ ({full_dep:.4f})")

else:
    st.info("👆 Vui lòng chọn phương thức nhập dữ liệu ở trên để bắt đầu")
    
    # Hiển thị ví dụ
    st.subheader("📝 Ví dụ định dạng dữ liệu")
    
    tab1, tab2, tab3 = st.tabs(["Ví dụ 1: Khách hàng", "Ví dụ 2: Thời tiết", "Hướng dẫn OCR"])
    
    with tab1:
        st.write("**Ví dụ về dữ liệu khách hàng mua máy tính:**")
        example_df1 = pd.DataFrame({
            'Độ_tuổi': ['≤30', '≤30', '31-40', '>40', '>40', '>40', '31-40'],
            'Thu_nhập': ['Cao', 'Cao', 'Cao', 'TB', 'Thấp', 'Thấp', 'Thấp'],
            'Sinh_viên': ['Không', 'Không', 'Không', 'Không', 'Có', 'Có', 'Có'],
            'Tín_dụng': ['Tốt', 'Xuất_sắc', 'Tốt', 'Tốt', 'Tốt', 'Xuất_sắc', 'Xuất_sắc'],
            'Mua_máy': ['Không', 'Không', 'Có', 'Có', 'Có', 'Không', 'Có']
        })
        example_df1.index = [f"o{i+1}" for i in range(len(example_df1))]
        st.dataframe(example_df1)
        
        st.download_button(
            label="⬇️ Tải CSV mẫu 1",
            data=example_df1.to_csv(index=False),
            file_name="sample_customer_data.csv",
            mime="text/csv"
        )
    
    with tab2:
        st.write("**Ví dụ về dữ liệu thời tiết:**")
        example_df2 = pd.DataFrame({
            'Trời': ['Nắng', 'Nắng', 'U_ám', 'Mưa', 'Mưa', 'Mưa', 'U_ám'],
            'Nhiệt_độ': ['Nóng', 'Nóng', 'Nóng', 'Ấm', 'Mát', 'Mát', 'Mát'],
            'Độ_ẩm': ['Cao', 'Cao', 'Cao', 'Cao', 'BT', 'BT', 'BT'],
            'Gió': ['Yếu', 'Mạnh', 'Yếu', 'Yếu', 'Yếu', 'Mạnh', 'Mạnh'],
            'Chơi_Tennis': ['Không', 'Không', 'Có', 'Có', 'Có', 'Không', 'Có']
        })
        example_df2.index = [f"o{i+1}" for i in range(len(example_df2))]
        st.dataframe(example_df2)
        
        st.download_button(
            label="⬇️ Tải CSV mẫu 2",
            data=example_df2.to_csv(index=False),
            file_name="sample_weather_data.csv",
            mime="text/csv"
        )
    
    with tab3:
        st.write("**📸 Hướng dẫn sử dụng OCR:**")
        st.markdown("""
        1. **Chụp/scan ảnh bảng dữ liệu** với các yêu cầu:
           - Ảnh rõ nét, không bị mờ
           - Bảng có đường kẻ rõ ràng
           - Font chữ đọc được (tránh chữ viết tay)
           - Dòng đầu tiên là header (tên các cột)
           
        2. **Upload ảnh** vào ứng dụng
        
        3. **Nhấn nút "Thực hiện OCR"**
        
        4. **Kiểm tra kết quả** - nếu OCR không chính xác, có thể:
           - Chụp lại ảnh với chất lượng tốt hơn
           - Hoặc sử dụng phương thức "Nhập thủ công"
           
        **💡 Lưu ý:**
        - OCR hoạt động tốt nhất với ảnh chụp từ slide, PDF, hoặc bảng in
        - Tránh ảnh bị nghiêng, thiếu sáng, hoặc có nhiễu
        - Tesseract cần được cài đặt trên hệ thống
        """)
    
    st.markdown("""
    ---
    **Giải thích:**
    - Các cột đầu là **thuộc tính điều kiện** (Condition Attributes)
    - Cột cuối là **thuộc tính quyết định** (Decision Attribute)
    - Mỗi dòng là một **đối tượng** (Object) được đánh số o1, o2, o3...
    """)
