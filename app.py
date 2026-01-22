import streamlit as st

st.set_page_config(
    page_title="ML Demo Suite",
    page_icon="🤖",
    layout="wide"
)

st.title("🔍 Machine Learning Algorithm Demo")
st.write("""
Ứng dụng này minh họa các thuật toán:
- Tập Phổ biến (Frequent Itemset) và Luật Kết hợp (Association Rule)
- Tập Thô (Reduct)
- Decision Tree
- Naive Bayes
- Clustering (KMeans)

👈 Hãy chọn menu bên trái để xem demo từng thuật toán. 
""")

st.sidebar.success("Chọn thuật toán để bắt đầu!")

