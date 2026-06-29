import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(layout="wide", page_title="Amazon-Like Segmentation Dashboard")
st.title("📦 E-Commerce Analytics & Customer Segmentation Dashboard")
st.caption("Analyzing performance metrics and customer behaviors using your uploaded dataset.")

@st.cache_data
def load_data():
    return pd.read_csv('segmented_ecommerce_data.csv')

df = load_data()

total_revenue = df['Total_Spend'].sum()
total_orders = df['Order_ID'].nunique()
top_city = df['City'].mode()[0]

col1, col2, col3 = st.columns(3)
col1.metric("Total Platform Revenue", f"${total_revenue:,.2f}")
col2.metric("Total Transactions Logged", f"{total_orders:,}")
col3.metric("Highest-Performing City", top_city)

st.markdown("---")
left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("🎯 Market Share by Algorithmic Persona")
    segment_counts = df.groupby('Segment_Name')['Customer_ID'].nunique().reset_index()
    fig_pie = px.pie(segment_counts, values='Customer_ID', names='Segment_Name', hole=0.4,
                     color_discrete_sequence=px.colors.qualitative.Pastel)
    st.plotly_chart(fig_pie, use_container_width=True)

with right_col:
    st.subheader("🛍️ Revenue Driven Across Product Categories")
    category_revenue = df.groupby('Category')['Total_Spend'].sum().reset_index().sort_values(by='Total_Spend', ascending=False)
    fig_bar = px.bar(category_revenue, x='Category', y='Total_Spend', text_auto='.2s',
                     labels={'Total_Spend': 'Total Revenue ($)'}, color='Category', color_discrete_sequence=px.colors.qualitative.Safe)
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")
st.subheader("🔍 Deep-Dive Customer Segment Profile Data")
selected_segment = st.selectbox("Choose a customer segment to inspect closer:", df['Segment_Name'].unique())
filtered_df = df[df['Segment_Name'] == selected_segment]
st.write(f"Displaying data rows containing buying patterns for **{selected_segment}**:")
st.dataframe(filtered_df[['Order_ID', 'Customer_ID', 'Product', 'Category', 'Quantity', 'Total_Spend', 'City', 'Date']].head(100))