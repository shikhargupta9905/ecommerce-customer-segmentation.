import pandas as pd
import numpy as np
import datetime as dt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

print("🚀 Step 1: Loading and Preprocessing Your CSV...")
df = pd.read_csv('ecommerce_sales_1000_records.csv')
df.columns = df.columns.str.strip()
df['Date'] = pd.to_datetime(df['Date'])
df['Total_Spend'] = df['Quantity'] * df['Price']

print("👥 Step 2: Simulating Customer IDs for RFM Modeling...")
np.random.seed(42)
unique_customers = [f"USR_{i:04d}" for i in range(1, 151)]
df['Customer_ID'] = np.random.choice(unique_customers, size=len(df))

print("🔄 Step 3: Calculating RFM Metrics...")
snapshot_date = df['Date'].max() + dt.timedelta(days=1)
rfm = df.groupby('Customer_ID').agg({
    'Date': lambda x: (snapshot_date - x.max()).days, 
    'Order_ID': 'nunique',                            
    'Total_Spend': 'sum'                             
})
rfm.rename(columns={'Date': 'Recency', 'Order_ID': 'Frequency', 'Total_Spend': 'Monetary'}, inplace=True)

print("🧮 Step 4: Normalization & Log Transformation...")
rfm_log = np.log1p(rfm)
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log)

print("🤖 Step 5: Clustering with K-Means...")
kmeans = KMeans(n_clusters=4, init='k-means++', random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

print("🏷️ Step 6: Mapping Persona Tags...")
def assign_persona(cluster_id):
    persona_map = {
        0: 'At-Risk Bargain Hunters',
        1: 'New / Occasional Shoppers',
        2: 'Loyal High-Frequency Regulars',
        3: 'VIP Champions (Top Spenders)'
    }
    return persona_map.get(cluster_id, "Standard")

rfm['Segment_Name'] = rfm['Cluster'].apply(assign_persona)
final_mapped_df = df.merge(rfm[['Segment_Name']], left_on='Customer_ID', right_index=True)

final_mapped_df.to_csv('segmented_ecommerce_data.csv', index=False)
print("✅ Done! File saved as 'segmented_ecommerce_data.csv'")