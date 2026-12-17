import os, sqlite3
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Textile Sustainability Predictor", page_icon="🌱", layout="wide")
ROOT=os.path.dirname(os.path.abspath(__file__))
MODEL_PATH=os.path.join(ROOT,"textile_impact_model.joblib")
DB_PATH=os.path.join(ROOT,"textile_records.db")
LABELS={
 "water_usage_liters":("Water usage","L"),
 "carbon_emissions_kg_co2e":("Carbon emissions","kg CO₂e"),
 "energy_consumption_kwh":("Energy consumption","kWh"),
 "solid_waste_kg":("Solid waste","kg"),
 "wastewater_generated_liters":("Wastewater generated","L"),
 "chemical_usage_kg":("Chemical usage","kg")
}
PRODUCT_LABELS={
 "shirt":"Shirt","jeans":"Jeans","towel":"Towel","bedsheet":"Bedsheet",
 "hoodie":"Hoodie","socks_pair":"Pair of socks","polo_shirt":"Polo shirt","scarf":"Scarf"
}
def connect():
 return sqlite3.connect(DB_PATH,check_same_thread=False)
def fmt_num(val, decimals=2):
 if abs(val) >= 1_000_000_000:
  return f"{val / 1_000_000_000:.2f}B"
 if abs(val) >= 1_000_000:
  return f"{val / 1_000_000:.2f}M"
 if abs(val) >= 10_000:
  return f"{val / 1_000:.2f}K"
 return f"{val:,.{decimals}f}"

def init_db():
 with connect() as c:
  c.execute("""CREATE TABLE IF NOT EXISTS textile_records(
   id INTEGER PRIMARY KEY AUTOINCREMENT, product_type TEXT NOT NULL,
   garment_quantity INTEGER NOT NULL, water_usage_liters REAL NOT NULL,
   carbon_emissions_kg_co2e REAL NOT NULL, energy_consumption_kwh REAL NOT NULL,
   solid_waste_kg REAL NOT NULL, wastewater_generated_liters REAL NOT NULL,
   chemical_usage_kg REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
  c.commit()
def feature_row(product,quantity,products):
 return pd.DataFrame([{f"quantity__{p}":float(quantity) if p==product else 0.0 for p in products}])
def predict(product,quantity,artifact):
 x=feature_row(product,quantity,artifact["product_types"])
 return {t:float(v) for t,v in zip(artifact["targets"],artifact["model"].predict(x)[0])}
def create(product,quantity,values):
 now=datetime.now(timezone.utc).isoformat(timespec="seconds")
 cols=["product_type","garment_quantity",*LABELS.keys(),"created_at","updated_at"]
 vals=[product,quantity,*[values[k] for k in LABELS],now,now]
 with connect() as c:
  c.execute(f"INSERT INTO textile_records({','.join(cols)}) VALUES({','.join(['?']*len(cols))})",vals); c.commit()
def read_all():
 with connect() as c: return pd.read_sql_query("SELECT * FROM textile_records ORDER BY id DESC",c)
def delete(record_id):
 with connect() as c: c.execute("DELETE FROM textile_records WHERE id=?",(record_id,)); c.commit()

def fmt_num(val, decimals=2):
 if abs(val) >= 1_000_000_000:
  return f"{val / 1_000_000_000:.2f}B"
 if abs(val) >= 1_000_000:
  return f"{val / 1_000_000:.2f}M"
 if abs(val) >= 10_000:
  return f"{val / 1_000:.2f}K"
 return f"{val:,.{decimals}f}"

init_db()

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(42, 131, 95, 0.16), transparent 36%),
        radial-gradient(circle at 88% 85%, rgba(244, 244, 245, 0.06), transparent 40%),
        #09090B;
}

.block-container {
    max-width: 1200px;
    margin-left: auto;
    margin-right: auto;
    padding-top: 2rem;
    padding-bottom: 2rem;
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}

section[data-testid="stSidebar"] > div {
    background: rgba(18, 18, 21, 0.65);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-right: 1px solid rgba(244, 244, 245, 0.08);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(244, 244, 245, 0.03);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(244, 244, 245, 0.10) !important;
    border-radius: 16px !important;
    padding: 1.25rem !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(244, 244, 245, 0.06);
    transition: all 0.25s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(42, 131, 95, 0.55) !important;
    box-shadow: 0 12px 36px rgba(42, 131, 95, 0.12), inset 0 1px 0 rgba(244, 244, 245, 0.10);
}

div[data-testid="stMetric"] {
    background: rgba(244, 244, 245, 0.03);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(244, 244, 245, 0.10);
    border-radius: 16px;
    padding: 1rem 1.25rem;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.30), inset 0 1px 0 rgba(244, 244, 245, 0.06);
    transition: all 0.25s ease;
}

div[data-testid="stMetric"]:hover {
    border-color: rgba(42, 131, 95, 0.55);
    box-shadow: 0 12px 32px rgba(42, 131, 95, 0.12), inset 0 1px 0 rgba(244, 244, 245, 0.10);
    transform: translateY(-2px);
}

div[data-baseweb="tab-list"] {
    background: rgba(244, 244, 245, 0.03);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(244, 244, 245, 0.08);
    border-radius: 12px;
    padding: 0.25rem;
    gap: 0.25rem;
}

button[data-baseweb="tab"] {
    border-radius: 9px;
    padding: 0.45rem 1rem;
    transition: all 0.2s ease;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(42, 131, 95, 0.18);
    color: #3FB384;
}

div[data-testid="stDataFrame"] {
    background: rgba(244, 244, 245, 0.02);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(244, 244, 245, 0.08);
    border-radius: 14px;
    padding: 0.35rem;
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button {
    background: linear-gradient(135deg, #2A835F, #349B72);
    color: #F4F4F5;
    font-weight: 600;
    border: none;
    border-radius: 10px;
    padding: 0.5rem 1.25rem;
    box-shadow: 0 0 20px rgba(42, 131, 95, 0.30);
    transition: all 0.2s ease;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(135deg, #349B72, #3FB384);
    box-shadow: 0 0 28px rgba(42, 131, 95, 0.50);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

st.title("🌱 Textile Sustainability Impact Predictor")
st.caption("Estimate environmental impacts by textile product and production quantity.")
if not os.path.exists(MODEL_PATH):
 st.error("Model not found. Run all cells in the Jupyter notebook and confirm the test gate passes."); st.stop()
artifact=joblib.load(MODEL_PATH)
if not artifact.get("test_passed") or artifact["model"].fit_intercept:
 st.error("Model is not test-passed or has an intercept enabled. Predictions disabled."); st.stop()

if flash := st.session_state.pop("flash", None):
 st.toast(flash, icon="✅")

with st.sidebar:
 st.header("Model")
 st.success("Test gate passed")
 st.markdown(f"**Model:** `{artifact['model_name']}`")
 st.markdown("**Intercept:** Disabled")
 st.markdown(f"**Products:** {len(artifact['product_types'])}")
 st.markdown(f"**R² threshold:** ≥ {artifact['pass_threshold_r2']}")
 st.divider()
 st.caption("Synthetic demo data only; not a verified life-cycle assessment.")

tabs=st.tabs(["🌍 Predict","🗃️ Saved records","📈 Model metrics"])
with tabs[0]:
 with st.form("predict", border=True):
  c1, c2 = st.columns([2, 1])
  product=c1.selectbox("Textile product",artifact["product_types"],format_func=lambda x:PRODUCT_LABELS.get(x,x.title()))
  qty=c2.number_input("Production quantity",min_value=1,max_value=10_000_000,value=5000,step=100)
  submit=st.form_submit_button("Predict impact",type="primary",use_container_width=True)
 if submit:
  st.session_state["prediction"]={"product":product,"quantity":int(qty),"values":predict(product,int(qty),artifact),"saved":False}
 p=st.session_state.get("prediction")
 if p:
  st.subheader(f"Predicted impact: {PRODUCT_LABELS.get(p['product'],p['product'])} × {p['quantity']:,}")
  cols=st.columns(3)
  for i,(key,(label,unit)) in enumerate(LABELS.items()):
   val = p['values'][key]
   per_unit = val / p['quantity']
   cols[i%3].metric(label,f"{val:,.2f} {unit}",delta=f"{per_unit:,.3f} {unit} / unit",delta_color="off")
  c_save, c_clear = st.columns([2, 1])
  if c_save.button("Saved to database ✓" if p.get("saved") else "Save prediction to database",type="primary",disabled=p.get("saved", False),use_container_width=True):
   create(p["product"],p["quantity"],p["values"])
   p["saved"] = True
   st.session_state["flash"]="Saved prediction to database."
   st.rerun()
  if c_clear.button("Clear",use_container_width=True):
   st.session_state.pop("prediction", None)
   st.rerun()
with tabs[1]:
 records=read_all()
 st.subheader("Stored predictions")
 if records.empty: st.info("No records yet. Run and save a prediction in the Predict tab.")
 else:
  m1, m2, m3 = st.columns(3)
  m1.metric("Saved runs", fmt_num(len(records), 0))
  m2.metric("Total garments", fmt_num(int(records["garment_quantity"].sum()), 0))
  top_prod = records["product_type"].mode().iloc[0]
  m3.metric("Top product", PRODUCT_LABELS.get(top_prod, top_prod.title()))

  prod_options = sorted(records["product_type"].unique().tolist())
  selected_prods = st.multiselect(
   "Filter by product",
   prod_options,
   default=prod_options,
   format_func=lambda x: PRODUCT_LABELS.get(x, x.title()),
  )
  filtered = records[records["product_type"].isin(selected_prods)] if selected_prods else records.iloc[0:0]

  display_df = filtered.copy()
  display_df["product_type"] = display_df["product_type"].map(lambda x: PRODUCT_LABELS.get(x, x.title()))
  display_df = display_df.rename(columns={
   "id": "ID",
   "product_type": "Product",
   "garment_quantity": "Quantity",
   **{k: f"{v[0]} ({v[1]})" for k, v in LABELS.items()},
   "created_at": "Created",
   "updated_at": "Updated",
  })
  with st.container(border=True):
   st.markdown("**Manage records**")
   ids=records["id"].astype(int).tolist()
   c_id, c_del, c_exp = st.columns([2, 1, 1])
   rid=c_id.selectbox("Select record ID",ids,label_visibility="collapsed")
   if c_del.button("Delete record",use_container_width=True):
    delete(int(rid))
    st.session_state["flash"]=f"Deleted record #{rid}."
    st.rerun()
   c_exp.download_button("Export CSV",records.to_csv(index=False).encode(),file_name="textile_records.csv",mime="text/csv",use_container_width=True)

  st.dataframe(display_df,use_container_width=True,hide_index=True)

  if not filtered.empty:
   with st.container(border=True):
    st.markdown("**Interactive insights**")
    insight_options = [
     "Impact Totals",
     "Average Impact per Run",
     "Impact by Product (Chart)",
     "Product Share Breakdown",
    ]
    selected_insights = st.multiselect(
     "Select insights to display",
     insight_options,
     default=["Impact Totals", "Impact by Product (Chart)"],
    )

    if "Impact Totals" in selected_insights:
     st.caption("Total environmental impact across filtered records")
     t_cols = st.columns(3)
     for i, (key, (label, unit)) in enumerate(LABELS.items()):
      t_cols[i % 3].metric(f"Total {label}", f"{fmt_num(filtered[key].sum())} {unit}")

    if "Average Impact per Run" in selected_insights:
     st.caption("Average environmental impact per saved run")
     a_cols = st.columns(3)
     for i, (key, (label, unit)) in enumerate(LABELS.items()):
      a_cols[i % 3].metric(f"Avg {label}", f"{fmt_num(filtered[key].mean())} {unit}")

    if "Impact by Product (Chart)" in selected_insights:
     chart_metric = st.selectbox(
      "Chart metric",
      list(LABELS.keys()),
      format_func=lambda k: f"{LABELS[k][0]} ({LABELS[k][1]})",
      key="insight_chart_metric",
     )
     by_product = (
      filtered.groupby("product_type", as_index=False)[chart_metric]
      .sum()
      .assign(Product=lambda d: d["product_type"].map(lambda x: PRODUCT_LABELS.get(x, x.title())))
      .set_index("Product")[[chart_metric]]
      .rename(columns={chart_metric: f"{LABELS[chart_metric][0]} ({LABELS[chart_metric][1]})"})
     )
     st.bar_chart(by_product, color="#2A835F")

    if "Product Share Breakdown" in selected_insights:
     breakdown = (
      filtered.groupby("product_type", as_index=False)
      .agg(Runs=("id", "count"), Garments=("garment_quantity", "sum"))
      .assign(
       Product=lambda d: d["product_type"].map(lambda x: PRODUCT_LABELS.get(x, x.title())),
       Share=lambda d: (d["Garments"] / d["Garments"].sum() * 100).round(1).astype(str) + "%",
      )[["Product", "Runs", "Garments", "Share"]]
      .sort_values("Garments", ascending=False)
     )
     st.dataframe(breakdown, use_container_width=True, hide_index=True)
with tabs[2]:
 metricdata=artifact.get("metrics",{})
 table=[]
 r2_vals=[]
 pass_count=0
 for target in artifact["targets"]:
  m=metricdata.get(target,{})
  r2 = m.get("r2")
  passed = r2 is not None and r2 >= artifact["pass_threshold_r2"]
  if r2 is not None:
   r2_vals.append(r2)
  if passed:
   pass_count += 1
  table.append({
   "Output":LABELS[target][0],
   "R²":round(r2, 4) if r2 is not None else None,
   "MAE":round(m.get("mae"), 2) if m.get("mae") is not None else None,
   "RMSE":round(m.get("rmse"), 2) if m.get("rmse") is not None else None,
   "Status":"✅ Pass" if passed else "❌ Fail"
  })
 k1, k2, k3 = st.columns(3)
 k1.metric("Outputs passing", f"{pass_count} / {len(artifact['targets'])}")
 k2.metric("Average R²", f"{np.mean(r2_vals):.4f}" if r2_vals else "—")
 k3.metric("Lowest R²", f"{np.min(r2_vals):.4f}" if r2_vals else "—")
 st.dataframe(pd.DataFrame(table),use_container_width=True,hide_index=True)
 st.caption(f"Pass threshold: R² ≥ {artifact['pass_threshold_r2']} for every output.")
