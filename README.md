# Textile Sustainability Multi-Product Regression

## Products included
Shirt, jeans, towel, bedsheet, hoodie, pair of socks, polo shirt, scarf.

## Inputs / targets
Inputs: garment quantity and product type.
Outputs: water (L), carbon emissions (kg CO2e), energy (kWh), solid waste (kg), wastewater (L), chemical use (kg).

## Linear Regression
Uses `sklearn.linear_model.LinearRegression(fit_intercept=False)`. Product-specific quantity columns encode separate linear impact slopes for each product. There is no fitted intercept.

## Run
```bash
pip install -r requirements.txt
jupyter notebook
```
Run all cells in `textile_sustainability_training.ipynb` to clean, visualize, train, test, and save the model only if every output R² >= 0.80.

Then:
```bash
streamlit run streamlit_app.py
```
The Streamlit app supports predictions and database CRUD: Create, Read, Update (recalculates impacts), Delete, and CSV export. SQLite database is created automatically.

## Synthetic data disclaimer
This dataset has 1,440 synthetic rows (180 per product) with illustrative per-unit factors and small random variation. It is not measured factory data or a certified LCA. Strong test metrics indicate consistency with synthetic assumptions, not real-world accuracy.
