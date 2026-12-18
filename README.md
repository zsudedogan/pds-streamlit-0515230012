# Online Shopping Purchase Prediction

**Predicting Customer Purchase Intention Using Machine Learning**

An interactive, end-to-end **Streamlit** classification dashboard built for the **Programming for Data Science** term project. The application analyzes real e-commerce browsing session data and predicts whether an online store visitor will complete a purchase (`Revenue = True`) or leave without buying (`Revenue = False`).

---

## Student & Submission Information

* **Student Name:** Zeynep Sude Doğan
* **Student Number:** `0515230012`
* **Course:** Programming for Data Science — Term Project
* **Public GitHub Repository:** [https://github.com/zsudedogan/pds-streamlit-0515230012](https://github.com/zsudedogan/pds-streamlit-0515230012)
* **Live Streamlit App:** [https://pds-app-0515230012-yprmyekjheftvb44enhwju.streamlit.app/](https://pds-app-0515230012-yprmyekjheftvb44enhwju.streamlit.app/)

---

## Business Problem & Real-World Relevance

E-commerce companies invest heavily in acquiring online traffic, yet the vast majority of visitor sessions end without a purchase (in this dataset, **84.53%** of sessions do not convert and only **15.47%** complete a purchase). Predicting purchase intention from live browsing signals enables businesses to:

1. **Improve digital marketing ROI** by focusing personalized offers on high-intent or borderline shoppers.
2. **Understand customer browsing behavior** across administrative, informational, and product-related pages.
3. **Optimize website user experience (UX)** by diagnosing high bounce and exit friction points.
4. **Increase conversion rates** and support data-driven merchandising and seasonal campaign planning.

---

## Dataset Description & Citation

* **Dataset Name:** Online Shoppers Purchasing Intention Dataset
* **Official Source:** [UCI Machine Learning Repository (ID: 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
* **DOI:** [https://doi.org/10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q)
* **Citation:** Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
* **Dimensions:** `12,330` unique customer sessions (rows) × `18` columns (`17` predictive variables + `1` binary target `Revenue`)
* **Missing Values:** `0` missing values across all columns
* **Target Distribution (`Revenue`):**
  * `False` (No Purchase): `10,422` sessions (`84.53%`)
  * `True` (Purchase Completed): `1,908` sessions (`15.47%`)
* **Feature Composition:** `10` numeric attributes (`Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`) and `7` categorical/nominal attributes (`Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, `Weekend`).

---

## Technologies Used

* **Python 3**
* **Streamlit** — Interactive web application framework (`st.tabs`, `st.sidebar`, `st.columns`, `st.dataframe`, `st.metric`, `st.selectbox`, `st.slider`, `st.number_input`, `st.form`, `st.pyplot`, `@st.cache_data`, `@st.cache_resource`)
* **Pandas & NumPy** — Data manipulation and statistical analysis
* **Matplotlib & Seaborn** — Publication-quality statistical visualizations
* **Scikit-learn** — Leakage-free `Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder(handle_unknown='ignore')`, `RandomForestClassifier`, `KNeighborsClassifier`, stratified splitting, cross-validation, and evaluation metrics

---

## Application Structure (Six Tabs)

1. **Tab 1 — Data Overview:** Introduces the business problem, dataset source and citation, row definition, interactive data preview, verified dimensions, schema/data types, descriptive statistics (`describe()`), missing-value audit, and `Revenue` class distribution with a class imbalance explanation.
2. **Tab 2 — Data Visualization:** Provides three interactive Matplotlib/Seaborn chart types (**Scatter Plot**, **Histogram**, and **Box Plot**) with variable selectors and real data-grounded 2–4 sentence interpretations under every chart.
3. **Tab 3 — Data Pre-processing:** Demonstrates five structured pre-processing analyses and steps (**Missing Value Analysis**, **Correlation Heatmap & Redundancy Check**, **OneHotEncoder Categorical Encoding**, **Scale Check & StandardScaler**, and **IQR Outlier Analysis**) with explicit before/after comparisons and a clear **Data Leakage Prevention** architecture.
4. **Tab 4 — Feature Importance & Selection:** Fits a `RandomForestClassifier` strictly on the **80% stratified training set**, displays descending sorted importance tables and a horizontal bar chart, connects the top predictors (`PageValues`, `ExitRates`, `ProductRelated_Duration`, `ProductRelated`) back to Tab 2 findings, includes a leakage-free Top-6 vs. Full-17 feature comparison, and justifies why PCA is not applied.
5. **Tab 5 — Classification Model:** Explains and evaluates a leakage-free **`KNeighborsClassifier(n_neighbors=5)`** `Pipeline` trained on an 80/20 stratified split (`random_state=42`). Reports actual held-out test metrics (**Accuracy**, **Error Rate**, **Precision**, **Recall**, **F1-Score**, and **Confusion Matrix**), discusses imbalanced-class limitations relative to the `84.53%` majority baseline, and compares candidate `k` values using **training-set-only 5-fold Stratified Cross-Validation**.
6. **Tab 6 — Make a Prediction:** Offers a structured 4-section `st.form` covering all **17 predictive variables** (*Browsing Behavior*, *Page Activity and Duration*, *Visitor Characteristics*, and *Technical and Session Information*). Passes inputs through the **exact same fitted `Pipeline`** to display *Purchase Likely* / *Purchase Unlikely*, class probabilities, visible model Accuracy and Error Rate, and a clear disclaimer.

---

## Project Structure

```text
online-shopping-prediction/
├── app.py                              # Main Streamlit application entry point
├── requirements.txt                    # Python dependencies for local & Streamlit Cloud deployment
├── README.md                           # Project documentation, references, and AI Use Statement
├── data/
│   └── online_shoppers_intention.csv   # Official UCI dataset (12,330 rows, 18 columns)
└── src/
    ├── __init__.py
    ├── data_loader.py                  # Cached dataset loading & feature metadata
    ├── modeling.py                     # Leakage-free Pipeline, RF feature importance & kNN model
    ├── styles.py                       # Corporate e-commerce BI styling & palette
    ├── tabs_eda.py                     # Tabs 1–3 (Overview, Visualization, Pre-processing)
    └── tabs_ml.py                      # Tabs 4–6 (Feature Importance, Model, Prediction)
```

---

## Installation & Local Execution

1. **Clone the repository:**
   ```bash
   git clone https://github.com/zsudedogan/pds-streamlit-0515230012.git
   cd pds-streamlit-0515230012
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   # .venv\Scripts\activate         # Windows
   ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   Open the local URL displayed in your terminal (typically `http://localhost:8501`).

---

## References

1. Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
2. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31(10), 6893–6908.
3. Streamlit Documentation: https://docs.streamlit.io
4. Scikit-learn Documentation (`Pipeline`, `ColumnTransformer`, `KNeighborsClassifier`, `RandomForestClassifier`): https://scikit-learn.org/stable/
5. Pandas, Matplotlib, and Seaborn Official Documentation: https://pandas.pydata.org | https://matplotlib.org | https://seaborn.pydata.org

---

## AI Use Statement

In accordance with the course Academic Integrity guidelines, I declare the use of an AI coding assistant (**Antigravity / Google Gemini**) during the development of this project:

* **What the AI tool assisted with:** Structuring the modular Streamlit codebase (`app.py` and `src/` modules), drafting custom CSS dashboard styling, writing clean scikit-learn `Pipeline` / `ColumnTransformer` syntax to prevent data leakage, formatting Matplotlib/Seaborn visualizations, and drafting documentation structure.
* **How outputs were checked and verified:** I downloaded and inspected the official UCI CSV file directly to verify its exact dimensions (`12,330 × 18`), zero missing values, data types, and `Revenue` class distribution (`84.53%` False / `15.47%` True). Every statistic, feature importance ranking, confusion matrix count, and model metric (`Accuracy`, `Error Rate`, `Precision`, `Recall`, `F1-Score`) was executed and verified locally on the real dataset. I tested all six tabs, interactive selectors, and the 17-variable prediction form locally and on Streamlit Community Cloud, and reviewed all code and data science concepts so that I can explain every design decision independently.
