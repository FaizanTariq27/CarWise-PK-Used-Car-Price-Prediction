# 🚗 CarWise PK: Used Car Price Prediction & Deal Detection

A complete machine learning project that predicts the fair market price of a used car in Pakistan and tells you whether a seller's asking price is a good deal. It is trained on real PakWheels listings and comes with an easy web app built with Gradio.

🎯 **Project Overview**

Buying or selling a used car is hard because prices change a lot with the make, model, age, mileage and city. This project solves that by predicting a fair price from basic car details and comparing it with the seller's asking price. The result is labelled as **Good Deal**, **Fair Price** or **Overpriced**. Two models (Random Forest and LightGBM) are tuned and compared, and the best one is used in the app.

✨ **Key Features**

- **Price Prediction**: Predicts the fair price of a used car from name, city, year, mileage, engine, transmission and fuel
- **Deal Detection**: Labels any asking price as Good Deal, Fair Price or Overpriced (±15% tolerance)
- **Multi-Model Comparison**: Trains and evaluates 2 models (Random Forest and LightGBM) ⭐
- **Large Real Dataset**: Trained on 60,449 cleaned PakWheels listings
- **Hyperparameter Tuning**: RandomizedSearchCV with 5-fold cross-validation
- **Log-Price Modelling**: Handles skewed prices by learning log(1 + price)
- **Clean Pipeline**: Imputation and one-hot encoding in one saved scikit-learn pipeline
- **Interactive Web App**: Gradio interface with colour-coded results (🟢 🟡 🔴)

🛠️ **Tech Stack**

- **Language**: Python
- **Machine Learning**: Scikit-learn, LightGBM
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib
- **Model Saving**: Joblib
- **Web App**: Gradio
- **Development**: Jupyter Notebook / Kaggle Notebook

📊 **Dataset**

- **Source**: Pakistan Used Cars Dataset (PakWheels listings) from Kaggle
- **Raw Size**: 61,919 listings, 15 columns
- **After Cleaning**: 60,449 listings
- **Target**: Price in PKR (100,000 to 9,995,000, median about 2.47 million)
- **Coverage**: Model years 1980 to 2025, 66 car makes, 123 city/province values
- **Features Used**: Car make, model frequency, city, year, mileage, engine capacity, transmission, fuel, car age
- **Split**: 70% training | 15% validation | 15% testing

🧹 **Data Preparation**

- Cleaned column names and converted price, mileage, engine and year from text to numbers
- Removed 853 "Call for price" listings and converted prices from lacs to rupees
- Filtered unrealistic values (year outside 1980 to 2026, mileage above 1,000,000 km, engine outside 300 to 10,000 cc)
- Created **car age** (2026 minus model year), **car make** (first word of the name) and **model frequency**
- Used **log(1 + price)** as the training target because prices are skewed
- Preprocessing: median imputation for numbers, most-frequent imputation and one-hot encoding for categories (191 columns)

🔬 **Model Comparison**

| Model | MAE (PKR) | RMSE (PKR) | R² (Validation) | Key Features |
|-------|---|---|---|---|
| **Random Forest** ⭐ BEST | **324,431** | **850,474** | **0.828** | 500 trees, strong on tabular data, most accurate |
| **LightGBM** | 362,413 | 919,386 | 0.799 | Fast gradient boosting, 800 trees |

### Model Details

**Random Forest (Best Performer)** ⭐ RECOMMENDED
- Best parameters: `n_estimators=500`, `max_depth=None`, `min_samples_split=2`, `max_features=0.5`
- Lowest error and highest R² on the validation set
- Stable results: the test scores are very close to the validation scores

**LightGBM**
- Best parameters: `n_estimators=800`, `learning_rate=0.03`, `num_leaves=127`, `subsample=0.8`, `colsample_bytree=0.7`
- Faster to train, but slightly less accurate than Random Forest here

**Training Configuration**
- Search: RandomizedSearchCV (12 candidates for Random Forest, 15 for LightGBM)
- Cross-validation: 5-fold KFold
- Scoring: negative RMSE
- Random state: 42
- Best model chosen on the validation set, test set used only once at the end

📈 **Performance Metrics**

**Final Test Results (Random Forest)** ⭐
| Metric | Value |
|--------|-------|
| MAE | 326,982 PKR |
| RMSE | 871,476 PKR |
| R² | 0.82 |

- An average error of about 327,000 PKR is roughly 13% of the median car price
- The model explains about 82% of the price variation on unseen cars

🎯 **Deal Detection**

The predicted fair price is compared with the asking price:

`difference % = (asking price − predicted price) ÷ predicted price × 100`

| Status | Difference | Meaning |
|--------|-----------|---------|
| 🟢 GOOD DEAL | −15% or lower | Asking price is well below the fair price |
| 🟡 FAIR PRICE | −15% to +15% | Asking price is close to the fair price |
| 🔴 OVERPRICED | Above +15% | Asking price is well above the fair price |

**Example**: Toyota Corolla 2021 (50,000 km, 1800 cc, automatic) is predicted at Rs. 2,821,187. At an asking price of Rs. 3,500,000, the difference is +24.06%, so it is marked **OVERPRICED**.

🖥️ **Web App**

A Gradio app lets you enter the car details and asking price, then shows the predicted fair price, the percentage difference and the deal status.

**Honda City 2017**

![Honda City test](Test_Images/Test_Honda_City.png)

**Suzuki Alto 2024**

![Suzuki Alto test](Test_Images/Test_Suzuki_alto.png)

**Suzuki Mehran**

![Suzuki Mehran test](Test_Images/Test_Suzuki_mehran.png)

**Toyota Corolla Altis 2014**

![Toyota Corolla Altis test](Test_Images/Test_toyota_altis.png)

**Sample test of 10 different cars**

| Car | Year | Mileage | Predicted Fair Price | Asking Price | Difference | Deal Status |
|-----|------|---------|----------------------|--------------|------------|-------------|
| Toyota Corolla | 2020 | 50,000 | Rs. 5,385,053 | Rs. 6,200,000 | +15.13% | 🔴 OVERPRICED |
| Suzuki Cultus | 2018 | 65,000 | Rs. 2,215,399 | Rs. 2,100,000 | -5.21% | 🟡 FAIR PRICE |
| Honda Civic | 2019 | 40,000 | Rs. 2,812,468 | Rs. 5,800,000 | +106.22% | 🔴 OVERPRICED |
| Toyota Corolla | 2005 | 150,000 | Rs. 2,389,101 | Rs. 1,300,000 | -45.59% | 🟢 GOOD DEAL |
| Suzuki Alto | 2021 | 20,000 | Rs. 2,701,452 | Rs. 2,400,000 | -11.16% | 🟡 FAIR PRICE |
| Honda City | 2015 | 90,000 | Rs. 2,858,799 | Rs. 2,000,000 | -30.04% | 🟢 GOOD DEAL |
| Toyota Fortuner | 2022 | 15,000 | Rs. 207,260 | Rs. 15,000,000 | +7137.30% | 🔴 OVERPRICED |
| Suzuki Mehran | 2010 | 120,000 | Rs. 868,352 | Rs. 750,000 | -13.63% | 🟡 FAIR PRICE |
| Kia Sportage | 2020 | 35,000 | Rs. 4,731,271 | Rs. 7,500,000 | +58.52% | 🔴 OVERPRICED |
| Toyota Vitz | 2017 | 70,000 | Rs. 3,273,714 | Rs. 2,900,000 | -11.42% | 🟡 FAIR PRICE |

🚀 **Quick Start**

### Prerequisites
```
Python 3.8+
Jupyter Notebook (or a Kaggle / Colab account)
```

### Installation

1. **Clone Repository**
```bash
git clone https://github.com/FaizanTariq27/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
```

2. **Install Dependencies**
```bash
pip install numpy pandas matplotlib scikit-learn lightgbm gradio joblib jupyter
```

3. **Download Dataset**
   - Dataset is not included in the repository
   - Download the PakWheels Pakistan Used Cars dataset from Kaggle
   - Save `PakWheels Dataset.csv` anywhere on your computer

4. **Update Paths in the Notebook**
   - Change the CSV path in the "Get Dataset" cell to your local file
   - Change `MODEL_DIR` (default `/kaggle/working/models`) to a local folder such as `Model_Weights`

### Run the Notebook

```bash
jupyter notebook "Used-Car-Price-Prediction-Deal-Detection.ipynb"
```

The notebook will:
- Load, clean and explore the data
- Create features and split into train/validation/test sets
- Train and tune Random Forest and LightGBM
- Compare models and test the best one
- Save the model, preprocessor and settings with Joblib
- Launch the Gradio web app (`demo.launch(share=True)`)

📁 **Project Structure**

```
YOUR-REPO-NAME/
├── Model_Weights/
│   ├── best_model_name.pkl                              # Name of the best model
│   ├── feature_columns.pkl                              # Feature list
│   ├── lightgbm.pkl                                     # Trained LightGBM model
│   ├── model_freq_map.pkl                               # Car name frequency map
│   └── preprocessor.pkl                                 # Saved preprocessing pipeline
├── Test_Images/
│   ├── Test_Honda_City.png                              # App test 1
│   ├── Test_Suzuki_alto.png                             # App test 2
│   ├── Test_Suzuki_mehran.png                           # App test 3
│   └── Test_toyota_altis.png                            # App test 4
├── .gitignore
├── Car_Price_Prediction_Project_Report.docx             # Project report
├── Used-Car-Price-Prediction-Deal-Detection.ipynb       # Main notebook
└── README.md
```

> **Note**: The trained Random Forest model (`best_model.pkl`, the best model) is not included because the file is too large for GitHub. Run the notebook to train and save it again.

📚 **What's Inside the Notebook**

1. **Data Loading & Cleaning**
   - Load the PakWheels CSV
   - Clean text columns, remove invalid rows, convert lacs to rupees

2. **Exploration & Features**
   - Price, mileage and model-year plots
   - Car age, make and model frequency
   - Log transform of the target

3. **Model Training**
   - Scikit-learn preprocessing pipeline
   - Random Forest and LightGBM with RandomizedSearchCV
   - Best model selection on the validation set

4. **Evaluation & Saving**
   - MAE, RMSE and R² on validation and test sets
   - Save model, preprocessor, feature list and frequency map

5. **Prediction & Web App**
   - `predict_price()` and `detect_deal()` functions
   - Gradio interface and a 10-car sample test

🔌 **Key Code Snippets**

**Log Transform of the Target**
```python
df["log_price"] = np.log1p(df["price"])
```

**Deal Detection**
```python
def detect_deal(predicted_price, asking_price, model_mae_percent=15):
    difference_percent = ((asking_price - predicted_price) / predicted_price) * 100
    threshold = model_mae_percent

    if difference_percent <= -threshold:
        status = "GOOD DEAL"
    elif difference_percent <= threshold:
        status = "FAIR PRICE"
    else:
        status = "OVERPRICED"

    return status, difference_percent
```

**Predict a Price**
```python
car = {
    "name": "Toyota Corolla",
    "province": "Islamabad",
    "year": 2021,
    "mileage": 50000,
    "engine": 1800,
    "transmission": "Automatic",
    "fuel": "Petrol"
}

fair_price = predict_price(car)
status, diff = detect_deal(fair_price, 3_500_000)
print(f"Fair price: Rs. {fair_price:,.0f} | {status} ({diff:+.2f}%)")
```

📊 **Results & Analysis**

- **Best Model**: Random Forest with R² = 0.82 on the test set ⭐
- **Average Error**: about 327,000 PKR (roughly 13% of the median price)
- **Key Finding**: Random Forest beat LightGBM on this dataset
- **Stable Model**: Validation and test scores are very close, so no overfitting
- **Works Well For**: Common cheap and mid-range cars (Alto, Cultus, Mehran, Vitz, Corolla)
- **Needs Improvement**: Some expensive cars (Fortuner, Civic, Sportage) are under-predicted

**Model Comparison Summary**
```
Random Forest:  ████████████████████████░░░░ R² 0.828  ⭐ RECOMMENDED
LightGBM:       ██████████████████████░░░░░░ R² 0.799
```

🎓 **Educational Value**

This project demonstrates:
- ✅ A complete machine learning workflow on real data
- ✅ Data cleaning and feature engineering
- ✅ Log transformation of a skewed target
- ✅ Scikit-learn pipelines and preprocessing
- ✅ Hyperparameter tuning with cross-validation
- ✅ Model comparison and honest test evaluation
- ✅ Saving and reloading models with Joblib
- ✅ Turning a model into a simple web app

⚠️ **Known Limitations**

- Prices written in crore may be parsed too low; the highest cleaned price is capped at 9,995,000, which hurts expensive cars
- The car model name is encoded only by frequency, so similar cars can get similar predictions
- Useful columns such as assembly (local/imported), body type and features are not used yet
- The deal threshold (±15%) is fixed, not calculated from the model's error

💡 **Future Improvements**

- [ ] Fix crore price parsing and retrain
- [ ] Use the car model name (e.g. "Toyota Corolla") as a real feature
- [ ] Add assembly, body type and features columns
- [ ] Set the deal threshold from the model's measured percentage error
- [ ] Add a feature importance chart
- [ ] Show a price range instead of a single number
- [ ] Deploy the app permanently on Hugging Face Spaces

⚠️ **Disclaimer**

This project is for **educational purposes only**. Predicted prices are estimates based on past listings and should not be treated as an official valuation. Always check current market prices before buying or selling a car.

📝 **Project Report**

For the full project explanation, see the report:
- **Report**: `Car_Price_Prediction_Project_Report.docx`

Includes:
- Problem statement and objectives
- Dataset and methodology
- Model results and deal detection
- Web app tests and future work

👤 **Author**

**Faizan Tariq**
Computer Science Graduate, Air University, Islamabad
AI/ML Engineer and Software Developer

📄 **License**

Free to use for educational and research purposes.

🙋 **Questions & Support**

For questions about this project:
- Review the project report for detailed explanations
- Check the Jupyter notebook for implementation details
- Examine the sample tests for performance examples
