# 🚢 Titanic Survival Prediction — Classification ML Project

> A machine learning classification project that predicts whether a Titanic passenger **Survived** or **Did Not Survive**, served via a production-ready REST API built with **FastAPI** and **Uvicorn**.

---

## 👨‍💻 Author

**Piyush Kumar**

---

## 📌 Project Overview

This project uses the classic [Titanic dataset](https://www.kaggle.com/c/titanic) to train a binary classification model that predicts passenger survival based on key features. The trained model is deployed as a RESTful API that accepts passenger data and returns a survival prediction in real time.

---

## 🖼️ API in Action

**Test Case 1 — Did Not Survive**

Passenger: Male, Age 35, Class 3, Fare £7.25, No siblings/spouse, No parents/children.

```json
POST /predict
{
  "Pclass": 3,
  "Sex": 1,
  "Age": 35,
  "Fare": 7.25,
  "SibSp": 0,
  "Parch": 0
}
```
```json
{
  "prediction": "Did Not Survive"
}
```

---

**Test Case 2 — Survived**

Passenger: Female, Age 28, Class 1, Fare £100, 1 sibling/spouse, No parents/children.

```json
POST /predict
{
  "Pclass": 1,
  "Sex": 0,
  "Age": 28,
  "Fare": 100,
  "SibSp": 1,
  "Parch": 0
}
```
```json
{
  "prediction": "Survived"
}
```

---

## 🧠 Features Used

| Feature | Description | Values |
|---------|-------------|--------|
| `Pclass` | Passenger class | 1 = First, 2 = Second, 3 = Third |
| `Sex` | Gender | 0 = Female, 1 = Male |
| `Age` | Age in years | Numeric |
| `Fare` | Ticket fare paid | Numeric |
| `SibSp` | # of siblings/spouses aboard | Numeric |
| `Parch` | # of parents/children aboard | Numeric |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.x |
| ML Library | Scikit-learn |
| API Framework | FastAPI |
| Server | Uvicorn |
| API Docs | Swagger UI (auto-generated) |
| Data | Titanic Dataset (Kaggle) |

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/PIYUSHKUMAR371/Titanic-Survival-Prediction-Classification-.git
cd Titanic-Survival-Prediction-Classification-
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the API Server

```bash
uvicorn main:app --reload
```

The server will start at: `http://127.0.0.1:8000`

### 4. Access Swagger UI

Open your browser and go to:

```
http://127.0.0.1:8000/docs
```

You'll see the interactive API documentation where you can test predictions directly.

---

## 📡 API Endpoint

### `POST /predict`

**Request Body:**

```json
{
  "Pclass": 1,
  "Sex": 0,
  "Age": 28,
  "Fare": 100.0,
  "SibSp": 1,
  "Parch": 0
}
```

**Response:**

```json
{
  "prediction": "Survived"
}
```

**cURL Example:**

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "Pclass": 1,
  "Sex": 0,
  "Age": 28,
  "Fare": 100,
  "SibSp": 1,
  "Parch": 0
}'
```

---

## 📁 Project Structure

```
Titanic-Survival-Prediction-Classification-/
│
├── main.py                  # FastAPI app and /predict endpoint
├── model.pkl                # Trained ML model (serialized)
├── train.py                 # Model training script
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## 📊 Model Details

- **Task:** Binary Classification (Survived / Did Not Survive)
- **Algorithm:** *(e.g., Logistic Regression / Random Forest — update with your actual model)*
- **Training Data:** Titanic dataset from Kaggle
- **Encoding:** `Sex` is label-encoded (Female = 0, Male = 1)

---

## ✅ Response Reference

| Prediction | Meaning |
|------------|---------|
| `"Survived"` | Model predicts passenger survived |
| `"Did Not Survive"` | Model predicts passenger did not survive |

---

## 📦 Requirements

```
fastapi
uvicorn
scikit-learn
pandas
numpy
pydantic
```

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙌 Acknowledgements

- [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Scikit-learn](https://scikit-learn.org/)
