# ============================================
# TITANIC SURVIVAL PREDICTION API
# ============================================

# Import FastAPI framework
from fastapi import FastAPI

# Import BaseModel for request validation
from pydantic import BaseModel

# Import pandas for dataframe creation
import pandas as pd

# Import joblib for loading trained model
import joblib


# ============================================
# CREATE FASTAPI APPLICATION
# ============================================

# Create FastAPI app instance
app = FastAPI()


# ============================================
# LOAD TRAINED MACHINE LEARNING MODEL
# ============================================

# Load saved Random Forest model
model = joblib.load(
    "outputs/models/random_forest_model.pkl"
)


# ============================================
# DEFINE INPUT DATA SCHEMA
# ============================================

# This class defines the structure
# of user input data.
#
# FastAPI automatically validates:
# - datatype
# - required fields
# - request structure

class PassengerData(BaseModel):

    Pclass: int
    Sex: int
    Age: float
    Fare: float
    SibSp: int
    Parch: int


# ============================================
# HOME ROUTE
# ============================================

# Simple route to test whether API is running

@app.get("/")
def home():

    return {
        "message": "Titanic Survival Prediction API is Running"
    }


# ============================================
# PREDICTION ROUTE
# ============================================

# This endpoint receives user input,
# processes features,
# and predicts survival.

@app.post("/predict")
def predict(data: PassengerData):


    # ============================================
    # CONVERT USER INPUT INTO DATAFRAME
    # ============================================

    # Machine learning models expect
    # tabular dataframe-like input.

    input_data = pd.DataFrame([{

        "Pclass": data.Pclass,
        "Sex": data.Sex,
        "Age": data.Age,
        "Fare": data.Fare,
        "SibSp": data.SibSp,
        "Parch": data.Parch

    }])


    # ============================================
    # FEATURE ENGINEERING
    # ============================================

    # Recreate engineered features
    # used during training.


    # --------------------------------------------
    # FAMILY SIZE
    # --------------------------------------------

    # Total family members onboard

    input_data['FamilySize'] = (

        input_data['SibSp']
        + input_data['Parch']
        + 1

    )


    # --------------------------------------------
    # IS ALONE
    # --------------------------------------------

    # Check whether passenger was alone

    input_data['IsAlone'] = (

        input_data['FamilySize'] == 1

    ).astype(int)


    # --------------------------------------------
    # EMBARKED
    # --------------------------------------------

    # During training,
    # Embarked was encoded numerically.
    #
    # We use default value:
    # S = 2
    #
    # (Most common embarkation point)

    input_data['Embarked'] = 2


    # --------------------------------------------
    # AGE GROUP
    # --------------------------------------------

    # Recreate age categories

    age = input_data['Age'][0]

    if age < 18:

        input_data['AgeGroup'] = 0

    elif age < 35:

        input_data['AgeGroup'] = 1

    elif age < 60:

        input_data['AgeGroup'] = 2

    else:

        input_data['AgeGroup'] = 3


    # --------------------------------------------
    # FARE CATEGORY
    # --------------------------------------------

    # Recreate fare categories

    fare = input_data['Fare'][0]

    if fare < 10:

        input_data['FareCategory'] = 0

    elif fare < 30:

        input_data['FareCategory'] = 1

    elif fare < 100:

        input_data['FareCategory'] = 2

    else:

        input_data['FareCategory'] = 3


    # ============================================
    # REORDER FEATURES
    # ============================================

    # IMPORTANT:
    # Feature order must match
    # training dataset order.

    input_data = input_data[

        ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'FamilySize', 'IsAlone', 'AgeGroup', 'FareCategory']

    ]


    # ============================================
    # DEBUGGING OUTPUT
    # ============================================

    # Print dataframe for debugging

    print("\nInput Data:")
    print(input_data)


    # ============================================
    # MAKE PREDICTION
    # ============================================

    # Generate prediction

    prediction = model.predict(input_data)[0]


    # ============================================
    # CONVERT PREDICTION INTO TEXT
    # ============================================

    # Convert:
    # 1 -> Survived
    # 0 -> Did Not Survive

    result = (

        "Survived"

        if prediction == 1

        else "Did Not Survive"

    )


    # ============================================
    # RETURN API RESPONSE
    # ============================================

    return {

        "prediction": result

    }