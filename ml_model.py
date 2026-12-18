import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


def train_model():

    data = pd.read_csv(
        "data/mining_data.csv"
    )

    features = [
        "rainfall",
        "equipment_downtime",
        "blasting_delay",
        "working_hours",
        "equipment_availability"
    ]

    X = data[features]

    y = data["production"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    return model


def predict_production(
    rainfall,
    equipment_downtime,
    blasting_delay,
    working_hours,
    equipment_availability
):

    model = train_model()

    new_data = pd.DataFrame({

        "rainfall": [
            rainfall
        ],

        "equipment_downtime": [
            equipment_downtime
        ],

        "blasting_delay": [
            blasting_delay
        ],

        "working_hours": [
            working_hours
        ],

        "equipment_availability": [
            equipment_availability
        ]

    })

    prediction = model.predict(
        new_data
    )[0]

    return round(
        prediction,
        2
    )


def get_ml_prediction():

    predicted_production = predict_production(
        rainfall=18,
        equipment_downtime=8,
        blasting_delay=3,
        working_hours=9,
        equipment_availability=92
    )

    target = 2500

    shortfall = max(
        0,
        target - predicted_production
    )

    shortfall = round(
        shortfall,
        2
    )

    shortfall_percentage = (
        shortfall / target
    ) * 100

    shortfall_percentage = round(
        shortfall_percentage,
        2
    )

    if shortfall_percentage >= 20:

        risk = "HIGH"

    elif shortfall_percentage >= 10:

        risk = "MEDIUM"

    else:

        risk = "LOW"

    return {

        "predicted_production":
            predicted_production,

        "target":
            target,

        "shortfall":
            shortfall,

        "shortfall_percentage":
            shortfall_percentage,

        "risk":
            risk

    }