from flask import Flask, render_template, request, jsonify
import pandas as pd

from ml_model import (
    get_ml_prediction,
    predict_production
)


app = Flask(__name__)


# =========================================================
# CONFIGURATION
# =========================================================

PRODUCTION_TARGET = 2500

TOTAL_RESERVE = 107.75


# =========================================================
# EXPLORATION DATA
# =========================================================

def load_exploration_data():

    return pd.read_csv(
        "data/exploration_data.csv"
    )


def calculate_exploration_score(row):

    score = (

        row["satellite_indicator"]
        + row["geological_indicator"]
        + row["soil_indicator"]
        + row["vegetation_index"]

    ) / 4


    return round(
        score * 100,
        2
    )


def get_exploration_zones():

    data = load_exploration_data()

    zones = []


    for _, row in data.iterrows():

        score = calculate_exploration_score(
            row
        )


        zones.append({

            "name":
                row["zone"],

            "lat":
                float(row["latitude"]),

            "lon":
                float(row["longitude"]),

            "satellite":
                float(row["satellite_indicator"]),

            "geological":
                float(row["geological_indicator"]),

            "soil":
                float(row["soil_indicator"]),

            "vegetation":
                float(row["vegetation_index"]),

            "score":
                score

        })


    return zones


# =========================================================
# RISK CALCULATION
# =========================================================

def calculate_risk(shortfall_percentage):

    if shortfall_percentage >= 20:

        return "HIGH"

    elif shortfall_percentage >= 10:

        return "MEDIUM"

    return "LOW"


# =========================================================
# AI RECOMMENDATION ENGINE
# =========================================================

def generate_recommendation(

    risk,
    rainfall,
    equipment_downtime,
    blasting_delay,
    working_hours,
    equipment_availability

):

    recommendations = []


    # Equipment

    if equipment_downtime >= 20:

        recommendations.append(
            "High equipment downtime detected. "
            "Prioritize maintenance and consider "
            "reallocating backup equipment."
        )

    elif equipment_downtime >= 10:

        recommendations.append(
            "Equipment downtime is elevated. "
            "Schedule preventive maintenance."
        )


    # Blasting

    if blasting_delay >= 10:

        recommendations.append(
            "Significant blasting delays detected. "
            "Review blasting schedules and preparation."
        )

    elif blasting_delay >= 5:

        recommendations.append(
            "Blasting delays are affecting operations. "
            "Optimize blast planning."
        )


    # Weather

    if rainfall >= 60:

        recommendations.append(
            "Heavy rainfall may affect mining operations. "
            "Adjust the mining schedule and prioritize "
            "suitable working zones."
        )

    elif rainfall >= 30:

        recommendations.append(
            "Moderate rainfall detected. "
            "Monitor weather conditions closely."
        )


    # Working hours

    if working_hours < 7:

        recommendations.append(
            "Low working hours detected. "
            "Optimize shift planning and operating time."
        )


    # Equipment availability

    if equipment_availability < 60:

        recommendations.append(
            "Equipment availability is low. "
            "Consider redeploying available equipment "
            "to high-output zones."
        )

    elif equipment_availability < 80:

        recommendations.append(
            "Equipment availability is below the preferred "
            "level. Review maintenance and allocation."
        )


    if not recommendations:

        recommendations.append(
            "Current operating conditions appear stable. "
            "Continue monitoring weather, equipment "
            "performance and blasting activities."
        )


    if risk == "HIGH":

        title = (
            "🚨 Immediate corrective action recommended"
        )

    elif risk == "MEDIUM":

        title = (
            "⚠️ Optimize operations to reduce production risk"
        )

    else:

        title = (
            "✅ Production conditions are currently stable"
        )


    return {

        "title":
            title,

        "messages":
            recommendations

    }


# =========================================================
# BUILD PREDICTION RESULT
# =========================================================

def build_prediction_result(

    rainfall,
    equipment_downtime,
    blasting_delay,
    working_hours,
    equipment_availability

):

    predicted_production = predict_production(

        rainfall,

        equipment_downtime,

        blasting_delay,

        working_hours,

        equipment_availability

    )


    shortfall = max(

        0,

        PRODUCTION_TARGET - predicted_production

    )


    shortfall = round(
        shortfall,
        2
    )


    shortfall_percentage = (

        shortfall /
        PRODUCTION_TARGET

    ) * 100


    shortfall_percentage = round(

        shortfall_percentage,

        2

    )


    risk = calculate_risk(
        shortfall_percentage
    )


    recommendation = generate_recommendation(

        risk,

        rainfall,

        equipment_downtime,

        blasting_delay,

        working_hours,

        equipment_availability

    )


    return {

        "predicted_production":
            predicted_production,

        "target":
            PRODUCTION_TARGET,

        "shortfall":
            shortfall,

        "shortfall_percentage":
            shortfall_percentage,

        "risk":
            risk,

        "recommendation":
            " ".join(
                recommendation["messages"]
            ),

        "recommendation_title":
            recommendation["title"],

        "recommendation_items":
            recommendation["messages"]

    }


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/")
def home():

    # Default demo conditions

    result = build_prediction_result(

        rainfall=18,

        equipment_downtime=8,

        blasting_delay=3,

        working_hours=9,

        equipment_availability=92

    )


    zones = get_exploration_zones()


    dashboard_data = {

        "total_reserve":
            TOTAL_RESERVE,

        "predicted_production":
            result["predicted_production"],

        "production_target":
            result["target"],

        "expected_shortfall":
            result["shortfall"],

        "risk_score":
            result["shortfall_percentage"],

        "risk":
            result["risk"],

        "satellite_indicator":
            0.86,

        "geological_indicator":
            0.91,

        "soil_indicator":
            0.72,

        "vegetation_indicator":
            0.64,

        "exploration_score":
            zones[0]["score"],

        "recommendation_title":
            result["recommendation_title"],

        "recommendation_text":
            result["recommendation"],

        "exploration_zones":
            zones

    }


    return render_template(

        "index.html",

        data=dashboard_data

    )


# =========================================================
# EXPLORATION API
# =========================================================

@app.route(
    "/exploration-data",
    methods=["GET"]
)
def exploration_data():

    try:

        zones = get_exploration_zones()


        return jsonify({

            "success":
                True,

            "zones":
                zones

        })


    except Exception as error:

        return jsonify({

            "success":
                False,

            "error":
                str(error)

        }), 500


# =========================================================
# PRODUCTION PREDICTION API
# =========================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    try:

        data = request.get_json()


        rainfall = float(
            data["rainfall"]
        )

        equipment_downtime = float(
            data["equipment_downtime"]
        )

        blasting_delay = float(
            data["blasting_delay"]
        )

        working_hours = float(
            data["working_hours"]
        )

        equipment_availability = float(
            data["equipment_availability"]
        )


        # Validation

        if rainfall < 0:

            return jsonify({

                "error":
                    "Rainfall cannot be negative."

            }), 400


        if equipment_downtime < 0:

            return jsonify({

                "error":
                    "Equipment downtime cannot be negative."

            }), 400


        if blasting_delay < 0:

            return jsonify({

                "error":
                    "Blasting delay cannot be negative."

            }), 400


        if working_hours <= 0:

            return jsonify({

                "error":
                    "Working hours must be greater than zero."

            }), 400


        if (

            equipment_availability < 0

            or

            equipment_availability > 100

        ):

            return jsonify({

                "error":
                    "Equipment availability must be between 0 and 100."

            }), 400


        result = build_prediction_result(

            rainfall,

            equipment_downtime,

            blasting_delay,

            working_hours,

            equipment_availability

        )


        return jsonify({

            **result

        })


    except Exception as error:

        return jsonify({

            "error":
                str(error)

        }), 400


# =========================================================
# HEALTH CHECK
# =========================================================

@app.route("/health")
def health():

    return jsonify({

        "status":
            "online",

        "ai_model":
            "available",

        "exploration_data":
            "available",

        "system":
            "MOIL Smart Mining AI"

    })


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )