from flask import Flask, jsonify, render_template, request
from pymongo import MongoClient
from datetime import datetime
import os

app = Flask(__name__)

# MongoDB connection setup
client = MongoClient(
    "mongodb+srv://wasim13:qwerty234@cluster0.tmmsxpf.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0"
)
db = client["attendance_system"]
attendance_collection = db["attendance"]

path_images_from_camera = "data/data_faces_from_camera/"


def get_employee_list():
    employees = []
    for filename in os.listdir(path_images_from_camera):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            employee_name = os.path.splitext(filename)[0]
            employees.append(employee_name)
    return employees


@app.route("/")
def index():
    """Render the main page with a list of employees"""
    employees = get_employee_list()
    return render_template("index.html", employees=employees)


@app.route('/attendance', methods=['POST'])
def attendance():
    selected_date = request.form.get('selected_date')
    selected_date_obj = datetime.strptime(selected_date, '%Y-%m-%d')
    formatted_date = selected_date_obj.strftime('%Y-%m-%d')

    print(f"Querying for attendance on date: {formatted_date}")  # Debugging output

    attendance_data = attendance_collection.find({"date": formatted_date})
    attendance_list = []

    for record in attendance_data:
        print(record)  # Debugging output to check document structure

        # Fetch the employee name, fallback to "Unknown" if not found
        employee_name = record.get("name", "Unknown")
        time = record.get("time", "N/A")

        attendance_list.append({"name": employee_name, "time": time})

    if not attendance_list:
        print(f"No attendance data found for {formatted_date}")  # Debugging output
        return render_template(
            "index.html",
            selected_date=selected_date,
            no_data=True,
            employees=get_employee_list(),
        )

    return render_template(
        "index.html",
        selected_date=selected_date,
        attendance_data=attendance_list,
        employees=get_employee_list(),
    )


@app.route("/attendance/details", methods=["GET"])
def get_attendance_details():
    date = request.args.get("date")
    if not date:
        return jsonify({"error": "Date is required"}), 400

    try:
        # Strip any leading/trailing spaces before parsing
        date = date.strip()
        query_date = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        return jsonify({"error": "Invalid date format. Use YYYY-MM-DD."}), 400

    print(
        f"Querying attendance for date: {query_date.strftime('%Y-%m-%d')}"
    )  # Debugging

    # Query attendance data from MongoDB
    records = attendance_collection.find({"date": query_date.strftime("%Y-%m-%d")})

    present_employees = []
    for record in records:
        print(f"Fetched record: {record}")  # Debugging to inspect document structure
        employee_name = record.get("name", "Unknown")
        time = record.get("time", "N/A")

        present_employees.append({"name": employee_name, "time": time})

    if not present_employees:
        print("No attendance records found.")  # Debugging for empty results

    # Example chart data
    chart_data = [{"date": date, "attendance_percentage": 90}]

    return jsonify({"present_employees": present_employees, "chart_data": chart_data})


if __name__ == "__main__":
    app.run(debug=True)
