Satellite Telemetry Processing with PySpark
End-to-End Data Engineering Project

This project simulates a real-world satellite telemetry pipeline using Apache Spark (PySpark).
It ingests telemetry from CSV + JSON, cleans & unifies the data, engineers new features, detects anomalies, and finally exports the results to Parquet, SQLite, CSV, and Excel formats.

What This Project Demonstrates

>Distributed ETL with Apache Spark
>Data cleaning & schema alignment
>Time-series feature engineering
>Anomaly detection:
>Rule-based
>ML-based (Isolation Forest)
>Export to:
>Parquet (columnar format)
>SQLite (relational store)
>CSV & Excel
>Visualization using Matplotlib
>Production-ready folder structure

Technologies Used

PySpark
Python 3.10
Pandas
Matplotlib
SQLite
Scikit-Learn
Windows + winutils (Hadoop compatibility)

Data Ingestion:
Raw data was loaded from
satellite_telemetry.csv
satellite_telemetry.json
Both files were merged into a unified PySpark DataFrame with consistent schema.

ML Anomaly Detection (Isolation Forest)
from sklearn.ensemble import IsolationForest
model = IsolationForest(contamination=0.1, random_state=42)


Trained on:
battery_temp
cpu_temp
velocity
altitude
solar_voltage
Output label: NORMAL / ANOMALY

There are two ways to run this 
1>Run Script
py -3.10 src/main.py

2>Open Jupyter notebook
notebooks/telemetry.ipynb
Run cells 1–17 in order.

NOTE:
Exported Outputs
Type	           File
Cleaned CSV	    cleaned_telemetry.csv
Cleaned Excel	cleaned_telemetry.xlsx
SQLite DB	    satellite_telemetry.db
Parquet	         satellite_parquet/ directory
