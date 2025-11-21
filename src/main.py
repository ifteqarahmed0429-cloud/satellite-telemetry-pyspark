from pyspark.sql import SparkSession

# ----------------------------------------
# 1. Create Spark Session
# ----------------------------------------
spark = SparkSession.builder \
    .appName("Satellite Telemetry Pipeline") \
    .getOrCreate()

print("\n=== Spark Session Started ===\n")

# ----------------------------------------
# 2. Load CSV file
# ----------------------------------------
csv_path = "satellite_telemetry.csv"

df_csv = spark.read.csv(csv_path, header=True, inferSchema=True)

print("\n=== CSV Data Loaded ===")
df_csv.show()
df_csv.printSchema()

# ----------------------------------------
# 3. Load JSON file
# ----------------------------------------
json_path = "satellite_telemetry.json"

df_json = spark.read.json(json_path)

print("\n=== JSON Data Loaded ===")
df_json.show()
df_json.printSchema()

# End
print("\n=== Data Loading Complete ===\n")

# ----------------------------------------
# 4. Clean JSON Data (Remove Corrupt Rows)
# ----------------------------------------
df_json_clean = df_json.filter(df_json["_corrupt_record"].isNull()) \
                       .drop("_corrupt_record")

print("\n=== JSON Cleaned (Corrupt Rows Removed) ===")
df_json_clean.show()
# ----------------------------------------
# 5. Convert JSON Timestamp to Proper Type
# ----------------------------------------
from pyspark.sql.functions import to_timestamp

df_json_clean = df_json_clean.withColumn(
    "timestamp",
    to_timestamp("timestamp", "yyyy-MM-dd HH:mm:ss")
)

print("\n=== JSON Timestamp Converted ===")
df_json_clean.printSchema()
# ----------------------------------------
# 6. Combine CSV + JSON Data
# ----------------------------------------
df_csv_fixed = df_csv      # CSV already has correct schema
df_json_fixed = df_json_clean  # JSON cleaned + timestamp fixed

# Union both datasets row-wise
df_all = df_csv_fixed.unionByName(df_json_fixed)

print("\n=== Combined Dataset (CSV + JSON) ===")
df_all.show()
df_all.printSchema()
# ----------------------------------------
# 7. Battery Temperature Anomaly Detection
# ----------------------------------------
from pyspark.sql.functions import when

df_clean = df_all.dropna()

df_clean = df_clean.withColumn(
    "battery_status",
    when(df_clean["battery_temp"] > 40, "CRITICAL")
    .when(df_clean["battery_temp"] >= 35, "WARNING")
    .otherwise("NORMAL")
)

print("\n=== Battery Status with Anomaly Detection ===")
df_clean.select("timestamp", "satellite_id", "battery_temp", "battery_status").show()
# ----------------------------------------
# 8. Feature Engineering - Altitude Change
# ----------------------------------------
from pyspark.sql.window import Window
from pyspark.sql.functions import lag, col

# Window by satellite and order by timestamp
window_spec = Window.partitionBy("satellite_id").orderBy("timestamp")

df_clean = df_clean.withColumn(
    "prev_altitude",
    lag("altitude_km", 1).over(window_spec)
)

df_clean = df_clean.withColumn(
    "altitude_change",
    col("altitude_km") - col("prev_altitude")
)

print("\n=== Altitude Change Added ===")
df_clean.select("timestamp", "satellite_id", "altitude_km", "prev_altitude", "altitude_change").show()
# ----------------------------------------
# 9. Feature Engineering - Velocity Change
# ----------------------------------------
df_clean = df_clean.withColumn(
    "prev_velocity",
    lag("velocity_km_s", 1).over(window_spec)
)

df_clean = df_clean.withColumn(
    "velocity_change",
    col("velocity_km_s") - col("prev_velocity")
)

print("\n=== Velocity Change Added ===")
df_clean.select("timestamp", "satellite_id", "velocity_km_s", "prev_velocity", "velocity_change").show()
# ----------------------------------------
# 10. CPU Risk Score
# ----------------------------------------
df_clean = df_clean.withColumn(
    "cpu_risk",
    when(col("cpu_temp") > 60, "DANGER")
    .when(col("cpu_temp") >= 50, "WARM")
    .otherwise("SAFE")
)

print("\n=== CPU Risk Score Added ===")
df_clean.select("timestamp", "satellite_id", "cpu_temp", "cpu_risk").show()
# ----------------------------------------
# 11. Save Clean Dataset as Parquet
# ----------------------------------------
output_path = "output/satellite_parquet"

df_clean.write.mode("overwrite").parquet(output_path)

print("\n=== Parquet File Saved Successfully ===")
print(f"Saved to: {output_path}")
# ----------------------------------------
# 12. Save to SQLite Database
# ----------------------------------------
import sqlite3
import pandas as pd

sqlite_path = "output/satellite_telemetry.db"

# Convert Spark DF → Pandas DF (small dataset, safe)
pdf = df_clean.toPandas()

# Connect to SQLite and write
conn = sqlite3.connect(sqlite_path)
pdf.to_sql("telemetry", conn, if_exists="replace", index=False)
conn.close()

print("\n=== SQLite Database Saved Successfully ===")
print(f"Database: {sqlite_path}")

spark.stop()
 
