
import sys
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# 1. Locate the main project directory
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

# Add project directory to Python's import path
sys.path.insert(0, str(BASE_DIR))


# --------------------------------------------------
# 2. Import database and model
# --------------------------------------------------

from backend.database import SessionLocal
from backend.models import HistoricalInvestigationFeature


# --------------------------------------------------
# 3. Locate the CSV file
# --------------------------------------------------

CSV_PATH = BASE_DIR / "ml" / "incident_001_investigation.csv"


# --------------------------------------------------
# 4. Import historical investigation data
# --------------------------------------------------

def import_investigation():

    print("\nStarting historical investigation import...")

    # Check if CSV file exists
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV file not found: {CSV_PATH}"
        )

    # Read CSV file
    data = pd.read_csv(CSV_PATH)

    print(f"CSV records found: {len(data)}")

    # Create database session
    db = SessionLocal()

    imported = 0
    skipped = 0

    try:

        # Process each CSV row
        for _, row in data.iterrows():

            historical_id = str(row["Incident_ID"])
            feature_number = int(row["Feature"])

            # Check whether this record already exists
            existing = (
                db.query(HistoricalInvestigationFeature)
                .filter_by(
                    historical_incident_id=historical_id,
                    feature=feature_number
                )
                .first()
            )

            # Skip duplicate records
            if existing:
                skipped += 1
                continue

            # Create a new database record
            feature_record = HistoricalInvestigationFeature(

                historical_incident_id=historical_id,

                feature=feature_number,

                training_mean=float(row["Training_Mean"]),

                training_std=float(row["Training_Std"]),

                incident_mean=float(row["Incident_Mean"]),

                standardised_deviation=float(
                    row["Standardised_Deviation"]
                ),

                incident_start=int(row["Incident_Start"]),

                incident_end=int(row["Incident_End"]),

                incident_duration=int(row["Incident_Duration"])

            )

            db.add(feature_record)

            imported += 1

        # Save records to PostgreSQL
        db.commit()

        print("\n--------------------------------")
        print("IMPORT COMPLETED SUCCESSFULLY")
        print("--------------------------------")

        print(f"Total CSV records: {len(data)}")
        print(f"Imported records: {imported}")
        print(f"Skipped records: {skipped}")

    except Exception as error:

        # Undo changes if something goes wrong
        db.rollback()

        print(f"\nImport failed: {error}")

        raise

    finally:

        # Close database connection
        db.close()


# --------------------------------------------------
# 5. Run the import function
# --------------------------------------------------

if __name__ == "__main__":

    import_investigation()
