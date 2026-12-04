import logging
import os
import sys
from typing import Optional

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DATA_PATH

# Configure logging (core requirement for code quality)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def load_and_validate_data(
    file_path: str = DATA_PATH,
    required_columns: Optional[list[str]] = None,
) -> Optional[pd.DataFrame]:
    """
    Load the resumes dataset and validate that the path exists,
    is a file with a CSV extension, and is not empty.
    """
    try:
        # 1. Verify that a valid path was provided and exists
        if not file_path or not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Data file was not found at the specified path: {file_path}"
            )

        if not os.path.isfile(file_path):
            raise ValueError(
                f"The specified path is not a valid file: {file_path}"
            )

        # 2. Verify case-insensitive .csv extension
        if not file_path.lower().endswith(".csv"):
            raise ValueError(
                "Invalid file format. The file must be a CSV (.csv) file."
            )

        # 3. Read dataset using pandas
        df = pd.read_csv(file_path)

        # 4. Verify that the DataFrame has rows and columns
        if df.empty or len(df.columns) == 0:
            raise ValueError("The data file is completely empty!")

        # 5. Verify required columns if provided
        if required_columns:
            missing_cols = [
                col for col in required_columns if col not in df.columns
            ]
            if missing_cols:
                raise ValueError(
                    f"Missing required columns in the file: {missing_cols}"
                )

        logging.info(
            "File loaded successfully! Available resumes count: %d",
            len(df),
        )
        return df

    except pd.errors.EmptyDataError:
        logging.error("The CSV file is empty and contains no readable data.")
        return None
    except Exception as e:
        logging.error("An error occurred while loading or validating data: %s", e)
        return None


# Standalone test when running this module directly
if __name__ == "__main__":
    print("Testing data loading...")
    df_test = load_and_validate_data()
    if df_test is not None:
        print("First 3 rows of data:")
        print(df_test.head(3))