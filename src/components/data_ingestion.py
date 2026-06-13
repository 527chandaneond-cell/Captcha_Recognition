import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass

# Importing your custom foundation!
from src.logger import logging
from src.exception import CustomException

# 1. Configuration: This tells the code exactly where to save the outputs
@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join('artifacts', "train.csv")
    val_data_path: str = os.path.join('artifacts', "val.csv")
    raw_data_path: str = os.path.join('artifacts', "data.csv")

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self, csv_file_path):
        try:
            logging.info("Starting the Data Ingestion phase...")
            
            # Read the CSV file using pandas
            df = pd.read_csv('/Users/chandakumari/Desktop/CIG_AI-ML/cig_ps/train-labels.csv')
            logging.info(f"Successfully loaded the dataset from {csv_file_path}")

            # Create the 'artifacts/' directory if it doesn't exist
            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)

            # Save a backup of the raw data into the artifacts folder
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            logging.info("Initiating Train-Validation Split (80% Train, 20% Validation)...")
            
            # Split the dataset 
            train_set, val_set = train_test_split(df, test_size=0.2, random_state=42)

            # Save the new training and validation files
            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            val_set.to_csv(self.ingestion_config.val_data_path, index=False, header=True)

            logging.info("Data Ingestion is completed successfully!")

            # Return the paths so the next step (Data Transformation) knows where to look
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.val_data_path
            )

        except Exception as e:
            # If pandas fails to read the file, your custom error handler catches it
            raise CustomException(e, sys)

# --- Quick Test (Optional) ---
if __name__ == "__main__":
     csv_path = "/Users/chandakumari/Desktop/CIG_AI-ML/cig_ps/train-labels.csv"
#     # Replace with the actual path to your CSV file
     obj = DataIngestion()
     train_data, val_data = obj.initiate_data_ingestion("csv_path")
     print(f"Data ingestion completed! Train file: {train_data}, Val file: {val_data}")