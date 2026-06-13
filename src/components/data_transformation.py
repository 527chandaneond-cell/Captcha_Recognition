import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
from dataclasses import dataclass

# Importing your custom foundation
from src.logger import logging
from src.exception import CustomException

# 1. Configuration: Tells the code where to save the preprocessed arrays
@dataclass
class DataTransformationConfig:
    X_train_path: str = os.path.join('artifacts', 'X_train.npy')
    y_train_path: str = os.path.join('artifacts', 'y_train.npy')
    X_val_path: str = os.path.join('artifacts', 'X_val.npy')
    y_val_path: str = os.path.join('artifacts', 'y_val.npy')

class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

    def build_vocabulary(self, df):
        """Scans the text, finds unique characters, and assigns each a number."""
        logging.info("Building character vocabulary...")
        
        # Combine all text into one giant string, then get unique characters
        text_data = "".join(df['text'].astype(str).tolist())
        unique_chars = sorted(list(set(text_data)))
        
        # Create the dictionary (e.g., {'A': 0, 'B': 1, ... '9': 35})
        char_to_num = {char: idx for idx, char in enumerate(unique_chars)}
        
        logging.info(f"Vocabulary built with {len(unique_chars)} unique characters.")
        return char_to_num

    def process_images_and_labels(self, df, images_folder, char_to_num):
        """Processes both X (images) and Y (labels) together."""
        logging.info(f"Processing {len(df)} images and labels...")
        X = []
        y = []

        # Iterate through the CSV rows
        for index, row in df.iterrows():
            image_name = row['image']
            text_label = str(row['text'])
            file_path = os.path.join(images_folder, image_name)

            if os.path.exists(file_path):
                # --- X: Image Processing ---
                img = Image.open(file_path).convert('L')
                img_array = np.array(img) / 255.0  # Normalize
                X.append(img_array)

                # --- Y: Text to Number Processing ---
                # Converts "CAB" into [2, 0, 1] using our dictionary
                encoded_label = [char_to_num[char] for char in text_label]
                y.append(encoded_label)
            else:
                logging.warning(f"File missing during transformation: {file_path}")

        return np.array(X), np.array(y)

    def initiate_data_transformation(self, train_path, val_path, images_folder):
        try:
            logging.info("Starting Data Transformation Phase...")
            
            # Load the split CSVs created during data ingestion
            train_df = pd.read_csv(train_path)
            val_df = pd.read_csv(val_path)

            # 1. Build the translation dictionary using the training data
            char_to_num = self.build_vocabulary(train_df)

            # 2. Process Training Data
            logging.info("Transforming Training Data...")
            X_train, y_train = self.process_images_and_labels(train_df, images_folder, char_to_num)

            # 3. Process Validation Data
            logging.info("Transforming Validation Data...")
            X_val, y_val = self.process_images_and_labels(val_df, images_folder, char_to_num)

            # 4. Save the processed data as ultra-fast Numpy files
            logging.info("Saving processed data as .npy files in the artifacts folder...")
            np.save(self.config.X_train_path, X_train)
            np.save(self.config.y_train_path, y_train)
            np.save(self.config.X_val_path, X_val)
            np.save(self.config.y_val_path, y_val)

            logging.info("Data Transformation completed successfully!")

            return char_to_num # We will need this later to decode the model's predictions!

        except Exception as e:
            raise CustomException(e, sys)

# --- The Execution Trigger ---
if __name__ == "__main__":
    # We point the script to the files created by your Data Ingestion step!
    train_csv_path = "/Users/chandakumari/Desktop/CIG_AI-ML/artifacts/train.csv"
    val_csv_path = "/Users/chandakumari/Desktop/CIG_AI-ML/artifacts/val.csv"
    
    # IMPORTANT: Ensure this points to your actual images folder
    img_folder_path = "/Users/chandakumari/Desktop/CIG_AI-ML/cig_ps/train_images" 
    
    transformer = DataTransformation()
    transformer.initiate_data_transformation(train_csv_path, val_csv_path, img_folder_path)
    print("Transformation complete! Check your artifacts folder.")