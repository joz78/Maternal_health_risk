import os
import sys
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from dataclasses import dataclass
from src.exception import CustomException
from src.logger import logging
from src.components.data_tranformattion import DataTransformation
from src.components.data_tranformattion import DataTransformationConfig
from src.components.model_trainer import ModelTrainer
from src.components.model_trainer import ModelTrainerConfig


@dataclass
class DataIngestionConfig:
    train_path: str = os.path.join("artifacts", "train.csv")
    test_path: str = os.path.join("artifacts", "test.csv")
    raw_path: str = os.path.join("artifacts", "data.csv")

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Data Ingestion started")
        try:
            csv_path = os.path.join("note_book", "data", "Maternal_Health_Risk_Data_Set.csv")
            df = pd.read_csv(csv_path)
            logging.info("Dataset read as pandas dataframe")
             
             #the whole aim of this line was to create the artifact folder if not exists
            os.makedirs(os.path.dirname(self.ingestion_config.train_path), exist_ok=True)


            df.to_csv(self.ingestion_config.raw_path, index=False)
            logging.info("Raw data saved")

            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            train_set.to_csv(self.ingestion_config.train_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_path, index=False, header=True)

            logging.info("Ingestion of data is completed")

            return (
                self.ingestion_config.train_path,
                self.ingestion_config.test_path,
            )
        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    obj = DataIngestion()
    train_path, test_path = obj.initiate_data_ingestion()
    data_transformation = DataTransformation()
    (
        input_train_arr,
        target_train_arr,
        input_test_arr,
        target_test_arr,
        preprocessor_path,
    ) = data_transformation.initiate_data_transformation(train_path, test_path)

    # combine features and target into arrays where last column is the target
    train_array = np.c_[input_train_arr, target_train_arr]
    test_array = np.c_[input_test_arr, target_test_arr]

    model_trainer = ModelTrainer()
    accuracy = model_trainer.initial_model_trainer(train_array, test_array, preprocessor_path)
    print(f"Model accuracy: {accuracy}")