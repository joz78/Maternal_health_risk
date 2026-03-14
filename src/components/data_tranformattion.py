import sys
import pandas as pd
from dataclasses import dataclass
from src.exception import CustomException
from src.logger import logging
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
import os
from src.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")

class DataTransformation:
   def __init__(self):
       self.data_transformation_config = DataTransformationConfig()

       

   def get_data_transformer_object(self):
       # This function is responsible for data transformation
       try:
            scaler = StandardScaler() 
            label_encoder=LabelEncoder()
            logging.info("Data Standardization completed")
            logging.info("Encoding of target Variable completed")

            return scaler, label_encoder


       except Exception as e:
            raise CustomException(e, sys)

   def initiate_data_transformation(self, train_path, test_path):
       try:
           
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Read train and test data completed")
  
            logging.info("Obtaining preprocessing object")
  
            scaler, label_encoder = self.get_data_transformer_object()
  
            target_column_name = "RiskLevel"
            input_feature_train_df = train_df.drop(columns=[target_column_name], axis=1)
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns=[target_column_name], axis=1)
            target_feature_test_df = test_df[target_column_name]
  
            
  
            input_feature_train_arr = scaler.fit_transform(input_feature_train_df)
            input_feature_test_arr = scaler.transform(input_feature_test_df)
  
            target_feature_train_arr = label_encoder.fit_transform(target_feature_train_df)
            target_feature_test_arr = label_encoder.transform(target_feature_test_df) 
  
            logging.info("Data Transformation completed")

            save_object(
                #an error occured in line below
                # fix it

                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=(scaler, label_encoder)
            )
            logging.info("Preprocessor object saved")
            return (
                input_feature_train_arr,
                target_feature_train_arr,
                input_feature_test_arr,
                target_feature_test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
       except Exception as e:
            raise CustomException(e, sys)
         