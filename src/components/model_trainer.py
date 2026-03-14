from ..logger import logging
import os
import sys
from dataclasses import dataclass
from ..exception import CustomException

from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ..utils import save_object, evaluate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initial_model_trainer(self, train_array, test_array, preprocessor_path):
        try:
            logging.info("Splitting Training and test input data")
            x_train, y_train, x_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1],
            )

            models = {
                "RandomForestClassifier": RandomForestClassifier(),
                "DecisionTreeClassifier": DecisionTreeClassifier(),
                "XGBClassifier": XGBClassifier(),
            }
            params = {
                "RandomForestClassifier": {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 20]
                },
                "DecisionTreeClassifier": {
                    'criterion': ['gini', 'entropy', 'log_loss'],
                    'max_depth': [5, 10, 20]
                },
                "XGBClassifier": {
                    'learning_rate': [0.01, 0.1, 0.2],
                    'n_estimators': [50, 100, 200]
                }
            }

            model_report = evaluate_models(x_train, y_train, x_test, y_test, models, params)
            best_model_score = max(sorted(model_report.values()))
            best_model_name = list(model_report.keys())[list(model_report.values()).index(best_model_score)]
            best_model = models[best_model_name]

            if best_model_score < 0.6:
                raise CustomException("No best model found")

            logging.info(f"Best model found on both training and testing dataset: {best_model_name}")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            predicted = best_model.predict(x_test)
            accuracy = accuracy_score(y_test, predicted)
            return accuracy

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    logging.info("Module `model_trainer` executed directly. To run training use the pipeline or: python -m src.components.model_trainer")

