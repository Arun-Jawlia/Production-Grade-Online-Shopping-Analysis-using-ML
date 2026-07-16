import os
import sys

import pandas as pd
from dataclasses import dataclass
from sklearn.model_selection import train_test_split

from src.logger.logger import logger
from src.exceptions.exception import CustomException


@dataclass
class DataIngestionConfig:
    train_data_path = os.path.join(
        'artifacts',
        "train.csv"
    )

    test_data_path = os.path.join(
        'artifacts',
        "test.csv"
    )

    raw_data_path = os.path.join(
        'artifacts',
        "raw.csv"
    )

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logger.info("Data Ingestion Starte")

        try:
            df = pd.read_csv('data/processed/online_shoppers_intention_clean.csv')

            logger.info("Dataset Loaded Successfully")

            os.makedirs(
                os.path.dirname(
                    self.ingestion_config.train_data_path
                ),
                exist_ok = True
            )

            df.to_csv(
                self.ingestion_config.raw_data_path,
                index = False,
                header= True
            )

            logger.info("Raw Dataset saved Successfully")

            train_set, test_set = train_test_split(
                df,
                test_size= 0.2,
                random_state=42
            )

            train_set.to_csv(
                self.ingestion_config.train_data_path,
                index = False,
                header = True
            )
            test_set.to_csv(
                self.ingestion_config.test_data_path,
                index = False,
                header = True
            )

            logger.info("Train and Test data saved successfully")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )
        except Exception as e:
            logger.error(str(e))
            raise CustomException(e, sys)