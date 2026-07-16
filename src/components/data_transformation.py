import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)

from src.logger.logger import logger 
from src.exceptions.exception import CustomException
from src.utils.common import save_object

from configs.Constants import numerical_features, categorical_features, boolean_features, TARGET_COLUMN


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join(
        "artifacts",
        "preprocessor.pkl"
    )

class DataTransformation:

    def __init__(self):
        self.config = DataTransformationConfig()

    def get_data_transformer_object(self):

        logger.info("Creating Numerical preprocessing pipeline")

        num_pipeline = Pipeline(
            steps=[
                (
                    'imputer',
                    SimpleImputer(
                        strategy='median'
                    )
                ),
                (
                    'scaler',
                    StandardScaler()
                )
            ]
        )
        cat_pipeline = Pipeline(
            steps=[
                (
                    'imputer',
                    SimpleImputer(
                        strategy='most_frequent'
                    )
                ),
                (
                    'encoder',
                    OneHotEncoder(
                        handle_unknown='ignore'
                    )
                )
            ]
        )

        bool_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                )
            ]
        )

        logger.info("Transforming Column Transformer")

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    'num_pipeline',
                    num_pipeline,
                    numerical_features
                ),
                (
                    'cat_pipeline',
                    cat_pipeline,
                    categorical_features
                ),
                # (
                #     'bool_pipeline',
                #     bool_pipeline,
                #     boolean_features
                # )
            ]
        )

        return preprocessor

    
    def initiate_data_transformation(self, train_path, test_path):
        try:
            logger.info('Loading train and test datasets')

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            train_df["Weekend"] = train_df["Weekend"].astype(int)
            test_df["Weekend"] = test_df["Weekend"].astype(int)

            X_train = train_df.drop(columns=[TARGET_COLUMN])
            y_train = train_df[TARGET_COLUMN]
            X_test = test_df.drop(columns=[TARGET_COLUMN])
            y_test = test_df[TARGET_COLUMN]

            preprocessor = self.get_data_transformer_object()

            logger.info(f"X_train shape before transformation: {X_train.shape}")
            logger.info(f"X_test shape before transformation: {X_test.shape}")           

            X_train_transformed = preprocessor.fit_transform(X_train)
            X_test_transformed  = preprocessor.transform(X_test)
            
            logger.info(f"X_train shape After transformation: {X_train_transformed.shape}")
            logger.info(f"X_test shape After transformation: {X_test_transformed.shape}")

            print(type(X_train_transformed))
            print(type(X_test_transformed))

            # train_array = np.c_[X_train_transformed, np.array(y_train)]
            # test_array = np.c_[X_test_transformed, np.array(y_test)]

            X_train_transformed = X_train_transformed.toarray()
            X_test_transformed = X_test_transformed.toarray()

            train_array = np.c_[
                X_train_transformed,
                y_train.to_numpy()
            ]

            test_array = np.c_[
                X_test_transformed,
                y_test.to_numpy()
            ]


            logger.info("Preprocessor object saved successfully")

            save_object(
                self.config.preprocessor_obj_file_path,
                preprocessor
            )

            return (
                train_array,
                test_array,
                self.config.preprocessor_obj_file_path
            )
        except Exception as e:
            logger.error(str(e))
            raise CustomException(e,sys)