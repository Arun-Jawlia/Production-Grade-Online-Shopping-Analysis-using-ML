#pylint: disable = all
from dataclasses import dataclass
import os 

import pandas as pd
from configs.Constants import TARGET_COLUMN

@dataclass
class DataValidationConfig:
    validation_report_path = os.path.join(
        'artifacts',
        "validation_report.txt"
    )

class DataValidation:
    def __init__(self,train_path, test_path, config = DataValidationConfig()):
        self.config = config
        self.train_path = train_path
        self.test_path = test_path

    
    def read_data(self, path):
        return pd.read_csv(path)
    
    def validate_file_exists(self):
        if not os.path.exists(self.train_path):
            raise FileNotFoundError(
                f"{self.train_path} not found"
            )
        if not os.path.exists(self.test_path):
            raise FileNotFoundError(
                f"{self.test_path} not found"
            )
    
    def validate_empty(self,df):
        if df.empty:
            raise ValueError(
                "Dataset is empty"
            )
    
    EXPECTED_COLUMNS = [ 
        'Administrative',
        'Administrative_Duration',
        'Informational',
        'Informational_Duration',
        'ProductRelated',
        'ProductRelated_Duration',
        'BounceRates',
        'ExitRates',
        'PageValues',
        'SpecialDay',
        'Month',
        'OperatingSystems',
        'Browser',
        'Region',
        'TrafficType',
        'VisitorType',
        'Weekend',
        'Revenue'
    ]

    def validate_columns(self,df):
        missing = []

        for col in self.EXPECTED_COLUMNS:
            if col not in df.columns:
                missing.append(col)
            
            if missing:
                raise Exception(
                    f'Missing Columsn: {missing}'
                )

    def validate_missing(self,df):
        missing = df.isnull().sum()
        missing = missing[missing > 0 ]
        return missing

    def validate_duplicates(self,df):
        return df.duplicated().sum()

    def validate_target(self, df):
        if TARGET_COLUMN not in df.columns:
            raise Exception(
                "Target column missing."
            )

        unique = df[TARGET_COLUMN].nunique()
        if unique != 2:
            raise Exception(
                "Revenue must contain exactly two classes."
            )
        
    
    def generate_report(self, train_df, test_df):

        with open(self.config.validation_report_path, 'w') as file:
            file.write('Train Data \n')

        file.write(
            f"Rows: {train_df.shape[0]}\n"
        )

        file.write(
            f"Columns: {train_df.shape[1]}\n"
        )

        file.write(
            f"Duplicates: {train_df.duplicated().sum()}\n"
        )

        file.write(
            f"Missing Values:\n"
        )

        file.write(
            str(train_df.isnull().sum())
        )
    
    def initiate_data_validation(self):

        self.validate_file_exists()

        train_df = self.read_data(
            self.train_path
        )

        test_df = self.read_data(
            self.test_path
        )

        self.validate_empty(train_df)
        self.validate_empty(test_df)

        self.validate_columns(train_df)
        self.validate_columns(test_df)

        self.validate_target(train_df)
        self.validate_target(test_df)

        self.generate_report(
            train_df,
            test_df
        )

        print(
            "Data Validation Completed Successfully"
        )

        return True

