from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation

if __name__ == "__main__":

    ingestion = DataIngestion()

    train_path, test_path = ingestion.initiate_data_ingestion()

    print(train_path)
    print(test_path)

    transformation = DataTransformation()

    train_array, test_array, preprocessor_path = transformation.initiate_data_transformation(
        train_path,
        test_path
    )

    print("=" * 50)
    print("Train Array Shape :", train_array.shape)
    print("Test Array Shape  :", test_array.shape)
    print("Preprocessor Path :", preprocessor_path)
    print("=" * 50)