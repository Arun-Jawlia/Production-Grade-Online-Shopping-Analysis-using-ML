import os
import pickle
from src.logger.logger import logger

def save_object( file_path, obj):
    directory = os.path.dirname(file_path)
    
    os.makedirs(directory, exist_ok=True)

    with open(file_path, 'wb') as file_obj:
        pickle.dump(obj, file_obj)