# there should be one function in here that is called to run the model.
import numpy as np
from schema import InfernceOutput, ResultsOutput

RF_MODEL_ID = "PUT THE MODEL ID HERE"
WORKSPACE_NAME = "cgiar-workspace"
PROJECT_NAME = "PUT PROJECT NAME HERE"
MODEL_VERSION = "PUT MODEL VERSION HERE"
MODEL_NAME = f"{PROJECT_NAME}__v{MODEL_VERSION}"

ALAIS = "latest"
TRAIT = "PUT TRAIT TYPE HERE"
MODEL_TYPE = "Put Mode"
CROP_TYPE = 'PUT CROP TYPE HERE (lower)'

REG_MODEL_NAME = f"{TRAIT}__{CROP_TYPE}__{MODEL_TYPE}"

def load_model():
    pass


def preprocessing(img: np.array) -> np.array:
    """The steps that are needed for preprocessing before the model inference
    happens. If none just leave this as pass so users know no preprocessing is
    needed.
    Args
    """
    return img


def results_generation(inference_results: dict) -> ResultsOutput:
    """
    The steps that are needed to go from inference_results to usable trait

    Args:
        inference_results:

    Returns:

    """
    return {
        'plant_count': 10,
        'average_plant_size': 1500,
        'std_plant_size': 20,
        'weed_count': 200,
        'weed_pixels': 2000,
        'crop_pixels': 10000,
    }


def model_inference(img: np.array) -> InfernceOutput:
    """
    The code to run the model inference.
    Args:
        img:

    Returns:

    """
    pass
