# This should hold the schemas of the input and output to the model.
from pydantic import BaseModel, Field

class InfernceOutput(BaseModel):
    model_results: dict


class ResultsOutput(BaseModel):
    plant_count: int
    average_plant_size: float
    std_plant_size: float
    weed_count: int
    weed_pixels: int
    crop_pixels: int
