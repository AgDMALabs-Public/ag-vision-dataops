import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from typing import Any

class ModelInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    user: str
    operation: str
    image: np.ndarray

# Test with a dummy image
try:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    m = ModelInput(user="test", operation="op", image=img)
    print("Successfully created model with image")
    print(f"Image shape: {m.image.shape}")
except Exception as e:
    print(f"Failed to create model: {e}")

# Test serialization (should fail by default for numpy arrays)
try:
    print(m.model_dump_json())
except Exception as e:
    print(f"Serialization failed as expected: {e}")
