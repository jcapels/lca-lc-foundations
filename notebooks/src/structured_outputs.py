
from typing import List

from pydantic import BaseModel

class PersonalChefOutput(BaseModel):
    ingredients: List[str]
    steps: List[str]
    allergens: List[str]
    vegan: bool