import os
from dataclasses import dataclass
from dotenv import load_dotenv


@dataclass
class Config:
    api_key: str
    base_url: str
    model: str

    @classmethod
    def from_env(cls):
        load_dotenv() # loads .env into Environment
        return cls(
            api_key=os.getenv("OPENAI_API_KEY",""),
            base_url=os.getenv("OPENAI_BASE_URL",""),
            model=os.getenv("OPENAI_MODEL","nomodel")
        )