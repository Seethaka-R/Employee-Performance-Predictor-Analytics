from src.data_generator import generate_employee_data
from src.preprocess import load_data, preprocess
from src.train import train_model
import os

print("🚀 Running Full Pipeline")

os.makedirs("data/raw", exist_ok=True)
os.makedirs("models", exist_ok=True)

df = generate_employee_data()
df.to_csv("data/raw/employee_data.csv", index=False)

raw = load_data()
preprocess(raw)

train_model()

print("✅ Done. Run: streamlit run dashboard/app.py")