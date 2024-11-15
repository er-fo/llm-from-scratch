import pandas as pd

# Load your CSV file
df = pd.read_csv('C:\\Users\\erikf\\Desktop\\Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv')

# Create a list of dictionaries
data = [{"input": row['instruction'], "output": row['response']} for index, row in df.iterrows()]

# Save as JSON
import json
with open('formatted_data.json', 'w') as jsonfile:
    json.dump(data, jsonfile, indent=4)
