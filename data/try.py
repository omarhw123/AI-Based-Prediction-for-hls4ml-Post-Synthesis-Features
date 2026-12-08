import os
import json
def data_reader(path,files):
    
    #files=['train_resource_merged.json','train_latency_merged.json']
    dataset=[]
    for file in files:
        file_path = os.path.join(path, file)
        with open(file_path, "r") as f:
                    sample = json.load(f)
                    dataset.extend(sample)
                    print(file,len(dataset))
    return dataset

import csv

def count_rows(file_path, has_header=True):
    """Count the number of data rows in a CSV file."""
    with open(file_path, newline='') as f:
        reader = csv.reader(f)
        count = sum(1 for _ in reader)
    if has_header and count > 0:
        count -= 1  # don't count the header row
    return count
print(count_rows('C:/Users/LENOVO/Desktop/wa-hls4ml-main/auto_parsed_json_alltrain_models.csv'))