import json
import os
def data_reader(path,files):
    
    #files=['train_resource_merged.json','train_latency_merged.json']
    dataset=[]
    for file in files:
        file_path = os.path.join(path, file)
        with open(file_path, "r") as f:
                    sample = json.load(f)
                    dataset.extend(sample)
                    print(len(dataset))
    return dataset
data=data_reader('C:/Users/LENOVO/Desktop/wa-hls4ml-main/wa-hls4ml/train',['train_resource_merged.json','train_latency_merged.json','train_2_20_merged.json'])
sets=set()
count=0

      

data=data_reader('C:/Users/LENOVO/Desktop/wa-hls4ml-main/wa-hls4ml/train',['train_resource_merged.json','train_latency_merged.json','train_2_20_merged.json','train_2layer_merged.json','train_3layer_merged.json','train_conv1d_merged.json','train_conv2d_merged.json'])
print(sets)
for i in range(len(data)):
      if data[i]:
       for j in range(len(data[i]['model_config'])):
           
           sets.add(data[i]['target_part'])
      else:
          count+=1
print(sets)


data=data_reader('C:/Users/LENOVO/Desktop/wa-hls4ml-main/wa-hls4ml/exemplar',['exemplar_models.json'])
sets=set()
for i in range(len(data)):
      if data[i]:
       for j in range(len(data[i]['model_config'])):
           
           sets.add(data[i]['model_config'][j]['class_name'])
      else:
          count+=1
print(sets)    


data=data_reader('C:/Users/LENOVO/Desktop/wa-hls4ml-main/wa-hls4ml/train',['train_2layer_merged.json','train_conv1d_merged.json','train_conv2d_merged.json','train_2_20_merged.json','train_latency_merged.json','train_resource_merged.json'])
