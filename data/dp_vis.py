import pandas as pd
df=pd.read_csv('C:/Users/LENOVO/Desktop/wa-hls4ml-main/auto_parsed_json_conv_layers_config.csv')
df1=pd.read_csv('C:/Users/LENOVO/Desktop/wa-hls4ml-main/auto_parsed_json_conv_models.csv')
input_features = ["model_number","d_in", "d_out", "prec_total","prec_int","rf",'filters','kernel_W','kernel_H', 'strides','padding',"strategy", 'layer_type','activation_type','I/O_type','table_precision_total','table_precision_int',"rf_times_precision",'result_auto','table_size']
sel_feature_names1=[c for c in input_features if c in df.columns]
sel_feature_names2=[c for c in input_features if c in df1.columns]
input_data = df[sel_feature_names1].copy()
input_data1 = df1[sel_feature_names2].copy()
#merged=pd.merge(input_data,input_data1,on='model_number',how='inner')
#merged.to_csv('new_df.csv')
mask = input_data['model_number'].copy()
mask2=input_data1['model_number'].copy()
set1=set()

#print(df.head)
#input_data['model_number']=mask
#input_data1['model_number']=mask2
merged=pd.merge(input_data,input_data1,on='model_number',how='inner')
merged.to_csv('new_df.csv')

#print(set2)