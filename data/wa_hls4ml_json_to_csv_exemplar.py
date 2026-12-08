# data = categorized_models["Quarks"]

import json
import csv
import numpy as np
import re 
import os

def data_reader(path):
    
    files=['exemplar_models.json']
    dataset=[]
    for file in files:
        file_path = os.path.join(path, file)
        with open(file_path, "r") as f:
                    sample = json.load(f)
                    dataset.extend(sample)
                    print(len(dataset))
    return dataset

def produce_model_string(json):

    layers = []
    first_layer = None
    last_layer = None

    for layer in json:
        if layer['class_name'] != 'QDense':
            continue

        if first_layer is None:
            first_layer = layer['input_shape'][1]

        layers.append(str(layer['input_shape'][1]))
        last_layer = layer['output_shape'][1]

    layers.append(str(last_layer))

    assert(first_layer != None and last_layer != None)

    return "-".join(layers), first_layer, last_layer

#def parse_file_layers(file):
import re

def parse_file_layers(data,model_n):

    

    print("Read in " + str(len(data)) + " models from JSON, parsing...")
    
    csv_header = ['model_number', 'w_in', 'w_out', 'prec_total', 'prec_int', 'rf', 'filters', 'Kernel_W', 'padding', 'layer_type', 'BatchNorm', 'Resource_Units', 'Parallel_Ops', 'Computational_Intensity', 'I/O_type', 'Relu', 'Sigmoid', 'Tanh', 'Softmax', 'has_activation', 'table_precision_total', 'table_precision_int', 'has_everything', 'result_auto', 'result_total_precision', 'result_integer_precision']
    prec = data[0]['hls_config']["LayerName"]
    #print(prec)
    i=True 
    for key in prec:
        if i: 
            i = False
            continue
        prec = prec[key]["Precision"]['weight']
        break
    prec = re.sub(",[0-9]+\>", "", prec)
    prec = re.sub("fixed\<", "", prec)
    model_name=0
    with open("auto_parsed_json_exemplar_layers_config.csv", 'w', newline='') as file:

        writer = csv.writer(file, quoting=csv.QUOTE_NONNUMERIC)

        writer.writerow(csv_header)
        
        for i in range(len(data)):
            
            # Access the first element of the data
            print('model',model_name)
            data_point = data[i]
            if not data_point:
                continue
            #meta_data = data_point['meta_data']
            if  not data_point['resource_report']:
                continue
            #print(model_name)
            #print(data_point['meta_data']['model_name'])
            if not( model_n in data_point['meta_data']['model_name']):
                continue
            
              
            model_config = data_point['model_config']
            
            # get a string representing all layers of the model
            #model_string, d_in, d_out = produce_model_string(model_config)

            # extract values from the HLS configuration
            hls_config = data_point['hls_config']
            #print('model name',model_name)
            prec = hls_config["LayerName"]
            
            layers=list(prec.keys())
            hls_i=1
            j=0
            while j<len(model_config):
                 
                 #print('layer',j)
                 d_in=0
                 activation_type='None'
                 d_out=0
                 h_in=0
                 w_in=0
                 Batch_Norm=0
                 
                 has_weight_prec=False
                 has_res_prec=False
                 has_table=False
                 c_in=0
                 rf_times_param=-1
                 skip_layer=0
                 h_out=0
                 w_out=0
                 c_out=0
                 act_int=-1
                 act_total=-1
                 act_type='None'
                 result_auto='None'
                 result_tot_prec=-1
                 result_int_prec=-1
                 table_size=-1
                 table_precision=0
                 filters=0
                 kernel_H=-1
                 kernel_W=-1
                 params=-1
                 has_activation=False
                 param_bits=-1
                 strides=0
                 padding='None'
                 type='float32'
                 rf=1
                 Relu=0
                 Softmax=0
                 Tanh=0
                 Sigmoid=0
                 layer_type='None'
                 precision='None'
                 rf_times_precision=-1
                 total_bits1=-1
                 integer_bits1=-1
                 rounding_mode1='None'
                 overflow_mode1='None'
                 total_bits2=-1
                 table_size=-1
                 integer_bits2=-1
                 rounding_mode2='None'
                 overflow_mode2='None'
                 if model_config[j]['class_name']=='InputLayer':
                     j+=1
                     continue

                 if model_config[j]['class_name'] == 'Dense':
                       has_weight_prec=True
                       has_table=True
                       h_in=1
                       w_in=model_config[j]['input_shape'][1]
                       c_in=1
                       h_out=1
                       w_out=model_config[j]['output_shape'][1]
                       c_out=1
                       d_out=str(model_config[j]['output_shape'][1])
                       if i==249159:
                         print(model_config[j])
                       if 'neurons' in model_config[j]:
                          filters=model_config[j]['neurons']
                       else:
                           filters=w_out
                       kernel_W=w_in
                       kernel_H=1
                       Batch_Norm=0
                       type=model_config[j]['dtype']
                       layer_type='dense'
                       #activation_type='None'
                       #print(prec[layers[hls_i]])
                       #print(layers[hls_i])
                       bias=model_config[j]['use_bias']
                       if bias:
                         params=(kernel_H*kernel_W*c_in*filters)+filters
                       else:
                          params=(kernel_H*kernel_W*c_in*filters)
                       
                       rf=prec[layers[hls_i]]['ReuseFactor']
                       #print('rf',rf)
                       if 'weight' not in prec[layers[hls_i]]['Precision']:
                           print('missing',prec[layers[hls_i]])
                       else: 
                        precision=prec[layers[hls_i]]['Precision']['weight']
                        
                       inside = re.search(r"<([^>]*)>", precision).group(1)
                        
# Split by comma       
                       parts = inside.split(",")

# Assign to variables  
                       total_bits1     = int(parts[0])
                       integer_bits1   = int(parts[1])
                       
                       
                       result_auto=prec[layers[hls_i+1]]['Precision']['result']
# Split by comma       
                       if result_auto!='auto':
                             prec3=result_auto
                             result_auto=False
                             
                             prec3=prec3.strip()
                             pattern = r'(u)?fixed<\s*(\d+)\s*,\s*(\d+)'
                             match = re.match(pattern, prec3)
                             result_tot_prec=int(match.group(2))
                             result_int_prec=int(match.group(3))
                       else:
                        result_auto=True
                       
                       rf_times_param =   np.log((params/rf)+1)
                       param_bits=np.log(((total_bits1/18)*params)+1)
                       rf_times_precision = np.log(((params*total_bits1) / rf)+1)
                       if j+1<len(model_config):
                        
                        if model_config[j+1]['class_name'] == 'Activation':
                         skip_layer=1
                         prec2=prec[layers[hls_i+1]]['Precision']['table']
                         inside = re.search(r"<([^>]*)>", prec2).group(1)
                         parts = inside.split(",")
                         total_bits2     = int(parts[0])
                         integer_bits2   = int(parts[1])
                         #print('here')
                         activation_type=str(model_config[j+1]['activation'])
                         pattern = r"([a-z_]+)\((\d+),(\d+)\)"
                         has_activation=True
                         base = activation_type.split('(')[0]
                         table_size=prec[layers[hls_i+1]]['TableSize']
                         if base.startswith("quantized_"):
                           base = base[len("quantized_"):]
                         act_type = base
                         if act_type=='relu':
                             Relu=1
                         elif act_type=='softmax':
                             Softmax=1
                         elif act_type=='sigmoid':
                             Sigmoid=1
                         else:
                             Tanh=1 
                         #act_total = total_bits2
                         #act_int = integer_bits2
                         

                         result_auto=prec[layers[hls_i+1]]['Precision']['result']
                         #print(result_auto)
                         if result_auto!='auto':
                             prec3=result_auto
                             result_auto=False
                             prec3=prec3.strip()
                             pattern = r'(u)?fixed<\s*(\d+)\s*,\s*(\d+)'
                             match = re.match(pattern, prec3)
                             
                             result_tot_prec=int(match.group(2))
                             result_int_prec=int(match.group(3))
                             
                         else:
                            result_auto=True
                         hls_i+=2
                         
                        elif model_config[j+1]['class_name']=='Add':
                         if model_config[j+2]['class_name'] == 'Activation':
                          skip_layer=2
                          prec2=prec[layers[hls_i+2]]['Precision']['table']
                          inside = re.search(r"<([^>]*)>", prec2).group(1)
                          parts = inside.split(",")
                          total_bits2     = int(parts[0])
                          integer_bits2   = int(parts[1])
                         #print('here')
                          activation_type=str(model_config[j+2]['activation'])
                          pattern = r"([a-z_]+)\((\d+),(\d+)\)"
                          has_activation=True
                          base = activation_type.split('(')[0]
                          table_size=prec[layers[hls_i+2]]['TableSize']
                          if base.startswith("quantized_"):
                           base = base[len("quantized_"):]
                          act_type = base
                          if act_type=='relu':
                             Relu=1
                          elif act_type=='softmax':
                             Softmax=1
                          elif act_type=='sigmoid':
                             Sigmoid=1
                          else:
                             Tanh=1 
                         #act_total = total_bits2
                         #act_int = integer_bits2
                         

                          result_auto=prec[layers[hls_i+2]]['Precision']['result']
                         #print(result_auto)
                          if result_auto!='auto':
                             prec3=result_auto
                             result_auto=False
                             prec3=prec3.strip()
                             pattern = r'(u)?fixed<\s*(\d+)\s*,\s*(\d+)'
                             match = re.match(pattern, prec3)
                             
                             result_tot_prec=int(match.group(2))
                             result_int_prec=int(match.group(3))
                             
                          else:
                            result_auto=True
                          hls_i+=3 
                        else:
                     
                          hls_i+=2
                       else:
                      
                          hls_i+=1
                 
                 
                 else:
                     hls_i+=1
                 #print(model_config[j]['class_name'])             
                 if model_config[j]['class_name']=='AveragePooling2D' or model_config[j]['class_name'] == 'MaxPooling2D'  or model_config[j]['class_name'] == 'Dense' or model_config[j]['class_name'] == 'QConv2D':
                  #print('here',model_name)
                  #print(w_in)
                  csv_row=[model_name, w_in, w_out, total_bits1, integer_bits1, rf, filters, kernel_W, padding, layer_type, 0, param_bits, rf_times_param, rf_times_precision, type, Relu, Sigmoid, Tanh, Softmax, has_activation, total_bits2, integer_bits2, not result_auto, result_auto, result_tot_prec,result_int_prec]
                  writer.writerow(csv_row)
                 if skip_layer==1:
                     j+=2
                 elif skip_layer==2:
                     j+=3
                 else:
                     j+=1
                 #print('j',j )
                 #print('hls_i',hls_i)

            model_name+=1       
def parse_file_layers2(data,model_n,idx):

    

    print("Read in " + str(len(data)) + " models from JSON, parsing...")
    
    csv_header = [
        'model_number','w_in' , 'w_out','prec_total','prec_int', 'rf','filters','Kernel_W','padding','layer_type','BatchNorm'
        ,'Resource_Units' ,'Parallel_Ops',"Computational_Intensity","I/O_type",'Relu','Sigmoid','Tanh','Softmax','has_activation','table_precision_total','table_precision_int','has_everything','result_auto','result_total_precision','result_integer_precision']

    prec = data[0]['hls_config']["LayerName"]
    #print(prec)
    i=True 
    for key in prec:
        if i: 
            i = False
            continue
        prec = prec[key]["Precision"]['weight']
        break
    prec = re.sub(",[0-9]+\>", "", prec)
    prec = re.sub("fixed\<", "", prec)
    model_name=idx
    with open("auto_parsed_json_exemplar_layers_config.csv", 'a', newline='') as file:

        writer = csv.writer(file, quoting=csv.QUOTE_NONNUMERIC)

        
        
        for i in range(len(data)):
            
            # Access the first element of the data
            data_point = data[i]
            if not data_point:
                continue
            #meta_data = data_point['meta_data']
            if  not data_point['resource_report']:
                continue
            #print(model_name)
            #print(data_point['meta_data']['model_name'])
            if not( model_n in data_point['meta_data']['model_name']):
                continue
            
              
            model_config = data_point['model_config']
            
            # get a string representing all layers of the model
            #model_string, d_in, d_out = produce_model_string(model_config)

            # extract values from the HLS configuration
            hls_config = data_point['hls_config']
            #print('model name',model_name)
            prec = hls_config["LayerName"]
            
            layers=list(prec.keys())
            hls_i=1
            j=0
            while j<len(model_config):
                 
                 #print('layer',j)
                 d_in=0
                 activation_type='None'
                 d_out=0
                 h_in=0
                 w_in=0
                 Batch_Norm=0
                 
                 has_weight_prec=False
                 has_res_prec=False
                 has_table=False
                 c_in=0
                 rf_times_param=-1
                 skip_layer=0
                 h_out=0
                 w_out=0
                 c_out=0
                 act_int=-1
                 act_total=-1
                 act_type='None'
                 result_auto='None'
                 result_tot_prec=-1
                 result_int_prec=-1
                 table_size=-1
                 table_precision=0
                 filters=0
                 kernel_H=-1
                 kernel_W=-1
                 params=-1
                 has_activation=False
                 param_bits=-1
                 strides=0
                 padding='None'
                 type='float32'
                 rf=1
                 Relu=0
                 Softmax=0
                 Tanh=0
                 Sigmoid=0
                 layer_type='None'
                 precision='None'
                 rf_times_precision=-1
                 total_bits1=-1
                 integer_bits1=-1
                 rounding_mode1='None'
                 overflow_mode1='None'
                 total_bits2=-1
                 table_size=-1
                 integer_bits2=-1
                 rounding_mode2='None'
                 overflow_mode2='None'
                 if model_config[j]['class_name']=='InputLayer':
                     j+=1
                     continue

                 if model_config[j]['class_name'] == 'Dense':
                       has_weight_prec=True
                       has_table=True
                       h_in=1
                       w_in=model_config[j]['input_shape'][1]
                       c_in=1
                       h_out=1
                       w_out=model_config[j]['output_shape'][1]
                       c_out=1
                       d_out=str(model_config[j]['output_shape'][1])
                       if i==249159:
                         print(model_config[j])
                       if 'neurons' in model_config[j]:
                          filters=model_config[j]['neurons']
                       else:
                           filters=w_out
                       kernel_W=w_in
                       kernel_H=1
                       Batch_Norm=0
                       type=model_config[j]['dtype']
                       layer_type='dense'
                       #activation_type='None'
                       #print(prec[layers[hls_i]])
                       #print(layers[hls_i])
                       bias=model_config[j]['use_bias']
                       if bias:
                         params=(kernel_H*kernel_W*c_in*filters)+filters
                       else:
                          params=(kernel_H*kernel_W*c_in*filters)
                       
                       rf=prec[layers[hls_i]]['ReuseFactor']
                       #print('rf',rf)
                       if 'weight' not in prec[layers[hls_i]]['Precision']:
                           print('missing',prec[layers[hls_i]])
                       else: 
                        precision=prec[layers[hls_i]]['Precision']['weight']
                        #print(prec)
                       inside = re.search(r"<([^>]*)>", precision).group(1)
                        
# Split by comma       
                       parts = inside.split(",")

# Assign to variables  
                       total_bits1     = int(parts[0])
                       integer_bits1   = int(parts[1])
                       
                       
                       result_auto=prec[layers[hls_i+1]]['Precision']['result']
# Split by comma       
                       if result_auto!='auto':
                             prec3=result_auto
                             result_auto=False
                             
                             prec3=prec3.strip()
                             pattern = r'(u)?fixed<\s*(\d+)\s*,\s*(\d+)'
                             match = re.match(pattern, prec3)
                             result_tot_prec=int(match.group(2))
                             result_int_prec=int(match.group(3))
                       else:
                        result_auto=True
                       
                       rf_times_param =   np.log((params/rf)+1)
                       param_bits=np.log(((total_bits1/18)*params)+1)
                       rf_times_precision = np.log(((params*total_bits1) / rf)+1)
                       if j+1<len(model_config):
                        
                        if model_config[j+1]['class_name'] == 'Activation':
                         skip_layer=1
                         prec2=prec[layers[hls_i+1]]['Precision']['table']
                         inside = re.search(r"<([^>]*)>", prec2).group(1)
                         parts = inside.split(",")
                         total_bits2     = int(parts[0])
                         integer_bits2   = int(parts[1])
                         #print('here')
                         activation_type=str(model_config[j+1]['activation'])
                         pattern = r"([a-z_]+)\((\d+),(\d+)\)"
                         has_activation=True
                         base = activation_type.split('(')[0]
                         table_size=prec[layers[hls_i+1]]['TableSize']
                         if base.startswith("quantized_"):
                           base = base[len("quantized_"):]
                         act_type = base
                         if act_type=='relu':
                             Relu=1
                         elif act_type=='softmax':
                             Softmax=1
                         elif act_type=='sigmoid':
                             Sigmoid=1
                         else:
                             Tanh=1 
                         #act_total = total_bits2
                         #act_int = integer_bits2
                         

                         result_auto=prec[layers[hls_i+1]]['Precision']['result']
                         #print(result_auto)
                         if result_auto!='auto':
                             prec3=result_auto
                             result_auto=False
                             prec3=prec3.strip()
                             pattern = r'(u)?fixed<\s*(\d+)\s*,\s*(\d+)'
                             match = re.match(pattern, prec3)
                             
                             result_tot_prec=int(match.group(2))
                             result_int_prec=int(match.group(3))
                             
                         else:
                            result_auto=True
                         hls_i+=2
                         
                        elif model_config[j+1]['class_name']=='Add':
                         if model_config[j+2]['class_name'] == 'Activation':
                          skip_layer=2
                          prec2=prec[layers[hls_i+2]]['Precision']['table']
                          inside = re.search(r"<([^>]*)>", prec2).group(1)
                          parts = inside.split(",")
                          total_bits2     = int(parts[0])
                          integer_bits2   = int(parts[1])
                         #print('here')
                          activation_type=str(model_config[j+2]['activation'])
                          pattern = r"([a-z_]+)\((\d+),(\d+)\)"
                          has_activation=True
                          base = activation_type.split('(')[0]
                          table_size=prec[layers[hls_i+2]]['TableSize']
                          if base.startswith("quantized_"):
                           base = base[len("quantized_"):]
                          act_type = base
                          if act_type=='relu':
                             Relu=1
                          elif act_type=='softmax':
                             Softmax=1
                          elif act_type=='sigmoid':
                             Sigmoid=1
                          else:
                             Tanh=1 
                         #act_total = total_bits2
                         #act_int = integer_bits2
                         

                          result_auto=prec[layers[hls_i+2]]['Precision']['result']
                         #print(result_auto)
                          if result_auto!='auto':
                             prec3=result_auto
                             result_auto=False
                             prec3=prec3.strip()
                             pattern = r'(u)?fixed<\s*(\d+)\s*,\s*(\d+)'
                             match = re.match(pattern, prec3)
                             
                             result_tot_prec=int(match.group(2))
                             result_int_prec=int(match.group(3))
                             
                          else:
                            result_auto=True
                          hls_i+=3 
                        else:
                     
                          hls_i+=2
                       else:
                      
                          hls_i+=1
                 
                 
                 else:
                     hls_i+=1
                              
                 if model_config[j]['class_name']=='AveragePooling2D' or model_config[j]['class_name'] == 'MaxPooling2D'  or model_config[j]['class_name'] == 'Dense' or model_config[j]['class_name'] == 'QConv2D':
                 
                                    csv_row=[model_name, w_in, w_out, total_bits1, integer_bits1, rf, filters, kernel_W, padding, layer_type, 0, param_bits, rf_times_param, rf_times_precision, type, Relu, Sigmoid, Tanh, Softmax, has_activation, total_bits2, integer_bits2, not result_auto, result_auto, result_tot_prec,result_int_prec]

                                    writer.writerow(csv_row)
                 if skip_layer==1:
                     j+=2
                 elif skip_layer==2:
                     j+=3
                 else:
                     j+=1
                 
            model_name+=1
def parse_file_model(data,model_n):

    

    print("Read in " + str(len(data)) + " models from JSON, parsing...")

   

    #prec = data[0]['hls_config']["LayerName"]
    #print(prec)
    #i=True 
    #for key in prec:
     #   if i: 
      #      i = False
       #     continue
        #prec = prec[key]["Precision"]['weight']
        #break
    #prec = re.sub(",[0-9]+\>", "", prec)
    #prec = re.sub("fixed\<", "", prec)

    

    csv_header = [
        'model_number', 'xczu9egffvb11562e','xc7z020clg4001','xcu200fsgd21042e','xcu250figd21042Le','strategy', 
        'TargetClockPeriod_hls', 'EstimatedClockPeriod_hls', 
        'BestLatency_hls', 'WorstLatency_hls', 'IntervalMin_hls', 'IntervalMax_hls', 
        'BRAM_18K_hls', 'DSP_hls', 'FF_hls', 'LUT_hls']

    #prec = data[0]['hls_config']["LayerName"]
    #print(prec)
    #i=True 
    #for key in prec:
     #   if i: 
      #      i = False
       #     continue
        #prec = prec[key]["Precision"]['weight']
        #break
    #prec = re.sub(",[0-9]+\>", "", prec)
    #prec = re.sub("fixed\<", "", prec)
    model_name=0
    with open("auto_parsed_json_exemplar_models.csv", 'w', newline='') as file:

        writer = csv.writer(file, quoting=csv.QUOTE_NONNUMERIC)
        writer.writerow(csv_header)
        
        
        for i in range(len(data)):
            xczu9egffvb11562e=0
            xc7z020clg4001=0
            xcu200fsgd21042e=0
            xcu250figd21042Le=0
            Latency=0
            Resource=0
            # Access the first element of the data
            data_point = data[i]
            if not data_point:
                continue
            if not( model_n in data_point['meta_data']['model_name']):
                continue
            #meta_data = data_point['meta_data']
            board=data_point['target_part']
            if board=='xczu9eg-ffvb1156-2-e':
                xczu9egffvb11562e=1
            elif board=='xc7z020clg400-1':
                xc7z020clg4001=1
            elif board=='xcu200-fsgd2104-2-e':
                xcu200fsgd21042e=1
            else:
                xcu250figd21042Le=1

            
            if i==0:
                print(data_point['resource_report'])
            model_config = data_point['model_config']

            # get a string representing all layers of the model
            #model_string, d_in, d_out = produce_model_string(model_config)
         
            # extract values from the HLS configuration
            hls_config = data_point['hls_config']

            #prec = hls_config["LayerName"]
            #d=True 
            #for key in prec:
                #if d: 
                   # d = False
                    #continue
                #prec = prec[key]["Precision"]['weight']
                #break
            #prec = re.search(r'fixed<(\d+)', prec).group(1)


            #model_file = meta_data['artifacts_file']

            #rf = hls_config['Model']['ReuseFactor']

            strategy = hls_config['Model']['Strategy']
            strategy=strategy.lower()
            if strategy=='latency':
                Latency=1
            else:
                Resource=1

            # extract values from latency report
            latency_report = data_point['latency_report']
            
            if not latency_report:
                continue
            target_clock = latency_report['target_clock']
              
            estimated_clock = latency_report['estimated_clock']
            if 'interval_min' in latency_report:

             interval_min=latency_report['interval_min']
            else:
                continue
            interval_max=latency_report['interval_max']
            best_latency = latency_report['cycles_min']

            worst_latency = latency_report['cycles_max']

            # extract values from resource report
            resource_report = data_point['resource_report']
            if not resource_report:
                continue
            if 'BRAM' in resource_report:
                bram = resource_report['BRAM']
            else:
                bram = resource_report['bram']


            if 'DSP' in resource_report:
                dsp = resource_report['DSP']
            else:
                dsp = resource_report['dsp']


            if 'FF' in resource_report:
                ff = resource_report['FF']
            else:
                ff = resource_report['ff']


            if 'LUT' in resource_report:
                lut = resource_report['LUT']
            else:
                lut = resource_report['lut']


            

            #rf_times_precision = int(prec) * int(rf)

            # only successes are in this dataset for now, trivially true for bookkeeping
            #hls_synth_success = "TRUE"

            csv_row = [
            model_name,xczu9egffvb11562e, xc7z020clg4001,xcu200fsgd21042e,xcu250figd21042Le , strategy,
            target_clock, estimated_clock, best_latency, worst_latency,interval_min,interval_max,
            bram, dsp, ff, lut]
            writer.writerow(csv_row)
            model_name+=1
    return model_name
def parse_file_model2(data,model_n,idx):

    

    print("Read in " + str(len(data)) + " models from JSON, parsing...")

   

    #prec = data[0]['hls_config']["LayerName"]
    #print(prec)
    #i=True 
    #for key in prec:
     #   if i: 
      #      i = False
       #     continue
        #prec = prec[key]["Precision"]['weight']
        #break
    #prec = re.sub(",[0-9]+\>", "", prec)
    #prec = re.sub("fixed\<", "", prec)

    

    csv_header = [
        'model_number', 'xczu9egffvb11562e','xc7z020clg4001','xcu200fsgd21042e','xcu250figd21042Le', 'strategy', 
        'TargetClockPeriod_hls', 'EstimatedClockPeriod_hls', 
        'BestLatency_hls', 'WorstLatency_hls', 'IntervalMin_hls', 'IntervalMax_hls', 
        'BRAM_18K_hls', 'DSP_hls', 'FF_hls', 'LUT_hls']

    #prec = data[0]['hls_config']["LayerName"]
    #print(prec)
    #i=True 
    #for key in prec:
     #   if i: 
      #      i = False
       #     continue
        #prec = prec[key]["Precision"]['weight']
        #break
    #prec = re.sub(",[0-9]+\>", "", prec)
    #prec = re.sub("fixed\<", "", prec)
    model_name=idx
    with open("auto_parsed_json_exemplar_models.csv", 'a', newline='') as file:

        writer = csv.writer(file, quoting=csv.QUOTE_NONNUMERIC)
        
        
        
        for i in range(len(data)):
            xczu9egffvb11562e=0
            xc7z020clg4001=0
            xcu200fsgd21042e=0
            xcu250figd21042Le=0
            Latency=0
            Resource=0

            # Access the first element of the data
            data_point = data[i]
            if not data_point:
                continue
            if not( model_n in data_point['meta_data']['model_name']):
                continue
            #meta_data = data_point['meta_data']
            board=data_point['target_part']
            if board=='xczu9eg-ffvb1156-2-e':
                xczu9egffvb11562e=1
            elif board=='xc7z020clg400-1':
                xc7z020clg4001=1
            elif board=='xcu200-fsgd2104-2-e':
                xcu200fsgd21042e=1
            else:
                xcu250figd21042Le=1

            
            if i==0:
                print(data_point['resource_report'])
            model_config = data_point['model_config']

            # get a string representing all layers of the model
            #model_string, d_in, d_out = produce_model_string(model_config)
         
            # extract values from the HLS configuration
            hls_config = data_point['hls_config']

            #prec = hls_config["LayerName"]
            #d=True 
            #for key in prec:
                #if d: 
                   # d = False
                    #continue
                #prec = prec[key]["Precision"]['weight']
                #break
            #prec = re.search(r'fixed<(\d+)', prec).group(1)


            #model_file = meta_data['artifacts_file']

            #rf = hls_config['Model']['ReuseFactor']

            strategy = hls_config['Model']['Strategy']
            strategy=strategy.lower()
            if strategy=='latency':
                Latency=1
            else:
                Resource=1
            # extract values from latency report
            latency_report = data_point['latency_report']
            
            if not latency_report:
                continue
            target_clock = latency_report['target_clock']
              
            estimated_clock = latency_report['estimated_clock']
            if 'interval_min' in latency_report:

             interval_min=latency_report['interval_min']
            else:
                continue
            interval_max=latency_report['interval_max']
            best_latency = latency_report['cycles_min']

            worst_latency = latency_report['cycles_max']

            # extract values from resource report
            resource_report = data_point['resource_report']
            if not resource_report:
                continue
            if 'BRAM' in resource_report:
                bram = resource_report['BRAM']
            else:
                bram = resource_report['bram']


            if 'DSP' in resource_report:
                dsp = resource_report['DSP']
            else:
                dsp = resource_report['dsp']


            if 'FF' in resource_report:
                ff = resource_report['FF']
            else:
                ff = resource_report['ff']


            if 'LUT' in resource_report:
                lut = resource_report['LUT']
            else:
                lut = resource_report['lut']


            

            #rf_times_precision = int(prec) * int(rf)

            # only successes are in this dataset for now, trivially true for bookkeeping
            #hls_synth_success = "TRUE"

            csv_row = [
            model_name,xczu9egffvb11562e, xc7z020clg4001,xcu200fsgd21042e,xcu250figd21042Le , strategy,
            target_clock, estimated_clock, best_latency, worst_latency,interval_min,interval_max,
            bram, dsp, ff, lut]
            writer.writerow(csv_row)
            model_name+=1
    return model_name


# Example usage:
# combine_csv_files("path/to/csv/folder", "path/to/combined_output.csv")

    
#parse_file_layers('wa-hls4ml/test/test_conv2d_merged.json')
#parse_file_model('wa-hls4ml/test/test_conv2d_merged.json')
path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/wa-hls4ml/exemplar'
dataset=data_reader(path)

print(len(dataset))
#start here
parse_file_layers(dataset,'Jet')
i=parse_file_model(dataset,'Jet')
print('bound',i)
parse_file_layers2(dataset,'Quarks',i)
i=parse_file_model2(dataset,'Quarks',i)
print('bound',i)
parse_file_layers2(dataset,'Anomaly',i)
i=parse_file_model2(dataset,'Anomaly',i)
print('bound',i)
parse_file_layers2(dataset,'Particle',i)
i=parse_file_model2(dataset,'Particle',i)
print('bound',i)
parse_file_layers2(dataset,'Bipc',i)
i=parse_file_model2(dataset,'Bipc',i)
print('bound',i)
parse_file_layers2(dataset,'Automlp',i)
i=parse_file_model2(dataset,'Automlp',i)
print('bound',i)
parse_file_layers2(dataset,'Cookie',i)
i=parse_file_model2(dataset,'Cookie',i)
print('bound',i)
print('Parsing successful, file saved as "auto_parsed_json.csv"')