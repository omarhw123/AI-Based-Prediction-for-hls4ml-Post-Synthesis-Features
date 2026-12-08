# data = categorized_models["Quarks"]

import json
import csv
import numpy as np
import re 

def data_reader(file):
    with open(file, 'r') as json_file:
        data = json.load(json_file)
    return data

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

def parse_file_layers(file):

    data = data_reader(file)

    print("Read in " + str(len(data)) + " models from JSON, parsing...")

    csv_header = [
        'model_number', 'h_in','c_in','h_out', 'c_out','prec_total','prec_int', 'rf','filters','Kernel_W','padding','layer_type',
        'strides', 'Computational_Intensity','Resource_Units',"Parallel_Ops","I/O_type",'has_activation','activation_type','activation_total_precision','activation_integer_precision','table_precision_total','table_precision_int','has_everything','result_auto','result_precision_total','result_precision_integer','table_size']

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

    with open("auto_parsed_json_conv1dvalid_layers_config.csv", 'w', newline='') as file:

        writer = csv.writer(file, quoting=csv.QUOTE_NONNUMERIC)

        writer.writerow(csv_header)

        for i in range(len(data)):

            # Access the first element of the data
            data_point = data[i]
            
            #meta_data = data_point['meta_data']
            if  not data_point['resource_report']:
                continue
            model_name = i

            model_config = data_point['model_config']
            
            # get a string representing all layers of the model
            #model_string, d_in, d_out = produce_model_string(model_config)

            # extract values from the HLS configuration
            hls_config = data_point['hls_config']
            
            prec = hls_config["LayerName"]
            
            layers=list(prec.keys())
            hls_i=1
            #print('model',model_name)
            j=1
            while j < len(model_config):
                 if model_name==5:
                     print('layer',j,model_config[j]['class_name'])
                 d_in=0
                 activation_type='None'
                 d_out=0
                 h_in=0
                 w_in=0
                 c_in=0
                 h_out=0
                 w_out=0
                 c_out=0
                 rf_times_param=-1
                 has_everything=False
                 result_auto=True
                 result_tot_prec=-1
                 result_int_prec=-1
                 #table_size=0
                 skip_layer=0
                 table_precision=0
                 filters=0
                 kernel_H=1
                 params=-1
                 param_bits=-1
                 kernel_W=-1
                 strides=0
                 has_activ=False
                 padding='None'
                 type='None'
                 rf=-1
                 act_type='None'
                 act_int=-1
                 act_total=-1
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
                 #print('layer',j,model_config[j]['class_name'])
                 
                 if model_config[j]['class_name'] == 'QConv1D': 
                   has_everything=True
                   input_shape=model_config[j]['input_shape']
                   layer_type='conv2d'
                   activation_type='None'
                   h_in=input_shape[1]
                   c_in=input_shape[2]
                   out_shape=model_config[j]['output_shape']
                   h_out=out_shape[1]
                   c_out=out_shape[2]
                   filters=model_config[j]['filters']
                   kernel_W=model_config[j]['kernel_size'][0]
                   strides=model_config[j]['strides'][0]
                   padding=model_config[j]['padding']
                   bias=model_config[j]['use_bias']
                   if bias:
                         params=(kernel_H*kernel_W*c_in*filters)+filters
                   else:
                          params=(kernel_H*kernel_W*c_in*filters)
                   type=model_config[j]['dtype']
                   #print('reuse: ',prec[layers[hls_i]]['ReuseFactor'])
                   #print('hls_layer',hls_i)
                   rf=prec[layers[hls_i]]['ReuseFactor']
                   #print(prec[layers[hls_i]])
                   precision=prec[layers[hls_i]]['Precision']['weight']
                   
                   inside = re.search(r"<([^>]*)>", precision).group(1)
                   
# Split by comma   
                   parts = inside.split(",")

# Assign to variables
                   total_bits1     = int(parts[0])
                   integer_bits1   = int(parts[1])
                   rounding_mode1  = parts[2]
                   overflow_mode1  = parts[3]
                   table_size=prec[layers[hls_i+1]]['TableSize']
                   prec2=prec[layers[hls_i+1]]['Precision']['table']
                   inside = re.search(r"<([^>]*)>", prec2).group(1)
                   parts = inside.split(",")
                   total_bits2     = int(parts[0])
                   integer_bits2   = int(parts[1])
                   result_auto=prec[layers[hls_i]]['Precision']['result']
                   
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
                    if model_config[j+1]['class_name'] == 'QActivation':
                         skip_layer=1
                         activation_type=str(model_config[j+1]['activation'])
                         pattern = r"([a-z_]+)\((\d+),(\d+)\)"
                         has_activ=True
                         match = re.search(pattern, activation_type)
    
                         if match:
                           act_type = match.group(1)
                           act_total = int(match.group(2))
                           act_int = int(match.group(3))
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
                      
                     hls_i+=2 
                 elif model_config[j]['class_name'] == 'QDense':
                       has_everything=True
                       h_in=model_config[j]['input_shape'][1]
                       c_in=1
                       h_out=model_config[j]['output_shape'][1]
                       c_out=1
                      
                       d_out=str(model_config[j]['output_shape'][1])
                       filters=model_config[j]['neurons']
                       kernel_W=h_in
                       params=filters*kernel_W*c_in
                       type=model_config[j]['dtype']
                       layer_type='dense'
                       #activation_type='None'
                       #print(prec[layers[hls_i]])
                       #print(layers[hls_i])
                       rf=prec[layers[hls_i]]['ReuseFactor']
                       #print('rf',rf)
                       precision=prec[layers[hls_i]]['Precision']['weight']
                       inside = re.search(r"<([^>]*)>", precision).group(1)
                   
# Split by comma   
                       parts = inside.split(",")

# Assign to variables
                       total_bits1     = int(parts[0])
                       integer_bits1   = int(parts[1])
                       rounding_mode1  = parts[2]
                       overflow_mode1  = parts[3]
                       table_size=prec[layers[hls_i+1]]['TableSize']
                       prec2=prec[layers[hls_i+1]]['Precision']['table']
                       inside = re.search(r"<([^>]*)>", prec2).group(1)
# Split by comma   
                       parts = inside.split(",")
                       total_bits2     = int(parts[0])
                       integer_bits2   = int(parts[1])
                       result_auto=prec[layers[hls_i]]['Precision']['result']
                   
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
                        if model_config[j+1]['class_name'] == 'QActivation':
                         activation_type=str(model_config[j+1]['activation'])
                         pattern = r"([a-z_]+)\((\d+),(\d+)\)"
                         has_activ=True
                         match = re.search(pattern, activation_type)
    
                         if match:
                           act_type = match.group(1)
                           act_total = int(match.group(2))
                           act_int = int(match.group(3))
                         result_auto=prec[layers[hls_i+2]]['Precision']['result']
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
                         #print('hello')
                         skip_layer=1
                         
                                              
                        else:
                          
                         hls_i+=2
                       else:
                         
                        hls_i+=2
                 
                 elif  model_config[j]['class_name'] == 'MaxPooling1D':    
                        layer_type='maxpooling'
                        input_shape=model_config[j]['input_shape']
                        out_shape=model_config[j]['output_shape']
                        h_in=input_shape[1]
                        c_in=input_shape[2]
                        h_out=out_shape[1]
                        c_out=out_shape[2]
                        type=model_config[j]['dtype']
                        rf=1
                        result_auto=prec[layers[hls_i]]['Precision']['result']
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
                        hls_i+=1
                 elif  model_config[j]['class_name'] == 'AveragePooling1D':
                        layer_type='avgpooling'
                        input_shape=model_config[j]['input_shape']
                        out_shape=model_config[j]['output_shape']
                        h_in=input_shape[1]
                        c_in=input_shape[2]
                        
                        h_out=out_shape[1]
                        c_out=out_shape[2]
                        
                        type=model_config[j]['dtype']
                        rf=1
                        result_auto=prec[layers[hls_i]]['Precision']['result']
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
                        hls_i+=1
                        
                 else:
                     hls_i+=1
                                   
                 if model_config[j]['class_name']=='AveragePooling1D' or model_config[j]['class_name'] == 'MaxPooling1D'  or model_config[j]['class_name'] == 'QDense' or model_config[j]['class_name'] == 'QConv1D':
                  #print(model_name)
                  csv_row = [
                model_name, h_in, c_in,h_out,c_out,total_bits1, integer_bits1, rf, filters,
                 kernel_W, padding, layer_type, strides, rf_times_param,param_bits,rf_times_precision,
                type, has_activ,act_type, act_total,act_int,total_bits2, integer_bits2, has_everything,result_auto,result_tot_prec,result_int_prec,table_size]

                  writer.writerow(csv_row)
                 if skip_layer==0:
                     j+=1
                 else:
                     j+=2


def parse_file_model(file):

    data = data_reader(file)

    print("Read in " + str(len(data)) + " models from JSON, parsing...")

    csv_header = [
        'model_number', 'board','model_file', 'strategy', 
        'TargetClockPeriod_hls', 'EstimatedClockPeriod_hls', 
        'BestLatency_hls', 'WorstLatency_hls', 'IntervalMin_hls', 'IntervalMax_hls', 
        'BRAM_18K_hls', 'DSP_hls', 'FF_hls', 'LUT_hls', 'URAM_hls']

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
    count=0
    count_read=0
    with open("auto_parsed_json_conv1dvalid_models.csv", 'w', newline='') as file:

        writer = csv.writer(file)
        writer.writerow(csv_header)

        for i in range(len(data)):

            # Access the first element of the data
            data_point = data[i]
            count+=1
            meta_data = data_point['meta_data']
            board=data_point['target_part']
            model_name = i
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


            model_file = meta_data['artifacts_file']

            #rf = hls_config['Model']['ReuseFactor']

            strategy = hls_config['Model']['Strategy']

            # extract values from latency report
            latency_report = data_point['latency_report']
            
            if not latency_report:
                continue
            target_clock = latency_report['target_clock']
              
            estimated_clock = latency_report['estimated_clock']
            interval_min=latency_report['interval_min']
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


            if 'URAM' in resource_report:
                uram = resource_report['URAM']
            else:
                uram = resource_report['uram']

            #rf_times_precision = int(prec) * int(rf)

            # only successes are in this dataset for now, trivially true for bookkeeping
            #hls_synth_success = "TRUE"

            csv_row = [
            model_name,board ,model_file, strategy,
            target_clock, estimated_clock, best_latency, worst_latency,interval_min,interval_max,
            bram, dsp, ff, lut, uram]

            writer.writerow(csv_row)
            count_read+=1
    print(count)
    print(count_read)
    
parse_file_layers('wa-hls4ml/val/val_conv1d_merged.json')
parse_file_model('wa-hls4ml/val/val_conv1d_merged.json')

print('Parsing successful, file saved as "auto_parsed_json.csv"')