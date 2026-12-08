# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 09:53:31 2026

@author: letuin
"""

import pandas as pd
from scipy import stats

# %%   1.EDA (데이터 탐색)  df_pecvd, df_waf, df_recipe
PATH_PECVD = "data/pjt2_eqp_paramters.xlsx"
PATH_COORD = "data/pjt2_coordinate.xlsx"
PATH_THK = "data/pjt2_thickness.xlsx"

# 1.데이터 전처리
def load_data(stepname='Depo'):
    
    df_all = pd.read_excel(PATH_PECVD, engine='openpyxl')
    #  df_all.columns
    df_pecvd = df_all[df_all['chA_VIR_Step_Name']=='Depo']
    df_pecvd.dropna(axis=1, inplace=True)  
    # Auto 2250 0
    df_pecvd['chA_VIR_APC_Setpoint'] \
        =df_pecvd['chA_VIR_APC_Setpoint'].str.split(' ').str[1] 
    df_pecvd['chA_VIR_APC_Setpoint']=\
            df_pecvd['chA_VIR_APC_Setpoint'].astype('int')
    
    df_pecvd = df_pecvd.drop(columns=
                [c for c in df_pecvd.columns if df_pecvd[c].nunique() <= 1])   
    df_pecvd = df_pecvd.reset_index()
    # wafer 자료 
    df_coor = pd.read_excel(PATH_COORD, engine='openpyxl')
    df_thk = pd.read_excel(PATH_THK, engine='openpyxl')
    
    # df_thk.columns
    df_thk.columns = [s.strip() for s in df_thk.columns]
    
    df_waf = pd.concat([df_coor, df_thk.iloc[:, 1:]], axis=1)
    df_recipe = setpoint_pro(df_pecvd, df_waf)
    df_recipe['WaferNo']=df_recipe['WaferNo'].str.split('_').str[3]
    
    return df_pecvd, df_waf, df_recipe
    
    
def setpoint_pro(df_pecvd, df_waf):
    setpoint=[
    'chA_VIR_Recipe_Name', # Recipe_Name    문자형식이고 시계열시 순서가 1 ~ 18이 아님 2,3,4,5,     18, 1 ?
    'chA_AO_mfc2_setpoint_Si2H6', # 가스유랑 Si2H6    시투에이치식스  다이 실란
    'chA_AO_mfc3_setpoint_N2O',  # N2O O는 영문 대문자 산화막(Si2H6)·질화/산질화막 특성이나 증착률, 웨이퍼 간 균일도(Uniformity)에 영향
    'chA_AO_mfc10_setpoint_TN2', #TN2
    'chA_VIR_APC_Setpoint',  # Pressure
    'USER RF SET',   #Power   기존 recipe랑 다름
    'chA_VIR_Heater_Temp_Set' ]  #Temp        
   
    flow = ['chA_AI_mfc2_flow_Si2H6', # Si2H6
           'chA_AI_mfc3_flow_N2O',   # N2O는 화학식으로 아산화질소(Nitrous Oxide)
           'chA_AI_mfc10_flow_TN2', 
           'chA_AI_Manometer_Pressure',
           'FORWARD POWER',   #Power
           'chA_VIR_Heater_Temp'  #Temp  
           ]
   
    df_t=df_pecvd[setpoint+flow] 
    # 컬럼명 수정
    df_t.columns=['WaferNo', 'rep_Si2H6', 'rep_N2O', 'rep_TN2', 'rep_Pressure', 'rep_Power', 'rep_Temp',
                  'flow_Si2H6', 'flow_N2O', 'flow_TN2', 'flow_Pressure', 'flow_Power', 'flow_Temp']

    
    tmean_list=[]
    cmean_list=[]
    unif_list=[]
    for w in  df_t['WaferNo'] :  #'chA_VIR_Recipe_Name'
        wno=w.split('_')[3]
        tdf = df_waf['Run#'+wno]
        # tdf = df_waf['Run#'+'1']
        cmean=tdf.iloc[:25].mean()  #center mean 0 ~ 24까지 
        tmean=tdf.mean()
        tuni= (tdf.max()-tdf.min())/(tdf.max() + tdf.min())*100
        tmean_list.append(tmean)
        cmean_list.append(cmean)  
        unif_list.append(tuni)
    df_t['waf_mean']=tmean_list
    df_t['waf_cmean']=cmean_list
    df_t['waf_uniformity']=unif_list     

    # df_t  (547, 16)
    return df_t
    
'''
df_pecvd, df_waf, df_recipe=load_data()


'''    
# %%
def anova_pro(df_waf, target):
    # pip install scipy
    # from scipy import stats
    # target='Prerun1'
    anovali = []
    for col in df_waf.columns[3:]:
        f_val, p_val = stats.f_oneway(df_waf[col], df_waf[target])   # Prerun1
        anovali.append([p_val, f_val])
    
    df_anova = pd.DataFrame(anovali)   
    df_anova.index = df_waf.columns[3:].tolist()
    df_sorted = df_anova.sort_values(by=1)
    return df_sorted
    
'''    
df_sorted=anova_pro(df_waf, 'Prerun1')    
'''    
   
