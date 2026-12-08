# -*- coding: utf-8 -*-
"""
Created on Mon Nov  2 15:46:26 2026

@author: letuin
"""
# run-->configuration per file  --> 
# Runner : external terminal
# following  directory  :  ......pyworkspace

import streamlit as st
import sys
from streamlit.web import cli as stcli
import project2 as pj2



@st.cache_data
def get_all_dataset():
    
    with st.spinner('데이터 세트를 구성 중입니다...'):
        
        df_pecvd, df_waf, df_recipe=pj2.load_data()    
        print('ok')
    
    return df_pecvd, df_waf, df_recipe


df_pecvd, df_waf, df_recipe=get_all_dataset()


# 1. 페이지 설정

st.set_page_config(page_title='letuin', layout='wide')









def main() :
    menus = ["1.(EDA) 데이터 탐색", "2. anova_pro", "3. menu3"]
    menu=st.sidebar.radio("렛유인", menus)
    
    if menu == menus[0]:
        st.markdown(menu)
        
        st.dataframe(df_pecvd)
        st.dataframe(df_waf)
        st.dataframe(df_recipe)
        
        
        
        
        
    elif menu == menus[1]:
        st.markdown(menu)
        st.dataframe(pj2.anova_pro(df_waf, 'Prerun1'))
        
        
        
if __name__ == "__main__": # 전체(external terminal) 실행을 했나?
     if st.runtime.exists():
         main()
     else:
         sys.argv = ['streamlit', "run", sys.argv[0]]
         sys.exit(stcli.main())       
      
