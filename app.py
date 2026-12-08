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
# 1. 페이지 설정

st.set_page_config(page_title='letuin', layout='wide')

def main() :
    menus = ["1. menu1", "2. menu2", "3. menu3"]
    menu=st.sidebar.radio("렛유인", menus)
    
    if menu == menus[0]:
        st.markdown(menu)
        
    elif menu == menus[1]:
        st.markdown(menu)
        
        
if __name__ == "__main__": # 전체(external terminal) 실행을 했나?
     if st.runtime.exists():
         main()
     else:
         sys.argv = ['streamlit', "run", sys.argv[0]]
         sys.exit(stcli.main())       
      