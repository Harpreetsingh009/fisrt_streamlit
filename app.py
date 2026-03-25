import streamlit as st
import pandas as pd
import joblib
from joblib import load

model = load('tree.joblib')
train_cols = load('columns.joblib')
st.title('🚢⚓ Titanic Survival prediction')


Pclass =  st.selectbox("Pclass", [1,2,3])

Sex = st.selectbox("Sex",[0,1])

Embarked = st.selectbox("Embarked",[0,1,2])

Age_cat = st.selectbox("Age category",[0,1,2,3])

Fare_cat = st.selectbox("Fare category",[0,1,2,3])

Family  = st.selectbox("Family",[0,1])


# convert to dataframe


input_df = pd.DataFrame({
    
    'Pclass' : [Pclass],
    
    'Sex' :  [Sex],
    
    'Embarked' : [Embarked],
    
    'Age category' : [Age_cat],
    
    'Fare category' : [Fare_cat],
    
    'Family ': [Family]
    
    
    
})

input_df = input_df.reindex(columns=train_cols,fill_value=0)

if st.button("Predict"):
    result = model.predict(input_df)
    
    if result[0]==1:
        st.success("Survived ✅")
        
    else:
        st.error("Did not survive ❌")
        
        
        
        
prob = model.predict_proba(input_df)
st.write("Survival Probability : " , prob[0][1])        
        

