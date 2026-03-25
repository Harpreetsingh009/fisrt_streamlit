import streamlit as st
import pandas as pd
from joblib import load

model = load('tree.joblib')
train_cols = load('columns.joblib')
data = load('data.joblib')


st.set_page_config(page_title="First User Interface ",layout="wide")


st.title('🚢⚓ Titanic Dashborad')
st.markdown("## *Interactive ML Dashboard with TItanic UI*")

st.divider()



st.sidebar.header("  Passenger Details")

Pclass = st.sidebar.radio("Passenger class",[1,2,3])


Sex = st.sidebar.radio("Sex",["Male","Female"])
Sex = 1 if Sex == "Male" else 0

st.write("Enter passenger details to predict survival chances. ")

Pclass = st.selectbox("Passenger Class", [1, 2, 3], key="pclass")


Sex = st.selectbox("Sex", ["Male", "Female"], key="sex")
Sex = 1 if Sex == "Male" else 0

Embarked = st.sidebar.selectbox("Port of Embarkation", ["Cherbourg", "Queenstown", "Southampton"], key="embarked")
emb_map = {"Cherbourg": 0, "Queenstown": 1, "Southampton": 2}
Embarked = emb_map[Embarked]

Age_cat= st.sidebar.slider("Age Category (0:Child --- 3:Senior -- 1:Young -- 2:Adult)", 0,3,1)

Fare_cat = st.sidebar.slider("Fare Category (0:Low -- 3: Very High -- 1:high)", 0,3,1)



Family = st.sidebar.radio("Family Onboard " , ["NO", "Yes"])
Family = 1 if Family == "Yes" else 0


# Embarked = st.selectbox("Port of Embarkation", ["Cherbourg", "Queenstown", "Southampton"], key="embarked")
# emb_map = {"Cherbourg": 0, "Queenstown": 1, "Southampton": 2}
# Embarked = emb_map[Embarked]

# Age_cat = st.selectbox("Age Category", ["Child", "Young", "Adult", "Senior"], key="age")
# age_map = {"Child": 0, "Young": 1, "Adult": 2, "Senior": 3}
# Age_cat = age_map[Age_cat]



# Fare_cat = st.selectbox("Fare Category", ["Low", "Medium", "High", "Very High"], key="fare")
# fare_map = {"Low": 0, "Medium": 1, "High": 2, "Very High": 3}
# Fare_cat = fare_map[Fare_cat]

# Family = st.selectbox("Traveling with Family?", ["No", "Yes"], key="family")
# Family = 1 if Family == "Yes" else 0

input_df = pd.DataFrame({
    
    'Pclass': [Pclass],
    
    'Sex': [Sex],
    
    'Embarked': [Embarked],
    
    'Age Category': [Age_cat],
    
    'Fare Category': [Fare_cat],
    
    'Family': [Family]
})

input_df = input_df.reindex(columns = train_cols, fill_value = 0)



st.subheader(" 📊 Dataset Insghts")

col1,col2,col3 = st.columns(3)

with col1 :
    st.metric(" Total Passeneger ", len(data))
    st.bar_chart(data['Pclass'].value_counts())


with col2 :
    male_count = int((data['Sex']==1).sum())
    female_count = int((data['Sex']==0).sum())
    
    m1 ,m2 =st.columns(2)
    
    
    with m1:
        st.metric("Female ", female_count)
        
        
    with m2:
        st.metric("Male ", male_count)
        
    st.bar_chart(data['Sex'].value_counts())
    

with col3 :
    st.metric(" Unique Embarked ", data['Embarked'].nunique())
    st.bar_chart(data['Embarked'].value_counts())


if st.button("Predict"):
    
    result = model.predict(input_df)

    if result[0] == 1:
        
        st.success("Survived ✅")
    
    else:
        
        st.error("Did Not Survive ❌")

        
        
st.divider()


st.subheader("Prediction Panel") 


col_pred , col_prob = st.columns(2)


with col_pred:
    if st.button("Predict"):
        result = model.predict(input_df)
        prob = model.predict_proba(input_df)
        
        if result[0] == 1:
            st.success(" Passenger Survived ✅")
        else:
            st.error("Passenger Did Not Survive ❌")
        
        st.session_state['prob'] = prob
    
    
    
    
    
with col_prob:
    if 'prob' in st.session_state:
        st.metric("Survival Probability ", f"{round(st.session_state['prob'][0][1]*100,2)}%")




if st.button("Reset "):
    st.session_state.clear()
    st.rerun()



st.divider()


st.subheader(" Input Summary ")

st.write(input_df)



prob = model.predict_proba(input_df)

st.write("Survival Probability:", prob[0][1])

st.subheader("Input Data")

st.write(input_df)




st.divider()

col1, col2 = st.columns(2)

with col1:
    Pclass = st.selectbox("Passenger Class", [1, 2, 3])
    Sex = st.selectbox("Sex", ["Male", "Female"])

with col2:
    Embarked = st.selectbox("Embarked", ["Cherbourg", "Queenstown", "Southampton"])
    Family = st.selectbox("Family", ["No", "Yes"])
 