import streamlit as st
import numpy as np
import joblib
import requests
from tensorflow.keras.models import load_model
from PIL import Image
from tensorflow.keras.preprocessing import image
import google.generativeai as genai

genai.configure(api_key="AIzaSyAxDkMEYnHKywuGsn1ufw_H7qn6uzQt-Z0")

model = genai.GenerativeModel(model_name="gemini-2.0-flash")
chat = model.start_chat(history=[])

ml = load_model(r"C:\Users\Dell\Desktop\demo-covid\Data\covid_pnew_model.h5")

classs =["Covid19", "Normal", "Pneumonia"]
st.title("🧑‍⚕⚕pneumonia/Covid Diagnosis System🫀🩺")

upl=st.file_uploader("Upload the image",type=["png","jpg","jpeg"])

if upl:
    img=Image.open(upl).convert("RGB")
    img=img.resize((224,224))
    st.image(img,use_column_width=True)
    img=image.img_to_array(img)
    imgg=np.expand_dims(img,axis=0)/255.0

    prd=ml.predict(imgg)
    res=np.argmax(prd)
    clss=classs[res]
    st.write(clss)

    if(clss=="Normal"):
        st.success("You are healthy ")
    else:
        st.subheader("⚕Diagnosis🩺🏥")
        Age=st.slider("Age",0,80)
        Gn=st.selectbox("Gender",["Male","Female"])
        fv=st.selectbox("Fever (Yes/No)",["Yes","No"])
        cf=st.selectbox("Cough (Yes/No)",["Yes","No"])
        ft=st.selectbox("Fatigue (Yes/No)",["Yes","No"])
        brt=st.selectbox("Breathlessness (Yes/No)",["Yes","No"])
        cm=st.selectbox("Comorbidity (Yes/No)",["Yes","No"])
        stt=st.selectbox("Stage",["mild","moderate","severe"])
        tp=st.selectbox("Type",["viral","bacteria"])
        ts = st.slider("Tumor_size", min_value=0, max_value=5, step=1)


        gn_num=1 if Gn=="Male" else 0
        fv_num=1 if fv=="Yes" else 0
        cf_num=1 if cf=="Yes" else 0
        ft_num=1 if ft=="Yes" else 0
        brt_num=1 if brt=="Yes" else 0
        cm_num=1 if cm=="Yes" else 0
        stt_num=0 if stt=="mild" else 1 if stt=="moderate" else 2
        tp_num=0 if tp=="Viral" else 1
        
        data_inp={
            "Age":Age,
            "Gender":gn_num,
            "Fever":fv_num,
            "Cough":cf_num,
            "Fatigue":ft_num,
            "Breathlessness":brt_num,
            "Comorbidity":cm_num,
            "Stage":stt_num,
            "Type":tp_num,
            "Tumor_Size":ts    
        }

        if (st.button("Predict")):
            res=requests.post("http://127.0.0.1:8000/predict",json=data_inp)
            response=res.json()
            if "Prediction" in response:

                if float(response["Prediction"]) > 0.5:
                    prompt="Suggest a life style habit to overcome pneumonia or covid"
                res=chat.send_message(prompt)
                st.markdown("Suggestions")
                st.markdown(res.text)

        else:
                st.write("No prediction found.")