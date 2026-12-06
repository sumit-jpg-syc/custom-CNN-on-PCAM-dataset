from image_classification import tumordetection
import torch 
from PIL import Image 
import streamlit as st
from torchvision import transforms
import time
top_placeholder=st.empty()
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_1=tumordetection(3,1).to(device)
model_1.load_state_dict(torch.load("tumour.pth",map_location=device))
transform=transforms.Compose([transforms.Resize((96,96)),transforms.ToTensor()])
with top_placeholder.container():
 st.write("""MODEL TO CHECK FOR THE PROBABILITY OF HAVING BREAST CANCER""")
 uploaded_file=st.file_uploader("UPLOAD THE IMAGE" , type=["jpg" , "jpeg" , "pmg"])
if uploaded_file is not None:
 top_placeholder.empty()
 image=Image.open(uploaded_file).convert("RGB")
 st.image(image,caption="uploaded image")
 image=transform(image)
 image=image.to(device)
 image=image.unsqueeze(0)
 y_prob=model_1(image).to(device).squeeze()
 if y_prob<=.4:
   st.write("""HIGHLY UNLICKELY""")
 elif y_prob>=.4 and y_prob<=.7:
   st.write("""COULD BE CANCER SHOULD GET CHECKED""")
 else:
   st.write("""DEFINETLY SHOULD BE CHECKED""")
 st.write(f"""THE PROBABILITY OF HAVING CANCER: {y_prob:.2f}""")