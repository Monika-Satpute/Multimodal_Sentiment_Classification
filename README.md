# Multimodal Sentiment Classification using Deep Learning and Attention Mechanism  

## 📖 Overview  
This project focuses on **multimodal sentiment analysis**, where both **text reviews** and **images** are combined to predict customer sentiment (Positive, Neutral, Negative).  
Unlike traditional sentiment analysis (only text or only images), this system uses **deep learning models** to fuse information from both modalities, providing **higher accuracy** and a more realistic understanding of user opinions.  

- **Dataset:** Yelp Reviews Dataset (Text + Images)  
- **Conference Paper:** Presented at the *9th IEEE International Conference on Computing, Communication, Control and Automation (ICCUBEA)*.  

---

## 🏗️ System Architecture  
- **Text Branch:** LSTM (Long Short-Term Memory) network for text sequence embedding.  
- **Image Branch:** EfficientNet for image feature extraction.  
- **Fusion:** Attention mechanism to combine text + image embeddings.  
- **Output:** Softmax classifier predicting sentiment → {Positive, Neutral, Negative}.  

---

## ⚙️ Tools & Technologies  
- **Programming Language:** Python  
- **Deep Learning Framework:** TensorFlow / Keras  
- **Libraries Used:**  
  - Pandas, NumPy → Data preprocessing  
  - Matplotlib → Visualization  
  - Scikit-learn → Train/Test split, metrics, label encoding  
  - OpenCV → Image processing  
- **Environment:** Google Colab (GPU enabled)  

---

## 🚀 How to Run  

### 1️⃣ Clone Repository
```bash
git clone https://github.com/your-username/multimodal-sentiment-classification.git
cd multimodal-sentiment-classification
