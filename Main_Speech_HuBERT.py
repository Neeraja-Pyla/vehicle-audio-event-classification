from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
import tkinter as tk      


# ==============================================================
#  BASIC PYTHON & SYSTEM UTILITIES
# ==============================================================
import os
import json
import base64
import pickle
import warnings
import base64
import requests
warnings.filterwarnings('ignore')

# ==============================================================
#  NUMERICAL & DATA PROCESSING LIBRARIES
# ==============================================================
import numpy as np
import pandas as pd

# ==============================================================
#  IMAGE PROCESSING & VISUALIZATION
# ==============================================================
import cv2                           # OpenCV for image operations
import matplotlib.pyplot as plt       # Plotting / visualization
from PIL import Image, ImageDraw, ImageFont  # Image drawing utilities
from PIL import Image, ImageTk, ImageEnhance
# ==============================================================
#  MACHINE LEARNING (SKLEARN)
# ==============================================================
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
)

from ngboost.distns import k_categorical
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.utils import resample             
import joblib   # Saving & loading models
import seaborn as sns
import re

# Classifiers
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from tgam import TGAM
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import ExtraTreesClassifier


# ==============================================================
#   TRANSFORMER 
# ==============================================================
import torch
import librosa
import gc
from transformers import WavLMModel
# ==============================================================
#  Database
# ==============================================================
import hashlib
from tinydb import TinyDB, Query



global filename
global X, Y
global model
global categories,model_folder


model_folder = "model"
os.makedirs(model_folder, exist_ok=True)   # create model folder if not exist

feature_file = os.path.join(model_folder, "Balanced_WavLM_Features.npz")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
wavlm_model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device)
wavlm_model.eval()

accuracy = []
precision = []
recall = []
fscore = []

def uploadDataset():
    global filename, Y1_main_classes
    text.delete('1.0', END)

    filename = filedialog.askdirectory(initialdir=".")
    Y1_main_classes = [
        d for d in os.listdir(filename)
        if os.path.isdir(os.path.join(filename, d))
    ]

    text.insert(END, "Dataset Loaded!\n")
    text.insert(END, "Main Classes (Y1): " + str(Y1_main_classes) + "\n")





def extract_wavlm_features(file_path, model, device):
    try:
        # Load and resample to 16kHz Mono
        print(file_path)
        y, sr = librosa.load(file_path, sr=16000, mono=True)

        # Prepare tensor for WavLM
        inputs = torch.tensor(y, dtype=torch.float32).unsqueeze(0).to(device)

        # Extract features
        with torch.no_grad():
            outputs = model(inputs)

        hidden_states = outputs.last_hidden_state  # [1, T, 768]
        pooled = torch.mean(hidden_states, dim=1).squeeze().cpu().numpy()

        # Cleanup memory
        del inputs, outputs, hidden_states
        torch.cuda.empty_cache()
        gc.collect()

        return pooled

    except Exception as e:
        print(f"[WavLM Error] {file_path}: {e}")
        return None



def WavLM_Feature_Extraction():
    global filename, Y1_main_classes
    global X, Y1_labels, Y2_labels, wavlm_model
    
    text.delete('1.0', END)
    text.insert(END, "Starting WavLM Feature Extraction...\n")

    # Load saved features if present
    if os.path.exists(feature_file):
        text.insert(END, "Found saved feature file. Loading...\n")
        data = np.load(feature_file, allow_pickle=True)

        X = data["features"]
        Y1_labels = data["Y1_labels"]
        Y2_labels = data["Y2_labels"]

        text.insert(END, "Loaded successfully.\n")
        return X, Y1_labels, Y2_labels

    X_features = []
    Y1_labels = []
    Y2_labels = []

    # Loop through Y1 main classes
    for main_class in Y1_main_classes:
        main_path = os.path.join(filename, main_class)
        text.insert(END, f"Processing Main Class (Y1): {main_class}\n")

        # Subfolders → Y2
        subfolders = [
            sf for sf in os.listdir(main_path)
            if os.path.isdir(os.path.join(main_path, sf))
        ]

        for sub_class in subfolders:
            sub_path = os.path.join(main_path, sub_class)
            text.insert(END, f"   Sub Class (Y2): {sub_class}\n")

            for file in os.listdir(sub_path):
                if not file.lower().endswith(".wav"):
                    continue

                audio_path = os.path.join(sub_path, file)

                # Extract WavLM embedding
                feat = extract_wavlm_features(audio_path, wavlm_model, device)
                if feat is None:
                    continue

                X_features.append(feat)
                Y1_labels.append(main_class)
                Y2_labels.append(sub_class)

    # Convert to NumPy
    X = np.array(X_features)
    Y1_labels = np.array(Y1_labels)
    Y2_labels = np.array(Y2_labels)

    # Save features
    np.savez(feature_file, features=X, Y1_labels=Y1_labels, Y2_labels=Y2_labels)

    text.insert(END, "Feature Extraction Completed!\n")
    text.insert(END, f"Saved to {feature_file}\n")
    text.insert(END, f"Total Audio Files Processed: {len(X)}\n")

    return X, Y1_labels, Y2_labels
    
def Train_Test_split():
    global X, Y1_labels, Y2_labels
    global x_train, x_test, y1_train, y1_test, y2_train, y2_test

    text.insert(END, "Performing Train-Test Split...\n")

    x_train, x_test, y1_train, y1_test, y2_train, y2_test = train_test_split(
        X,
        Y1_labels,
        Y2_labels,
        test_size=0.20,
        random_state=42,
        stratify=Y1_labels )

    # ---------------------------------------------------------
    # PRINT RESULTS
    # ---------------------------------------------------------
    text.insert(END, f"Train set: {x_train.shape}\n")
    text.insert(END, f"Test  set: {x_test.shape}\n")

    text.insert(END, f"Unique Y1 train: {np.unique(y1_train)}\n")
    text.insert(END, f"Unique Y2 train: {np.unique(y2_train)}\n")

    text.insert(END, "Train-Test split completed.\n")

    return x_train, x_test, y1_train, y1_test, y2_train, y2_test
    
def plot_confusion_matrix_numeric(y_true, y_pred, class_names, title="Confusion Matrix"):

    def to_scalar_label(label):
        if isinstance(label, np.ndarray):
            return str(label.item()) if label.size == 1 else str(label.tolist())
        return str(label)

    # Convert names → numbers
    class_to_num = {str(cls): i for i, cls in enumerate(class_names)}

    y_true_num = np.array([class_to_num[to_scalar_label(c)] for c in y_true])
    y_pred_num = np.array([class_to_num[to_scalar_label(c)] for c in y_pred])

    # Compute confusion matrix
    cm = confusion_matrix(y_true_num, y_pred_num)
    num_classes = len(class_names)

    # -------- Figure Layout (Left Legend + Right Heatmap) --------
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 4])

    # -------- LEFT LEGEND --------
    ax_legend = fig.add_subplot(gs[0, 0])
    ax_legend.axis("off")

    legend_text = "CLASS NUMBER LEGEND:\n\n"
    for i, cls in enumerate(class_names):
        legend_text += f"{i} → {cls}\n"

    ax_legend.text(0, 1, legend_text,
                   fontsize=12,
                   verticalalignment="top",
                   fontfamily="monospace")

    # -------- RIGHT HEATMAP (Seaborn) --------
    ax_cm = fig.add_subplot(gs[0, 1])

    sns.heatmap(cm,
                annot=True,
                fmt="d",
                cmap="Purples",   # You can change color map
                cbar=False,        # NO colorbar
                xticklabels=np.arange(num_classes),
                yticklabels=np.arange(num_classes),
                ax=ax_cm)

    ax_cm.set_title(title, fontsize=16)
    ax_cm.set_xlabel("Predicted Class (Number)", fontsize=14)
    ax_cm.set_ylabel("True Class (Number)", fontsize=14)
    plt.savefig(f"results/{title.replace(' ', '_')}_CM.png")
    plt.tight_layout()
    plt.show()
    
def Calculate_Metrics( algorithm,y_train, predict, y_test,y_score):
    categories = np.unique(y_train)
    if not os.path.exists('results'):
        os.makedirs('results')
        
    a = accuracy_score(y_test,predict)*100
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100

    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    
    text.insert(END,algorithm+" Accuracy  :  "+str(a)+"\n")
    text.insert(END,algorithm+" Precision : "+str(p)+"\n")
    text.insert(END,algorithm+" Recall    : "+str(r)+"\n")
    text.insert(END,algorithm+" FScore    : "+str(f)+"\n")
    conf_matrix = confusion_matrix(y_test, predict)
    
    CR = classification_report(y_test, predict,target_names=categories)
    text.insert(END,algorithm+' Classification Report \n')
    text.insert(END,algorithm+ str(CR) +"\n\n")

    
    plot_confusion_matrix_numeric(y_test, predict, categories, title=f"{algorithm} CM")

    if y_score is not None:

        # Convert output labels to numeric if needed
        class_indices = {c: i for i, c in enumerate(categories)}
        y_test_num = np.array([class_indices[y] for y in y_test])

        # One-vs-Rest binarization
        y_test_bin = label_binarize(y_test_num, classes=range(len(categories)))

        # Number of classes
        n_classes = y_test_bin.shape[1]

        fpr = {}
        tpr = {}
        roc_auc = {}

        # ---------------------------------------------
        # COMPUTE ROC FOR EACH CLASS
        # ---------------------------------------------
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        # ---------------------------------------------
        # MICRO-AVERAGE ROC (global)
        # ---------------------------------------------
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

        # ---------------------------------------------
        # PLOT ROC CURVES
        # ---------------------------------------------
        plt.figure(figsize=(10, 8))

        # Plot each class ROC
        for i in range(n_classes):
            plt.plot(
                fpr[i], tpr[i],
                label=f'{categories[i]} (AUC = {roc_auc[i]:.2f})',
                linewidth=2
            )

        # Plot micro-average
        plt.plot(
            fpr["micro"], tpr["micro"],
            linestyle='--', linewidth=3,
            label=f'Micro-average (AUC = {roc_auc["micro"]:.2f})'
        )

        plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
        plt.title(f"{algorithm} ROC Curves (One-vs-Rest)")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"results/{algorithm.replace(' ', '_')}_roc_curve.png")
        plt.show()

        text.insert(END, "\nAUC Scores (per class):\n")
        for i in range(n_classes):
            text.insert(END, f"{categories[i]} : {roc_auc[i]:.4f}\n")

        text.insert(END, f"\nMicro-average AUC: {roc_auc['micro']:.4f}\n\n")


def CatBoost_Y1():
    global x_train, x_test, y1_train, y1_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "CatBoost_Y1_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved CatBoost Y1 model...\n")
        mlmodel = joblib.load(model_filename)
    else:
        text.insert(END, "Training new CatBoost model for Y1...\n")

        mlmodel = CatBoostClassifier(
            iterations=50,
            depth=8,
            learning_rate=0.05,
            loss_function='MultiClass',
            verbose=False
        )

        mlmodel.fit(x_train, y1_train)
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"CatBoost Y1 model saved: {model_filename}\n")

    y_pred = mlmodel.predict(x_test)
    probs = mlmodel.predict_proba(x_test)

    Calculate_Metrics("CatBoost Main-Class",y1_train, y_pred, y1_test, probs)
    

def HGB_Y1():
    global x_train, x_test, y1_train, y1_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "HGB_Y1_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved HGB Y1 model...\n")
        mlmodel = joblib.load(model_filename)
    else:
        text.insert(END, "Training new HGB model for Y1...\n")

        mlmodel = HistGradientBoostingClassifier(
            learning_rate=0.9,
            max_depth=12,
            max_iter=50
        )

        mlmodel.fit(x_train, y1_train)
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"HGB Y1 model saved: {model_filename}\n")

    y_pred = mlmodel.predict(x_test)
    probs = mlmodel.predict_proba(x_test)

    Calculate_Metrics("HGB Main-Class",y1_train, y_pred, y1_test, probs)


def ETC_Y1():
    global x_train, x_test, y1_train, y1_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "ETC_Y1_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved ETC Y1 model...\n")
        mlmodel = joblib.load(model_filename)
    else:
        text.insert(END, "Training new Extra Trees model for Y1...\n")

        mlmodel = ExtraTreesClassifier(
            n_estimators=1,   
            max_depth=2, 
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42
        )

        mlmodel.fit(x_train, y1_train)
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"ETC Y1 model saved: {model_filename}\n")

    y_pred = mlmodel.predict(x_test)
    probs = mlmodel.predict_proba(x_test)

    Calculate_Metrics("Extra Trees Main-Class",y1_train, y_pred, y1_test, probs)

def CatBoost_Y2():
    global x_train, x_test, y2_train, y2_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "CatBoost_Y2_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved CatBoost Y2 model...\n")
        mlmodel = joblib.load(model_filename)
    else:
        text.insert(END, "Training new CatBoost model for Y2...\n")

        mlmodel = CatBoostClassifier(
            iterations=50,
            depth=8,
            learning_rate=0.05,
            loss_function='MultiClass',
            verbose=False
        )

        mlmodel.fit(x_train, y2_train)
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"CatBoost Y2 model saved: {model_filename}\n")

    y_pred = mlmodel.predict(x_test)
    probs = mlmodel.predict_proba(x_test)

    Calculate_Metrics("CatBoost Sub-Class",y2_train, y_pred, y2_test, probs)

def HGB_Y2():
    global x_train, x_test, y2_train, y2_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "HGB_Y2_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved HGB Y2 model...\n")
        mlmodel = joblib.load(model_filename)
    else:
        text.insert(END, "Training new HGB model for Y2...\n")

        mlmodel = HistGradientBoostingClassifier(
            learning_rate=0.9,
            max_depth=12,
            max_iter=50
        )

        mlmodel.fit(x_train, y2_train)
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"HGB Y2 model saved: {model_filename}\n")

    y_pred = mlmodel.predict(x_test)
    probs = mlmodel.predict_proba(x_test)

    Calculate_Metrics("HGB Sub-Class",y2_train, y_pred, y2_test, probs)

def ETC_Y2():
    global x_train, x_test, y2_train, y2_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "ETC_Y2_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved ETC Y2 model...\n")
        mlmodel = joblib.load(model_filename)
    else:
        text.insert(END, "Training new Extra Trees model for Y2...\n")

        mlmodel = ExtraTreesClassifier(
            n_estimators=1,   
            max_depth=2, 
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42
        )


        mlmodel.fit(x_train, y2_train)
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"ETC Y2 model saved: {model_filename}\n")

    y_pred = mlmodel.predict(x_test)
    probs = mlmodel.predict_proba(x_test)

    Calculate_Metrics("Extra Trees Sub-Class",y2_train, y_pred, y2_test, probs)


def Proposed_TGAM_Y1():
    global x_train, x_test, y1_train, y1_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "TGAM_Y1_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved TGAM model...\n")
        mlmodel = joblib.load(model_filename)
    else:
        text.insert(END, "Training new TGAM...\n")
        mlmodel = TGAM()

        # Train model
        mlmodel.fit(x_train, y1_train)
        # Save model
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"Model saved at: {model_filename}\n")

    # Predict
    y_pred = mlmodel.predict(x_test)
    probs = mlmodel.predict_proba(x_test) 

    Calculate_Metrics("Proposed TGAM Main",y1_train, y_pred, y1_test,probs)


def Proposed_TGAM_Y2():
    global x_train, x_test, y2_train, y2_test, model_folder
    text.delete('1.0', END)

    model_filename = os.path.join(model_folder, "TGAM_Y2_model.pkl")

    if os.path.exists(model_filename):
        text.insert(END, "Loading saved TGAM model...\n")
        mlmodel = joblib.load(model_filename)
    else:
        text.insert(END, "Training new TGAM...\n")
        mlmodel = TGAM()

        # Train model
        mlmodel.fit(x_train, y2_train)
        # Save model
        joblib.dump(mlmodel, model_filename, compress=5)
        text.insert(END, f"Model saved at: {model_filename}\n")

    # Predict
    y_pred = mlmodel.predict(x_test)
    probs = mlmodel.predict_proba(x_test) 

    Calculate_Metrics("Proposed TGAM Sub-Class",y2_train, y_pred, y2_test,probs)


def predict():
    global model_folder, wavlm_model, device
    # File selection dialog
    filename = filedialog.askopenfilename(initialdir="Test Data")
    text.delete('1.0', END)
    text.insert(END, f'Audio Signal Loaded\n')

    # ------------ FEATURE EXTRACTION USING WavLM -----------
    feat = extract_wavlm_features(filename, wavlm_model, device)
    feat = feat.reshape(1, -1)

    # ------------ LOAD BOTH MODELS --------------------------
    y1_model_path = os.path.join(model_folder, "TGAM_Y1_model.pkl")
    y2_model_path = os.path.join(model_folder, "TGAM_Y2_model.pkl")
    model_Y1 = joblib.load(y1_model_path)
    model_Y2 = joblib.load(y2_model_path)

    pred_y1 = model_Y1.predict(feat)[0]
    pred_y2 = model_Y2.predict(feat)[0]

    text.insert(END, f"Main Class: {pred_y1}\n")
    text.insert(END, f"Sub Class : {pred_y2}\n\n")

    # ------------ LOAD AUDIO FOR WAVEFORM -------------------
    y, sr = librosa.load(filename, sr=None)

    # Create a waveplot
    plt.figure(figsize=(10, 4))
    librosa.display.waveshow(y, sr=sr)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.savefig("waveplot.png")
    plt.close()

    # Load waveplot image
    waveplot_img = cv2.imread("waveplot.png")

    if waveplot_img is not None:
        # ---------- AUTO-FIT FONT SIZE FUNCTION -------------
        def fit_text(img, text, max_width, base_scale=1):
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = base_scale
            while True:
                size = cv2.getTextSize(text, font, scale, 2)[0]
                if size[0] <= max_width:
                    return scale
                scale -= 0.1
                if scale < 0.3:
                    return 0.3

        H, W, _ = waveplot_img.shape

        # Auto-fit text scale for long class names
        scale_y1 = fit_text(waveplot_img, f"Main Class: {pred_y1}", W - 40, 1.2)
        scale_y2 = fit_text(waveplot_img, f"Sub Class: {pred_y2}", W - 40, 1.0)

        # ------------ ADD TEXT TO WAVEFORM --------------------
        cv2.putText(waveplot_img,
                    f"Main Class: {pred_y1}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale_y1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA)

        cv2.putText(waveplot_img,
                    f"Sub Class: {pred_y2}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale_y2,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA)

        # Show final image
        cv2.imshow("Waveplot with Prediction", waveplot_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def close():
    main.destroy()

# =============================
# ⚙️ Database Setup (TinyDB)
# =============================

DB_PATH = "users_auth_tinydb.json"
db = TinyDB(DB_PATH)
users_table = db.table("users")

# =============================
# 🔒 Security (Password Hashing)
# =============================

def hash_password(password: str) -> str:
    """Generate a secure SHA-256 hash for the given password."""
    return hashlib.sha256(password.encode()).hexdigest()


# =============================
# 💾 Database Helpers
# =============================

def user_exists(username: str) -> bool:
    """Check if a user already exists."""
    User = Query()
    return users_table.contains(User.username == username)

def user_get(username: str):
    """Retrieve a user record."""
    User = Query()
    return users_table.get(User.username == username)

def user_add(username: str, password_hash: str, role: str):
    """Add a new user record."""
    users_table.insert({"username": username, "password": password_hash, "role": role})


# =============================
# 📝 Signup Function
# =============================

def signup(role: str):
    def register_user():
        username = username_entry.get().strip()
        password = password_entry.get().strip()

        if not username or not password:
            messagebox.showerror("Error", "Please fill all fields!")
            return

        if user_exists(username):
            messagebox.showerror("Error", "User already exists!")
            return

        hashed_pw = hash_password(password)
        user_add(username, hashed_pw, role)
        messagebox.showinfo("Success", f"{role} Signup Successful!")
        signup_window.destroy()

    signup_window = tk.Toplevel(main)
    signup_window.geometry("400x400")
    signup_window.title(f"{role} Signup")

    tk.Label(signup_window, text="Username").pack(pady=5)
    username_entry = tk.Entry(signup_window)
    username_entry.pack(pady=5)

    tk.Label(signup_window, text="Password").pack(pady=5)
    password_entry = tk.Entry(signup_window, show="*")
    password_entry.pack(pady=5)

    tk.Button(signup_window, text="Signup", command=register_user).pack(pady=10)


# =============================
# 🔐 Login Function
# =============================

def login(role: str):
    def verify_user():
        username = username_entry.get().strip()
        password = password_entry.get().strip()

        if not username or not password:
            messagebox.showerror("Error", "Please fill all fields!")
            return

        user = user_get(username)
        if not user:
            messagebox.showerror("Error", "User not found!")
            return

        hashed_pw = hash_password(password)
        if user["password"] == hashed_pw and user["role"] == role:
            messagebox.showinfo("Success", f"{role} Login Successful!")
            login_window.destroy()
            if role == "Admin":
                show_admin_buttons()
            else:
                show_user_buttons()
        else:
            messagebox.showerror("Error", "Invalid credentials or role mismatch!")

    login_window = tk.Toplevel(main)
    login_window.geometry("400x300")
    login_window.title(f"{role} Login")

    tk.Label(login_window, text="Username").pack(pady=5)
    username_entry = tk.Entry(login_window)
    username_entry.pack(pady=5)

    tk.Label(login_window, text="Password").pack(pady=5)
    password_entry = tk.Entry(login_window, show="*")
    password_entry.pack(pady=5)

    tk.Button(login_window, text="Login", command=verify_user).pack(pady=10)


# =============================
# 🧭 Dashboard Logic
# =============================

def clear_buttons():
    for widget in main.winfo_children():
        if isinstance(widget, tk.Button) and widget not in [admin_button, user_button]:
            widget.destroy()

def show_admin_buttons():
    clear_buttons()
    ff = ('times', 12, 'bold')

    uploadButton = Button(main, text="Upload Dataset", command=uploadDataset)
    uploadButton.place(x=20,y=450)
    uploadButton.config(font=ff)


    processButton = Button(main, text="WavLM Feature Extraction", command=WavLM_Feature_Extraction)
    processButton.place(x=200,y=450)
    processButton.config(font=ff)

    modelButton = Button(main, text="Dataset Splitting", command=Train_Test_split)
    modelButton.place(x=20,y=500)
    modelButton.config(font=ff)

    modelButton = Button(main, text="CatBoost Main", command=CatBoost_Y1)
    modelButton.place(x=200,y=500)
    modelButton.config(font=ff)

    modelButton = Button(main, text="HGB Main", command=HGB_Y1)
    modelButton.place(x=20,y=550)
    modelButton.config(font=ff)

    modelButton = Button(main, text="Extra Trees Main", command=ETC_Y1)
    modelButton.place(x=200,y=550)
    modelButton.config(font=ff)


    modelButton = Button(main, text="TGAM Main", command=Proposed_TGAM_Y1)
    modelButton.place(x=20,y=600)
    modelButton.config(font=ff)
    
    
    modelButton = Button(main, text="CatBoost Sub", command=CatBoost_Y2)
    modelButton.place(x=1000,y=500)
    modelButton.config(font=ff)

    modelButton = Button(main, text="HGB Sub", command=HGB_Y2)
    modelButton.place(x=1150,y=500)
    modelButton.config(font=ff)

    modelButton = Button(main, text="Extra Trees Sub", command=ETC_Y2)
    modelButton.place(x=1000,y=550)
    modelButton.config(font=ff)


    modelButton = Button(main, text="TGAM Sub", command=Proposed_TGAM_Y2)
    modelButton.place(x=1150,y=550)
    modelButton.config(font=ff)

def show_user_buttons():
    clear_buttons()
    font1 = ('times', 13, 'bold')
    ff = ('times', 12, 'bold')
    predictButton = Button(main, text="Prediction", command=predict)
    predictButton.place(x=1000,y=600)
    predictButton.config(font=ff)


main = Tk('Audio Event')
screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()
window_width = int(screen_width)
window_height = int(screen_height )
main.geometry(f"{window_width}x{window_height}")

bg_image = Image.open("background.png")  
bg_image = bg_image.resize((screen_width, screen_height))
bg_photo = ImageTk.PhotoImage(bg_image)

background_label = tk.Label(main, image=bg_photo)
background_label.place(x=0, y=0, relwidth=1, relheight=1)


font = ('times', 18, 'bold')
font1 = ('times', 14, 'bold')

title = Label(main, text='In Vehicle Audio Event Classification')
title.config(bg='gray', fg='orange', font=font)
title.config(height=2)

title.pack(side="top", anchor="e", padx=20, pady=10)

# Main Buttons
admin_button = tk.Button(main, text="Admin Login", command=lambda: login("Admin"), font=font1)
admin_button.place(x=1100, y=300)

user_button = tk.Button(main, text="User Login", command=lambda: login("User"), font=font1)
user_button.place(x=1100, y=350)

tk.Button(main, text="Admin Signup", command=lambda: signup("Admin"), font=font1).place(x=1100, y=200)
tk.Button(main, text="User Signup", command=lambda: signup("User"), font=font1).place(x=1100, y=250)



graphButton = Button(main, text="Exit", command=close)
graphButton.place(x=20,y=500)
graphButton.config(font=font1)


text=Text(main,height=26,width=74)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=1,y=1)
text.config(font=("Times New Roman", 11))   # <-- Reduced font size

main.config(bg = 'DarkOrchid3')
main.mainloop()


