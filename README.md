🔍 Deepfake Detection Platform

An AI-powered Deepfake Detection Platform built with Python, Streamlit, OpenCV, HOG feature extraction, SVM, Random Forest, and XGBoost.
The application analyzes images and videos to identify potentially manipulated or AI-generated media and provides prediction confidence, visual heatmap analysis, and downloadable PDF reports.

🚀 Features

🔐 User Authentication
•	User signup and login
•	Passwords stored using SHA-256 hashing
•	JSON-based user storage

🖼️ Image Deepfake Detection
•	Upload JPG, JPEG, or PNG images
•	HOG-based feature extraction
•	SVM + Random Forest ensemble prediction
•	Confidence score
•	Forgery heatmap visualization
•	PDF detection report generation

🎥 Video Deepfake Detection
•	Upload MP4, AVI, or MOV videos
•	Frame sampling for efficient analysis
•	HOG feature extraction from video frames
•	XGBoost-based classification
•	Frame-level probability visualization
•	Overall prediction and confidence score

📄 PDF Reports
Generated reports include:
•	Uploaded image
•	Prediction
•	Model used
•	Confidence score
•	Detection timestamp

🧠 Machine Learning Approach
Image Detection
Images are converted to grayscale, resized to 128 × 128, transformed into HOG features, and classified using SVM and Random Forest.
Video Detection
Video frames are sampled, converted to grayscale, resized to 128 × 128, converted into HOG features, and classified using XGBoost. Frame probabilities are averaged to produce the final video confidence score.

🛠️ Technology Stack
Technology	Purpose
Python	Core programming language
Streamlit	Web application and UI
OpenCV	Image/video processing
scikit-image	HOG feature extraction
scikit-learn	SVM and Random Forest
XGBoost	Video classification
NumPy	Numerical processing
Joblib	Model serialization
FPDF	PDF report generation
JSON	User and detection-history storage

▶️ Run the Application
pip install -r requirements.txt
streamlit run app.py
The application will normally be available at:
http://localhost:8501

🧪 Train the Models
Image Models
python train_model.py
Generates:
models/svm_model.pkl
models/rf_model.pkl
Video Features
python feature_extraction.py
Generates:
X_video.npy
y_video.npy
Video Model
python train_video_model.py
Generates:
video_models/xgb_video.pkl

⚠️ Limitations
Deepfake detection is a challenging computer-vision problem. Results should not be treated as absolute proof that media is authentic or manipulated.
Performance depends heavily on the quality and diversity of the training dataset, and the current system uses lightweight HOG-based machine-learning approaches rather than modern deep-learning architectures.

🔮 Future Enhancements
•	CNN-based deepfake detection
•	EfficientNet / Xception
•	Vision Transformers
•	Face detection and face-region analysis
•	Temporal video modeling
•	Grad-CAM explainability
•	Real-time webcam detection
•	Database-based detection history
•	Admin dashboard
•	REST API
•	Audio deepfake detection
•	Multimodal audio-video detection

👨‍💻 Author
Nivedhya Krishna
Software Developer | AI/ML Enthusiast

📄 License
This project is intended for educational and research purposes. Add an appropriate open-source license if you plan to distribute the project publicly.
:::

