AI Study Buddy: Real-Time Engagement Monitor
An intelligent, real-time desktop assistant designed to track student engagement and provide context-aware academic interventions.

Overview
Remote learning often leads to screen fatigue and loss of focus. This project solves that by using a dual-engine AI architecture to monitor micro-expressions locally, triggering a Large Language Model (LLM) to step in and offer gamified or simplified explanations when a student looks confused, frustrated, or bored.

Tech Stack & Architecture
Computer Vision Edge Pipeline: Uses OpenCV for real-time spatial face detection.

Deep Learning Classifier: A custom-trained ResNet-50 Convolutional Neural Network (built with TensorFlow/Keras) to classify 6 cognitive states: Focused, Drowsy, Looking Away, Bored, Confused, Frustrated.

LLM Integration: Connects to the Google Gemini 2.5 Flash API to dynamically generate 3-bullet summaries or gamified re-engagement prompts.

Desktop UI: Built a modern, dark-mode overlay using CustomTkinter and pygame for audio alerts.

Installation & Usage
Clone the repository
git clone https://github.com/17adarshdash-commits/nus-study-buddy.git
cd nus-study-buddy

Install dependencies
pip install -r requirements.txt

Configure Environment Variables
Create a .env file in the root directory and add your Gemini API key:
GEMINI_API_KEY="your_api_key_here"

Download Model Weights
(Note: The ResNet-50 weights exceed GitHub's file size limits and are hosted externally).

Download the weights here: https://drive.google.com/file/d/1qQuwAygjCHg4OhvvIUjS7PumkPXWEUza/view?usp=sharing

Extract the downloaded .zip file and place the study_buddy_resnet_final.keras file directly in this project's root folder.

Run the Application
python main.py