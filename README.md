# Machine Learning Model Deployment with Streamlit: Diabetes Prediction

## Project Overview
This project demonstrates the complete machine learning pipeline, from data analysis and model training to deployment as an interactive web application. The goal is to predict the likelihood of diabetes in a patient based on several health metrics using a pre-trained model.

The unique feature of this application is its **interactive "What-if" analysis section**, which allows users to see how changing a single health metric can impact the model's prediction in real-time. This provides a more engaging and educational experience than a static prediction tool.

## Project Structure
- `app.py`: The main Streamlit application file.
- `requirements.txt`: Lists all the Python libraries required to run the application.
- `model.pkl`: The trained machine learning model (Random Forest Classifier) saved as a pickle file.
- `data/`:
  - `diabetes.csv`: The Kaggle dataset used for training the model.
- `notebooks/`:
  - `model_training.ipynb`: A Jupyter Notebook containing the full code for data analysis, preprocessing, and model training.

## How to Run Locally

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/Madhushaa06/Streamlit](https://github.com/Madhushaa06/Streamlit.git)
    cd streamlit
    ```
2.  **Create a virtual environment and install dependencies:**
    ```bash
    python -m venv venv
    source venv/bin/activate  
    pip install -r requirements.txt
    ```
3.  **Train the model (optional, if `model.pkl` is not present):**
    - Ensure `diabetes.csv` is in the `data/` folder.
    - Run the `model_training.ipynb` notebook to train the model and save `model.pkl` 
4.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```
    The application will open in your default web browser.

## Deployment to Streamlit Cloud
This application can be deployed directly to Streamlit Cloud by connecting it to a GitHub repository containing all the files in the specified structure. Streamlit Cloud will automatically handle the environment setup and deployment.

## Acknowledgements
- **Dataset:** Pima Indians Diabetes Dataset from Kaggle.
- **Tools:** Streamlit, scikit-learn, Pandas, Matplotlib, Seaborn.