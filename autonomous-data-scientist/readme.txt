"This project is an Autonomous Data Scientist platform that automates the machine learning lifecycle. Instead of manually writing data processing scripts, my application ingests raw CSVs, uses heuristics to auto-detect target features, dynamically constructs scikit-learn preprocessing pipelines, and trains multiple algorithms concurrently.  It doesn't stop at model training—it includes an evaluation leaderboard, automated hyperparameter experimentation, and a failure analysis module that flags real-world issues like class imbalance. The user interacts with all results through an intuitive 9-step web interface." 


2. How is it Useful?

Building machine learning models manually requires hours of repetitive tasks like data cleaning, encoding categorical features, handling missing values, selecting algorithms, and calculating performance metrics.
Saves Time: Automates routine data preprocessing and model selection tasks in seconds. 
No-Code Interface: Enables non-technical users to build predictive models on CSV datasets via an interactive dashboard. 
Prevents Errors: Enforces standard machine learning practices, such as preventing data leakage through unified pipelines.  


3. What Does it Do?

Inspects uploaded CSV datasets and computes summary statistics.  
Automatically detects target columns and determines problem types (Classification vs. Regression).  
Cleans missing values, scales numerical features, and encodes categorical text.  
Trains multiple classification or regression models concurrently.  
Evaluates models on unseen test data and ranks them on a leaderboard.  
Runs hyperparameter experiments to optimize model parameters.  
Performs failure analysis to identify error rates and class imbalance issues.  
Presents all steps through a 9-step web interface.  

4. Tech Stack 
UsedProgramming Language: Python 3  
Data Manipulation & Analytics: pandas, numpy  
Machine Learning & Preprocessing: scikit-learn, xgboost  
Frontend Interface: HTML5, CSS3, JavaScript (Jinja template rendering)  
Backend Framework: Python Flask   