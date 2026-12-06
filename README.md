# Student Performance Prediction Using Machine Learning

### A Comparative Study of Linear Regression and Decision Tree Regression

**Authors:** Jay Thakor, Tanisha Gupta, Aastha Rajput  
**Division:** 3 – Cybersecurity  
**Semester:** 3  
**Subject:** Introduction to Machine Learning (IML)  
**Institution:** Unitedworld Institute of Technology, Karnavati University, Gandhinagar, India

---

## 1. Project Overview

Student Performance Prediction is a Machine Learning project that analyzes student-related information and predicts their final academic performance.

The project investigates how demographic information, family background, study habits, lifestyle factors, and previous examination grades can be used to estimate a student's final mathematics grade.

We implement and compare two regression algorithms:

- **Linear Regression**
- **Decision Tree Regression**

An important part of this project is comparing two different prediction scenarios:

1. **Approach A – Early Prediction:** Predicting final performance without using previous examination grades.
2. **Approach B – Academic Prediction:** Predicting final performance using previous examination grades (G1 and G2).

The trained models are integrated into a web application built using **Python and Gradio**, allowing users to enter student information and obtain predictions from both Decision Tree models.

### Main Objectives

- Understand how Machine Learning can be applied to educational data.
- Analyze factors associated with student academic performance.
- Compare Linear Regression and Decision Tree Regression.
- Evaluate models using standard regression metrics.
- Investigate the effect of including previous examination grades.
- Develop an interactive application for student performance prediction.

---

## 2. Problem Statement

Academic performance depends on multiple factors, including study habits, family background, social activities, attendance, and previous academic achievement.

Identifying students who may require additional academic support can be challenging when relying only on traditional assessment methods.

This project explores the use of supervised Machine Learning regression techniques to predict students' final mathematics grades using historical student information.

The primary prediction target is **G3**, representing the final mathematics grade.

The prediction task is formulated as a regression problem because the target is a numerical value ranging from 0 to 20.

---

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Machine Learning algorithms and evaluation |
| Joblib | Saving and loading trained models |
| Gradio | Interactive web application |
| Jupyter Notebook | Model development and experimentation |
| VS Code | Development environment |
| Git & GitHub | Version control and project hosting |

---

## 4. Dataset Description

### Dataset Source

The project uses the **Student Performance Dataset** from the UCI Machine Learning Repository.

Dataset reference:

https://archive.ics.uci.edu/dataset/320/student+performance

Original research:

P. Cortez and A. M. G. Silva, "Using Data Mining to Predict Secondary School Student Performance," Proceedings of FUBUTEC 2008.

### Dataset Details

| Property | Description |
|---|---|
| Dataset | Student Performance – Mathematics |
| File | student-mat.csv |
| Total Records | 395 students |
| Original Attributes | 33 |
| Prediction Target | G3 |
| Target Type | Numerical |
| Grade Range | 0–20 |
| Learning Type | Supervised Learning |
| Problem Type | Regression |

The dataset contains information about students from Portuguese secondary schools.

### Dataset Categories

The dataset includes several categories of information:

**1. Demographic Information**
- School
- Sex
- Age
- Home address

**2. Family Information**
- Family size
- Parent's cohabitation status
- Mother's education
- Father's education
- Mother's occupation
- Father's occupation
- Guardian information

**3. Academic and Study Information**
- Study time
- Previous failures
- Extra educational support
- Extra paid classes
- Desire to pursue higher education
- Previous grades (G1 and G2)

**4. Lifestyle and Social Information**
- Free time
- Going out with friends
- Workday alcohol consumption
- Weekend alcohol consumption
- Health status
- Absences
- School and extracurricular activities

**5. Academic Target**
- G3 – Final Grade

---

## 5. Understanding the Prediction Target

The project predicts **G3**, the final mathematics examination grade.

The dataset contains three examination grades:

| Feature | Meaning |
|---|---|
| G1 | First-period grade |
| G2 | Second-period grade |
| G3 | Final grade |

G1 and G2 are highly relevant to final performance.

Their observed correlations with G3 in our exploratory analysis were:

| Feature | Correlation with G3 |
|---|---:|
| G1 | 0.80 |
| G2 | 0.90 |
| Study Time | 0.10 |
| Absences | 0.03 |

These are correlations, not proof of causation.

---

## 6. Proposed Methodology

The project follows a supervised Machine Learning workflow.

### Overall Workflow

1. Dataset collection
2. Data loading and inspection
3. Exploratory Data Analysis (EDA)
4. Data preprocessing
5. Feature selection
6. Train-test splitting
7. Model training
8. Model evaluation
9. Cross-validation
10. Hyperparameter tuning
11. Model serialization
12. Application integration

### 6.1 Data Preprocessing

The dataset contains both categorical and numerical features.

**Categorical features:**

- school
- sex
- address
- famsize
- Pstatus
- Mjob
- Fjob
- reason
- guardian
- schoolsup
- famsup
- paid
- activities
- nursery
- higher
- internet
- romantic

**Numerical features:**

- age
- Medu
- Fedu
- traveltime
- studytime
- failures
- famrel
- freetime
- goout
- Dalc
- Walc
- health
- absences

Categorical data is transformed using **One-Hot Encoding**.

Numerical data is passed through the preprocessing pipeline.

Scikit-learn's `ColumnTransformer` and `Pipeline` are used to combine preprocessing and model training.

Unknown categorical values are handled using the encoder's `handle_unknown="ignore"` configuration.

### 6.2 Train-Test Split

The dataset is divided into:

- Training data: 80% (316 records)
- Testing data: 20% (79 records)

The split uses:

`random_state = 42`

The same train-test indices are used for both prediction approaches to support a consistent comparison.

---

## 7. Two Prediction Approaches

A key aspect of this project is the comparison of two feature configurations.

### Approach A – Early Student Performance Prediction

Approach A predicts the final grade using demographic, family, academic-habit, and lifestyle information.

It excludes G1 and G2.

**Features used:** 30

**Purpose:**

To investigate whether student-related information can help estimate final academic performance before previous examination grades are available.

This approach represents an earlier prediction scenario.

### Approach B – Academic Performance Prediction

Approach B uses the same features as Approach A, along with G1 and G2.

**Features used:** 32

**Purpose:**

To investigate how previous academic performance improves the prediction of final grades.

This approach represents a later prediction scenario, when first- and second-period grades are already available.

### Comparison

| Property | Approach A | Approach B |
|---|---|---|
| Demographic Features | Yes | Yes |
| Family Features | Yes | Yes |
| Lifestyle Features | Yes | Yes |
| Study Habits | Yes | Yes |
| G1 | No | Yes |
| G2 | No | Yes |
| Total Features | 30 | 32 |
| Prediction Scenario | Earlier | Later |

**Important:** These approaches represent different information-availability scenarios. Approach B should not be interpreted as an equivalent early-warning model because it uses previous examination results.

---

## 8. Machine Learning Algorithms

### 8.1 Linear Regression

Linear Regression is a supervised learning algorithm used to predict continuous numerical values.

It estimates the relationship between input features and a target variable using a linear equation.

General equation:

`Y = b0 + b1X1 + b2X2 + ... + bnXn`

Where:

- Y = Predicted value
- b0 = Intercept
- b1, b2, ... bn = Model coefficients
- X1, X2, ... Xn = Input features

In this project, Linear Regression predicts G3 using the selected student features.

### 8.2 Decision Tree Regression

Decision Tree Regression is a supervised learning algorithm that uses a tree-like structure to make numerical predictions.

It divides the dataset into smaller groups based on feature conditions.

Each split attempts to reduce the variation in the target values.

The final prediction is generated from the value associated with the reached leaf node.

**Advantages:**
- Captures nonlinear relationships.
- Easy to interpret compared with many complex models.
- Handles different types of input features after preprocessing.
- Does not require feature scaling for ordinary decision tree regression.

### 8.3 Model Configurations

The initial Decision Tree model uses:

- `max_depth = 5`
- `random_state = 42`

Hyperparameter tuning is subsequently performed using GridSearchCV.

---

## 9. Model Evaluation Metrics

The models are evaluated using four standard regression metrics.

### 9.1 Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted values.

Lower MAE indicates better prediction accuracy.

### 9.2 Mean Squared Error (MSE)

Measures the average squared difference between actual and predicted values.

Larger errors receive a greater penalty.

### 9.3 Root Mean Squared Error (RMSE)

The square root of Mean Squared Error.

It represents prediction error in the same unit as the target variable.

### 9.4 R-squared (R²)

Measures how well the model explains variation in the target variable.

A higher R² generally indicates a better fit.

A negative R² indicates that the model performs worse than predicting the mean of the test targets.

---

## 10. Experimental Results

### 10.1 Baseline Model Results

The following results were obtained using the held-out test dataset.

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Linear Regression A | 3.395 | 17.604 | 4.196 | 0.141 |
| Decision Tree A | 3.508 | 21.087 | 4.592 | -0.028 |
| Linear Regression B | 1.647 | 5.657 | 2.378 | 0.724 |
| Decision Tree B | 1.341 | 5.777 | 2.404 | 0.718 |

### 10.2 Cross-Validation Results

Five-fold cross-validation was performed to evaluate model consistency.

| Model | Average RMSE | Standard Deviation |
|---|---:|---:|
| Linear Regression A | 4.607 | 0.327 |
| Decision Tree A | 4.762 | 0.401 |
| Linear Regression B | 1.987 | 0.361 |
| Decision Tree B | 1.916 | 0.569 |

### 10.3 Hyperparameter Tuning

GridSearchCV was used to optimize Decision Tree Regression.

Parameters explored:

- `max_depth`: 2, 3, 4, 5, 6, 8, None
- `min_samples_split`: 2, 5, 10
- `min_samples_leaf`: 1, 2, 4, 6

The optimization was performed separately for Approach A and Approach B.

**Optimized Approach A:**

- max_depth = 2
- min_samples_leaf = 1
- min_samples_split = 2
- Best cross-validation RMSE = 4.064

Held-out test results:

| Metric | Result |
|---|---:|
| MAE | 3.450 |
| RMSE | 4.386 |
| R² | 0.062 |

**Optimized Approach B:**

- max_depth = None
- min_samples_leaf = 4
- min_samples_split = 2
- Best cross-validation RMSE = 1.584

Held-out test results:

| Metric | Result |
|---|---:|
| MAE | 1.345 |
| RMSE | 2.179 |
| R² | 0.768 |

### 10.4 Interpretation of Results

Approach B performs substantially better than Approach A in our experiments.

This indicates that previous examination grades provide highly informative signals for predicting final academic performance.

The optimized Decision Tree model for Approach B improves RMSE from 2.404 to 2.179 and R² from 0.718 to 0.768.

However, its MAE changes slightly from 1.341 to 1.345.

Therefore, not every evaluation metric improves after tuning.

Approach A has comparatively higher prediction errors, showing that predicting final grades without previous examination results is more challenging with the selected features and models.

---

## 11. Model Serialization

After training and evaluation, the models are saved using Joblib.

The following trained model files are generated:

| Model File | Description |
|---|---|
| linear_habits.pkl | Linear Regression – Approach A |
| linear_academic.pkl | Linear Regression – Approach B |
| tree_habits.pkl | Decision Tree – Approach A |
| tree_academic.pkl | Decision Tree – Approach B |

The Gradio application loads the Decision Tree models directly from the `notebooks/models/` directory.

**Important:** The saved models include their fitted preprocessing pipelines. The application must use the same feature names and expected feature order as the training pipeline.

---

## 12. Web Application

### Application Framework

The application is developed using **Gradio**, a Python framework for creating interactive Machine Learning interfaces.

It allows users to enter student information and view model predictions without directly interacting with Python code.

### Application Features

The initial application implementation includes:

1. Student input interface
2. Categorical dropdowns
3. Numerical input fields
4. Approach A prediction
5. Approach B prediction
6. Model comparison table
7. Dataset analytics
8. Final grade distribution visualization

### 12.1 Application Inputs

The application collects the following information.

**Categorical Inputs**

| Input | Description |
|---|---|
| school | Student's school |
| sex | Student's sex |
| address | Urban or rural address |
| famsize | Family size |
| Pstatus | Parents' cohabitation status |
| Mjob | Mother's occupation |
| Fjob | Father's occupation |
| reason | Reason for choosing the school |
| guardian | Student's guardian |
| schoolsup | Extra educational support |
| famsup | Family educational support |
| paid | Extra paid classes |
| activities | Extracurricular activities |
| nursery | Attended nursery school |
| higher | Intention to pursue higher education |
| internet | Internet access |
| romantic | Romantic relationship status |

**Numerical Inputs**

| Input | Description |
|---|---|
| age | Student's age |
| Medu | Mother's education level |
| Fedu | Father's education level |
| traveltime | Travel time to school |
| studytime | Weekly study time |
| failures | Number of past class failures |
| famrel | Family relationship quality |
| freetime | Free time after school |
| goout | Going out with friends |
| Dalc | Workday alcohol consumption |
| Walc | Weekend alcohol consumption |
| health | Current health status |
| absences | Number of school absences |

**Previous Examination Grades**

| Input | Description |
|---|---|
| G1 | First-period grade |
| G2 | Second-period grade |

### 12.2 How Predictions Work

When the user submits student information:

1. The application receives the input values.
2. Values are mapped to their corresponding dataset feature names.
3. Two input DataFrames are created.
4. Approach A receives 30 features.
5. Approach B receives 32 features.
6. The trained Decision Tree pipelines process the input.
7. Both models generate their G3 predictions.
8. The application displays the results in a comparison table.

Predicted grades are displayed on a scale of 0–20.

The predictions are estimates and are not guaranteed examination results.

### 12.3 Analytics

The application also includes a dataset analytics section.

It displays:

- Total number of students.
- Average final grade.
- Highest final grade.
- Lowest final grade.
- Distribution of final grades using a histogram.

---

## 13. Project Directory Structure

Recommended project structure:

```text
Student_Performance_Prediction/
│
├── dataset/
│   └── student-mat.csv
│
├── notebooks/
│   ├── models/
│   │   ├── linear_habits.pkl
│   │   ├── linear_academic.pkl
│   │   ├── tree_habits.pkl
│   │   └── tree_academic.pkl
│   │
│   └── model_training.ipynb
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

### Directory Explanation

- `dataset/` – Contains the original student mathematics dataset.
- `notebooks/` – Contains model development and experimentation.
- `notebooks/models/` – Stores trained Machine Learning models.
- `app.py` – Contains the Gradio application.
- `requirements.txt` – Lists the required Python packages.
- `README.md` – Contains project documentation.

---

## 14. Installation and Setup

### Prerequisites

Before running the project, install:

- Python 3.10 or later (a compatible Python version for the selected dependencies).
- Visual Studio Code or another Python IDE.
- Git (optional, for cloning the repository).

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd Student_Performance_Prediction
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Verify Project Files

Ensure the following files exist:

```text
dataset/student-mat.csv
notebooks/models/tree_habits.pkl
notebooks/models/tree_academic.pkl
app.py
requirements.txt
```

The application requires the dataset and both Decision Tree model files.

### Step 5: Run the Application

```bash
python app.py
```

Gradio will start a local server.

Open the URL displayed in the terminal. The default local address is generally:

```text
http://127.0.0.1:7860
```

---

## 15. Deployment Guide

The application can be deployed using a cloud hosting platform that supports Python applications.

One possible option is **Hugging Face Spaces with Gradio**.

### Deployment Using Hugging Face Spaces

**Step 1 – Create an Account**

Visit:

https://huggingface.co/

Create an account or sign in.

**Step 2 – Create a Space**

1. Open your Hugging Face account.
2. Select Create New Space.
3. Enter a project name.
4. Choose Gradio as the SDK.
5. Select an appropriate visibility setting.
6. Create the Space.

**Step 3 – Prepare Deployment Files**

The deployment repository should contain:

```text
app.py
requirements.txt
dataset/
    student-mat.csv
notebooks/
    models/
        tree_habits.pkl
        tree_academic.pkl
```

**Step 4 – Upload Project Files**

Upload the application, dataset, model files, and requirements file to the Space repository.

Ensure that the directory structure matches the paths expected by `app.py`.

**Step 5 – Install Dependencies**

Hugging Face Spaces installs packages listed in `requirements.txt`.

**Step 6 – Launch**

The platform will build and launch the Gradio application.

After successful deployment, the Space provides a public application URL according to its visibility settings.

### Deployment Notes

- Do not upload unnecessary notebook outputs or temporary files.
- Keep model paths consistent with the application.
- Ensure all required dependencies are listed.
- Check platform storage and file-size limitations.
- Do not expose private information in the public repository.
- Test the deployed application before sharing its URL.

**Deployment Status:** Deployment instructions are provided; a public deployment URL has not yet been established.

---

## 16. Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset before training the models.

The analysis included:

- Distribution of final grades (G3).
- Comparison of G1, G2, and G3.
- Correlation analysis.
- Study time versus final grade.
- Actual versus predicted grade visualization.
- RMSE comparison across models.

### Key Observations

1. G2 has a strong positive correlation with G3.
2. G1 also has a strong positive correlation with G3.
3. Study time shows a relatively weak correlation with G3 in the dataset.
4. Absences have a relatively weak linear correlation with G3.
5. Models using G1 and G2 perform better in our experiments.

These observations describe patterns in the dataset and should not be interpreted as causal relationships.

---

## 17. Limitations

The project has several limitations:

1. The dataset contains only 395 student records.
2. The dataset comes from Portuguese secondary schools, so the findings may not generalize to all educational systems.
3. Approach A has comparatively limited predictive performance.
4. Approach B depends on previous examination grades.
5. The current evaluation uses a particular train-test split and cross-validation setup.
6. Student performance can be influenced by factors not included in the dataset.
7. Predictions should not be treated as definitive judgments of a student's academic ability.

---

## 18. Future Scope

The project can be improved through several extensions:

- Integrating additional educational datasets.
- Testing Random Forest Regression.
- Exploring Gradient Boosting and other regression algorithms.
- Improving early prediction performance.
- Adding feature importance analysis.
- Adding explainable AI techniques.
- Developing student-wise performance reports.
- Improving the application's interface and usability.
- Deploying the application publicly.
- Investigating fairness and model performance across student groups.
- Evaluating models using additional repeated or nested validation experiments.

---

## 19. Research References

1. A. Namoun and A. Alshanqiti, "Predicting Student Performance Using Data Mining and Learning Analytics Techniques: A Systematic Literature Review," *Applied Sciences*, vol. 11, no. 1, 2021. DOI: https://doi.org/10.3390/app11010237

2. M. H. Bin Roslan and C. J. Chen, "Educational Data Mining for Student Performance Prediction: A Systematic Literature Review (2015–2021)," *International Journal of Emerging Technologies in Learning*, vol. 17, no. 5, 2022. DOI: https://doi.org/10.3991/ijet.v17i05.27685

3. K. Alalawi, R. Athauda, and R. Chiong, "Contextualizing the current state of research on the use of machine learning for student performance prediction: A systematic literature review," *Engineering Reports*, vol. 5, no. 12, 2023. DOI: https://doi.org/10.1002/eng2.12699

4. Y. Lou and K. F. Colvin, "Performance prediction using educational data mining techniques: a comparative study," *Discover Education*, vol. 4, 2025. DOI: https://doi.org/10.1007/s44217-025-00502-w

5. P. Cortez, "Student Performance," UCI Machine Learning Repository, 2008. DOI: https://doi.org/10.24432/C5TG7T

6. P. Cortez and A. M. G. Silva, "Using Data Mining to Predict Secondary School Student Performance," Proceedings of FUBUTEC 2008.

---

## 20. Conclusion

This project demonstrates the application of supervised Machine Learning regression techniques to student academic performance prediction.

Linear Regression and Decision Tree Regression were implemented and evaluated using two different feature configurations.

The experiments show that including previous examination grades significantly improves prediction performance compared with using demographic, lifestyle, and study-related features alone.

The optimized Decision Tree model using Approach B achieved an RMSE of 2.179 and an R² of 0.768 on the held-out test set.

The project also integrates trained models into a Gradio application to make the prediction process accessible through a user-friendly interface.

Overall, this work demonstrates how educational data and Machine Learning can be combined to explore student performance patterns and support further research into academic performance prediction.

---

## 21. Authors

**Jay Thakor**  
**Tanisha Gupta**  
**Aastha Rajput**

Division 3 – Cybersecurity  
Semester 3 – Introduction to Machine Learning  
Unitedworld Institute of Technology  
Karnavati University, Gandhinagar, India

---

### Disclaimer

This project is developed for academic and research purposes. The predictions are estimates generated by Machine Learning models and should not be used as the sole basis for academic decisions, student evaluation, or judgments about individual students.

