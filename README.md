# SIRE503 Interactive Lectures

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0%2B-red)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Interactive Streamlit web applications for learning fundamental machine learning concepts. No coding experience required—just experiment with interactive sliders and watch how the models react in real-time!

## 🌟 Features

- **🎯 Interactive Visualizations**: Adjust sliders and see real-time decision boundary changes
- **🚀 No Coding Required**: All interactions via intuitive UI controls
- **📚 Progressive Learning**: Start simple, gradually add complexity
- **📝 Comprehensive Explanations**: Clear text descriptions with LaTeX mathematical equations
- **🎨 Modern UI**: Clean, responsive interface with auto-hiding sidebar

## 📚 Available Labs

### Lab 1: Basic ML Concepts - Logistic Regression
An interactive application for learning fundamental machine learning concepts using **Logistic Regression**.

| Section | Description |
|---------|-------------|
| **🏠 Introduction** | Overview of ML concepts, supervised learning, regression vs classification |
| **📊 Data Visualization** | Understanding how data is generated using probability density functions |
| **🎯 Task 0: Basic Model** | Train a basic linear logistic regression model |
| **📈 Task 1: Model Complexity** | Explore underfitting vs overfitting with polynomial features |
| **⚖️ Task 2: Regularization** | Learn how L2 regularization controls model complexity |
| **🔍 Task 3: Model Selection** | Master grid search and hyperparameter tuning |
| **🎓 Key Takeaways** | Summary of core concepts and golden rules of ML |

### Lab 2: K-Means Clustering Explorer
An interactive application to explore the **K-Means Clustering** algorithm.

| Section | Description |
|---------|-------------|
| **🏠 Introduction** | Overview of unsupervised learning and clustering concepts |
| **📊 Data Generation** | Create synthetic datasets with different cluster patterns |
| **🎯 K-Means Algorithm** | Step-by-step visualization of the clustering process |
| **📈 Cluster Evaluation** | Explore metrics like Silhouette Score and Elbow Method |
| **🔍 Hyperparameter Tuning** | Find the optimal number of clusters (K) |
| **🎓 Key Takeaways** | Summary of clustering concepts and best practices |

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/sidataplus/sire503-interactive-lecture.git
   cd sire503-interactive-lecture
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run a lab application**

   **For Lab 1 (Basic ML Concepts):**
   ```bash
   cd "Lab1 Basic ML Concepts"
   streamlit run app.py
   ```

   **For Lab 2 (K-Means Clustering):**
   ```bash
   cd "Lab2 K-Means"
   streamlit run app.py
   ```

The application will open in your web browser at `http://localhost:8501`

## 📁 Project Structure

```
sire503-interactive-lecture/
├── requirements.txt            # Python dependencies for all labs
├── README.md                   # This file
├── Lab1 Basic ML Concepts/     # Lab 1: Logistic Regression
│   ├── app.py                  # Main Streamlit application
│   └── modules/
│       ├── __init__.py         # Module initialization
│       ├── data_generation.py  # PDFs, sampling functions, data visualization content
│       ├── models.py           # PolynomialLogisticRegression class & task content
│       └── visualizations.py   # Plotting functions (decision boundaries, accuracy plots)
└── Lab2/                       # Lab 2: K-Means Clustering
    └── app.py                  # Main Streamlit application
```

## 🎓 What You Will Learn

### 1. Machine Learning Fundamentals
- **Supervised Learning**: Learning from labeled data
- **Regression vs Classification**: Predicting numbers vs categories
- **The Logistic Regression Paradox**: Why "regression" is used for classification

### 2. Core ML Concepts

| Concept | What it means | The Symptoms |
|---------|--------------|--------------|
| **Underfitting** | Model is too simple and misses the true pattern | Low Training Accuracy & Low Validation Accuracy |
| **Overfitting** | Model is too complex and memorizes random noise | High Training Accuracy & Low Validation Accuracy |
| **Regularization (C)** | Penalty that prevents overfitting by forcing smoothness | **Small C** = Strong penalty (smooth)<br>**Large C** = Weak penalty (squiggly) |
| **Validation Set** | Practice dataset used to tune hyperparameters | Ensures we don't cheat by looking at the final test |
| **Test Set** | Final, unseen data. Used only ONCE at the very end | Gives the true "real-world" accuracy |

### 3. Mathematical Foundations

The application includes comprehensive LaTeX equations for:
- **Sigmoid Function**: $\sigma(z) = \frac{1}{1 + e^{-z}}$
- **Polynomial Feature Transformation**: $x_1, x_2 \rightarrow [1, x_1, x_2, x_1^2, x_1x_2, x_2^2, \dots]$
- **Regularized Loss Function**: $L(w) = -\sum_{i=1}^{n} [y_i \log(\sigma(z_i)) + (1-y_i) \log(1-\sigma(z_i))] + \lambda \|w\|^2$
- **Accuracy Formula**: $\text{Accuracy} = \frac{\text{Number of correct predictions}}{\text{Total number of predictions}}$

### 4. The Golden Rules of Machine Learning

- **Start Simple**: Always try a basic model (like Degree 1 or 2) before jumping to complex curves
- **Watch the Gap**: If Training Accuracy >> Validation Accuracy, you're overfitting!
- **Smooth it Out**: Use Regularization to smooth out decision boundaries when overfitting
- **Never Touch the Test Set**: Use Test Set for final evaluation only

### 5. The Standard ML Workflow

1. **Collect Data**: Gather examples with known answers
2. **Split Data**: Divide into Training (60%), Validation (20%), and Testing (20%)
3. **Train & Tune**: Train models using Training data, use Validation data to find best settings
4. **Finalize**: Combine Train and Validation data to train final model with best settings
5. **Evaluate**: Run on Test Set to get final, honest accuracy score

## 🛠️ Technical Details

### Dependencies
- **streamlit**: Web application framework
- **numpy**: Numerical computing
- **matplotlib**: Plotting and visualization
- **scikit-learn**: Machine learning algorithms (LogisticRegression)

### Key Components

#### Data Generation
- Synthetic data generation using 2D probability density functions (PDFs)
- Two distinct classes generated from different sine wave patterns
- Automatic data splitting: 600 training, 200 validation, 200 test samples

#### Model Implementation
- **PolynomialLogisticRegression**: Custom wrapper around scikit-learn's LogisticRegression
- Supports polynomial feature transformation of any degree
- Configurable regularization strength (C parameter)

#### Visualization
- Real-time decision boundary plotting
- Side-by-side data point visualization
- Accuracy comparison charts across different model configurations

## 🛠️ Technical Details

### Dependencies
- **streamlit**: Web application framework
- **numpy**: Numerical computing
- **matplotlib**: Plotting and visualization
- **scikit-learn**: Machine learning algorithms
- **pandas**: Data manipulation (Lab 2)
- **seaborn**: Statistical data visualization (Lab 2)

## Credits

Based on SIRE503 Course Materials
- Lab 1: Basic ML Concepts - Logistic Regression
- Lab 2: K-Means Clustering Explorer

---

**Happy Learning! 🎉**
