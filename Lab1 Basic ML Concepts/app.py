# -*- coding: utf-8 -*-
"""
SIRE503 Lab 1: Basic ML Concepts - Interactive Learning Application
A Streamlit app for learning ML concepts without coding experience.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Import our modules
from modules.data_generation import (
    generate_data, plot_sine_waves, plot_wave_with_samples,
    DATA_VISUALIZATION_CONTENT, DATA_VISUALIZATION_PART_1, DATA_VISUALIZATION_PART_2
)
from modules.models import (
    PolynomialLogisticRegression,
    TASK_0_CONTENT, TASK_1_CONTENT, TASK_2_CONTENT, TASK_3_CONTENT
)
from modules.visualizations import (
    plot_decision_boundary, plot_data_points,
    plot_accuracy_comparison
)
# INTRODUCTION and KEY_TAKEAWAYS are defined in this file (app.py)


# Introduction content
INTRODUCTION = """
# Welcome to SIRE503 Lab 1: Basic ML Concepts

This interactive application will teach you fundamental machine learning concepts using **Logistic Regression**. 
You don't need any coding experience—just experiment with the interactive sliders and watch how the model reacts in real-time!

## What You Will Learn
1. **Data Visualization:** Seeing how data points are distributed on a graph.
2. **Model Training:** Watching a computer learn to separate data automatically.
3. **Model Complexity:** Understanding the trap of making a model too simple (Underfitting) or too complex (Overfitting).
4. **Regularization:** Learning how to control a model so it doesn't overreact to noisy data.
5. **Model Selection:** Discovering the correct, scientific way to test and choose the best model.

---

## Core Concepts to Know

### 1. What is Machine Learning?
Instead of programming a computer with strict rules (like "if X > 5, then Y"), machine learning feeds the computer historical examples and asks it to figure out the hidden rules and patterns on its own.

### 2. The Main Types of Machine Learning
There are three primary ways we can teach a computer to learn:
* **Supervised Learning:** The computer learns from historical data that already contains the "answers" (labels). We show it examples of data and the correct outcomes, so it learns to predict the outcomes for new, unseen data. *(This lab focuses entirely on Supervised Learning!)*
* **Unsupervised Learning:** The computer is given raw data without any labels or correct answers. Its job is to find hidden structures, patterns, or group similar items together on its own (called clustering).
* **Reinforcement Learning:** The computer learns by trial and error in an interactive environment, earning "rewards" for good actions and "penalties" for bad ones (similar to how you might train a pet or teach an AI to play a video game).

### 3. Regression vs. Classification
Within **Supervised Learning**, tasks are generally divided into two main types based on what we are trying to predict:

* **Regression:** The goal is to predict a continuous **number**. For example, predicting the temperature tomorrow, the price of a house, or a person's exact blood pressure. The answer can be any value along a scale.
* **Classification:** The goal is to predict a distinct **category** (or class). For example, predicting whether an email is "Spam" or "Not Spam," or sorting our dots into "Class 0 (Red)" or "Class 1 (Blue)."

### 4. The Logistic Regression Name Confusion
In this lab, our goal is to sort data points into distinct categories (Red or Blue), which means we are doing a **Classification** task. 

You might wonder why our algorithm is called Logistic *Regression* if it is doing classification! It gets its name because, under the hood, it uses regression math to calculate a continuous probability (a number between 0% and 100%). However, it ultimately uses a threshold (like 50%) to convert that number into a final category, making it a classification tool.
"""


# Key takeaways
KEY_TAKEAWAYS = """
# Key Takeaways

You've reached the end of the lab! Here is a summary of the core concepts you just learned.

## 1. Concept Summary

| Concept | What it means | The Symptoms |
|---------|--------------|--------------|
| **Underfitting** | The model is too simple and misses the true pattern. | Low Training Accuracy & Low Validation Accuracy. |
| **Overfitting** | The model is too complex and memorizes random noise. | High Training Accuracy & Low Validation Accuracy. |
| **Regularization (C)** | A penalty that prevents overfitting by forcing the model to stay smooth and simple. | **Small C** = Strong penalty (smooth).<br>**Large C** = Weak penalty (squiggly). |
| **Validation Set** | A practice dataset used strictly to tune our settings (Hyperparameters). | Ensures we don't cheat by looking at the final test. |
| **Test Set** | The final, unseen data. Used only ONCE at the very end. | Gives us the true "real-world" accuracy of our model. |

## 2. The Golden Rules of Machine Learning

- **Start Simple:** Always try a basic model (like Degree 1 or 2) before jumping to complex curves. 
- **Watch the Gap:** If your Training Accuracy is much higher than your Validation Accuracy, your model is memorizing, not learning. You are overfitting!
- **Smooth it Out:** If you are overfitting, use Regularization to smooth out your decision boundaries.
- **Never Touch the Test Set:** Never use your Test Set to make decisions about your model. It is for the final evaluation only.

## 3. The Standard ML Workflow
1. **Collect Data:** Gather examples with known answers.
2. **Split Data:** Divide it into Training (60%), Validation (20%), and Testing (20%).
3. **Train & Tune:** Train multiple models using the Training data, and use the Validation data to figure out which settings (like Degree and C) work best.
4. **Finalize:** Combine the Train and Validation data to train one final, smart model using your best settings.
5. **Evaluate:** Run the model on the Test Set to get your final, honest accuracy score.

---

## Congratulations! 🎉

You have successfully completed **SIRE503 Lab 1**. 

You now have a visual, intuitive understanding of how machine learning models learn, how they fail (overfitting/underfitting), and how we guide them to the right answers (regularization and validation). These foundational concepts apply to almost every advanced AI model in the world! Great work!
"""

# Page configuration
st.set_page_config(
    page_title="SIRE503 Lab 1: Basic ML Concepts",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .section-header {
        font-size: 2.2rem;
        font-weight: bold;
        color: #2c3e50;
        padding: 1rem 0 0.5rem 0;
        border-bottom: 2px solid #3498db;
    }
    .info-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3498db;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    .stText {
        font-size: 1.2rem;
    }
    .stMarkdown {
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state for data and models
if 'data_generated' not in st.session_state:
    st.session_state.data_generated = False
    st.session_state.X_train = None
    st.session_state.X_val = None
    st.session_state.X_test = None
    st.session_state.y_train = None
    st.session_state.y_val = None
    st.session_state.y_test = None

if 'task1_results' not in st.session_state:
    st.session_state.task1_results = None

if 'task2_results' not in st.session_state:
    st.session_state.task2_results = None

if 'task3_results' not in st.session_state:
    st.session_state.task3_results = None

if 'current_page' not in st.session_state:
    st.session_state.current_page = "🏠 Introduction"


# Constants for hyperparameters
DEGREES_TO_TEST = [1, 2, 3, 4, 5, 7, 10, 15]
C_VALUES_TO_TEST = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
GRID_SEARCH_DEGREES = [1, 2, 3, 4, 5, 8, 10, 15]


def ensure_data_generated():
    """
    Ensure data is generated and stored in session state.
    If data doesn't exist, generate it.
    """
    if not st.session_state.data_generated:
        with st.spinner("Generating synthetic data..."):
            X_train, X_val, X_test, y_train, y_val, y_test = generate_data()
            st.session_state.X_train = X_train
            st.session_state.X_val = X_val
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_val = y_val
            st.session_state.y_test = y_test
            st.session_state.data_generated = True
        st.success("✅ Data generated successfully!")
    return (
        st.session_state.X_train, st.session_state.X_val, st.session_state.X_test,
        st.session_state.y_train, st.session_state.y_val, st.session_state.y_test
    )


# Sidebar navigation
st.sidebar.title("📚 Navigation")

page = st.sidebar.radio(
    "Select a section:",
    [
        "🏠 Introduction",
        "📊 Data Visualization",
        "🎯 Task 0: Basic Model",
        "📈 Task 1: Model Complexity",
        "⚖️ Task 2: Regularization",
        "🔍 Task 3: Model Selection",
        "🎓 Key Takeaways"
    ],
    index=[
        "🏠 Introduction",
        "📊 Data Visualization",
        "🎯 Task 0: Basic Model",
        "📈 Task 1: Model Complexity",
        "⚖️ Task 2: Regularization",
        "🔍 Task 3: Model Selection",
        "🎓 Key Takeaways"
    ].index(st.session_state.current_page) if 'current_page' in st.session_state else 0
)

# Update session state when radio button changes
if st.session_state.current_page != page:
    st.session_state.current_page = page

st.sidebar.markdown("---")
st.sidebar.info("""
**Tip**: Use sliders to adjust parameters and see real-time updates!
**Tip**: Use the Previous/Next buttons at the bottom of each page to navigate through lessons!
""")

# Auto-hide sidebar after 5 seconds
st.markdown("""
<script>
setTimeout(function() {
    var sidebar = document.querySelector('[data-testid="stSidebar"]');
    var collapseButton = document.querySelector('[data-testid="stSidebarCollapseIcon"]');
    if (sidebar && collapseButton) {
        setTimeout(function() {
            collapseButton.click();
        }, 5000);
    }
}, 1000);
</script>
""", unsafe_allow_html=True)


# Helper function for navigation buttons
def render_navigation_buttons(current_page):
    """
    Render Previous and Next navigation buttons at the bottom of each section.
    
    Args:
        current_page: The name of the current page/section
    """
    pages = [
        "🏠 Introduction",
        "📊 Data Visualization",
        "🎯 Task 0: Basic Model",
        "📈 Task 1: Model Complexity",
        "⚖️ Task 2: Regularization",
        "🔍 Task 3: Model Selection",
        "🎓 Key Takeaways"
    ]
    
    current_index = pages.index(current_page)
    
    st.markdown("---")
    st.markdown('<div style="padding: 2rem 0; border-top: 2px solid #e0e0e0;">', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if current_index > 0:
            prev_page = pages[current_index - 1]
            if st.button(f"⬅️ Previous: {prev_page.split(': ')[0]}", use_container_width=True):
                st.session_state.current_page = prev_page
                st.rerun()
    
    with col2:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem;">
            <strong>Lesson {current_index + 1} of {len(pages)}</strong>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        if current_index < len(pages) - 1:
            next_page = pages[current_index + 1]
            if st.button(f"Next: {next_page.split(': ')[0]} ➡️", use_container_width=True):
                st.session_state.current_page = next_page
                st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)


# ==================== INTRODUCTION PAGE ====================
if st.session_state.current_page == "🏠 Introduction":
    st.markdown(INTRODUCTION)
    
    st.markdown('<div class="success-box">', unsafe_allow_html=True)
    st.markdown("""
    ### Ready to Start?
    
    Navigate to the **Data Visualization** section to begin your interactive learning journey!
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    render_navigation_buttons(st.session_state.current_page)


# ==================== DATA VISUALIZATION PAGE ====================
elif st.session_state.current_page == "📊 Data Visualization":
    st.markdown(DATA_VISUALIZATION_PART_1)
    
    # Display the mathematical equations plot
    fig = plot_sine_waves()
    st.pyplot(fig)
    plt.close()
    
    # Display the wave with samples plot (two columns)
    fig_samples = plot_wave_with_samples()
    st.pyplot(fig_samples)
    plt.close()
    
    st.markdown(DATA_VISUALIZATION_PART_2)
    
    st.markdown('<div class="section-header">Generated Data Points</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Controls")
        
        generate_button = st.button("🔄 Generate New Data", type="primary")
        
        if generate_button or not st.session_state.data_generated:
            X_train, X_val, X_test, y_train, y_val, y_test = generate_data()
            st.session_state.X_train = X_train
            st.session_state.X_val = X_val
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_val = y_val
            st.session_state.y_test = y_test
            st.session_state.data_generated = True
            st.session_state.task1_results = None
            st.session_state.task2_results = None
            st.session_state.task3_results = None
        
        if st.session_state.data_generated:
            st.markdown("### Data Info")
            st.markdown(f"""
            **Current Dataset:**
            - Total samples: {len(st.session_state.X_train) + len(st.session_state.X_val) + len(st.session_state.X_test)}
            - Training samples: {len(st.session_state.X_train)}
            - Validation samples: {len(st.session_state.X_val)}
            - Test samples: {len(st.session_state.X_test)}
            """)
            
            st.info("""
            💡 **Tip**: Click the button above to generate new random data!
            """)
    
    with col2:
        pass
    
    # Plot training data
        if st.session_state.data_generated:
            X_train = st.session_state.X_train
            y_train = st.session_state.y_train
            
            fig = plot_data_points(X_train, y_train, title='Training Data Points')
            st.pyplot(fig, use_container_width=True)
            plt.close()
            
            # Also show validation and test data in two columns (full screen width)
            col_val, col_test = st.columns([0.5, 0.5])
            
            with col_val:
                fig_val = plot_data_points(
                    st.session_state.X_val,
                    st.session_state.y_val,
                    title='Validation Data Points'
                )
                st.pyplot(fig_val, use_container_width=True)
                plt.close()
            
            with col_test:
                fig_test = plot_data_points(
                    st.session_state.X_test,
                    st.session_state.y_test,
                    title='Test Data Points'
                )
                st.pyplot(fig_test, use_container_width=True)
                plt.close()
            
            # Add explanatory text about the data split
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.markdown("""
            ### 📊 Data Split Explanation
            
            You will see we generated a total of **1,000 data points**, split as follows:
            
            - **600 points (60%) for Training**: Used to teach the machine learning model the patterns in the data.
            - **200 points (20%) for Validation**: Used during model development to tune hyperparameters and select the best model configuration. The validation set helps us detect overfitting by evaluating how well the model generalizes to unseen data during training.
            - **200 points (20%) for Test**: Used only once at the very end to evaluate the final model's performance. The test set provides an unbiased assessment of how well the model will perform on completely new, unseen data in real-world scenarios.
            
            We will use this random data that you created to train models in the next lesson. It's time to go on to the next lesson! 🚀
            """)
            st.markdown('</div>', unsafe_allow_html=True)
    
    render_navigation_buttons(st.session_state.current_page)


# ==================== TASK 0: BASIC MODEL ====================
elif st.session_state.current_page == "🎯 Task 0: Basic Model":
    st.markdown(TASK_0_CONTENT)
    
    # Ensure data is generated
    X_train, X_val, X_test, y_train, y_val, y_test = ensure_data_generated()
    
    st.markdown('<div class="section-header">Interactive Model Training</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Controls")
        degree = st.slider("Polynomial Degree", min_value=1, max_value=15, value=1, step=1)
        
        train_button = st.button("🚀 Train Model", type="primary")
        
        st.markdown("### Model Info")
        st.markdown(f"""
        **Current Settings:**
        - Polynomial Degree: {degree}
        - Training Samples: {len(X_train)}
        """)
        
        if degree == 1:
            st.warning("⚠️ Degree 1 creates a straight line. This may underfit the wavy data!")
        elif degree >= 10:
            st.warning("⚠️ High degrees may cause overfitting!")
    
    with col2:
        if train_button:
            with st.spinner("Training model..."):
                try:
                    model = PolynomialLogisticRegression(degree=degree)
                    model.fit(X_train, y_train)
                    
                    # Calculate accuracy
                    y_train_pred = model.predict(X_train)
                    train_acc = np.mean(np.equal(y_train_pred, y_train))
                    
                    # Plot decision boundary
                    fig = plot_decision_boundary(
                        model,
                        title=f'Decision Boundary (Degree {degree})',
                        X_train=X_train,
                        y_train=y_train
                    )
                    st.pyplot(fig)
                    plt.close()
                    
                    st.markdown(f"""
                    <div class="info-box">
                    <strong>Training Accuracy:</strong> {train_acc * 100:.2f}%
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if train_acc < 0.7:
                        st.warning("⚠️ Low accuracy! Try increasing the degree.")
                    elif train_acc > 0.9 and degree > 5:
                        st.warning("⚠️ Very high training accuracy with high degree - possible overfitting!")
                    else:
                        st.success("✅ Good accuracy!")
                except Exception as e:
                    st.error(f"❌ Error training model: {str(e)}")
        
        render_navigation_buttons(st.session_state.current_page)


# ==================== TASK 1: MODEL COMPLEXITY ====================
elif st.session_state.current_page == "📈 Task 1: Model Complexity":
    st.markdown(TASK_1_CONTENT)
    
    # Ensure data is generated
    X_train, X_val, X_test, y_train, y_val, y_test = ensure_data_generated()
    
    st.markdown('<div class="section-header">Model Complexity Analysis</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Controls")
        train_all_button = st.button("🚀 Train All Models", type="primary")
        
        st.markdown("### Select Degree to View")
        selected_degree = 5  # Default value
        if st.session_state.task1_results:
            selected_degree = st.selectbox(
                "Choose a degree to visualize:",
                options=st.session_state.task1_results['degrees'],
                index=4  # Default to degree 5 (middle)
            )
        
        st.markdown("### Legend")
        st.markdown("""
        📊 **Training Accuracy**: How well the model fits training data
        📊 **Validation Accuracy**: How well the model generalizes to new data
        """)
        
        st.info("""
        💡 **Tip**: Look for the degree where validation accuracy is highest
        and close to training accuracy. This is the "sweet spot"!
        """)
    
    with col2:
        if train_all_button:
            train_accuracies = []
            val_accuracies = []
            models_dict = {}
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                for i, degree in enumerate(DEGREES_TO_TEST):
                    status_text.text(f"Training degree {degree}...")
                    model = PolynomialLogisticRegression(degree=degree)
                    model.fit(X_train, y_train)
                    
                    # Training accuracy
                    y_train_pred = model.predict(X_train)
                    train_acc = np.mean(np.equal(y_train_pred, y_train))
                    train_accuracies.append(train_acc)
                    
                    # Validation accuracy
                    y_val_pred = model.predict(X_val)
                    val_acc = np.mean(np.equal(y_val_pred, y_val))
                    val_accuracies.append(val_acc)
                    
                    models_dict[degree] = model
                    progress_bar.progress((i + 1) / len(DEGREES_TO_TEST))
                
                status_text.text("Training complete!")
            
                # Store results in session state
                st.session_state.task1_results = {
                    'degrees': DEGREES_TO_TEST,
                    'train_accuracies': train_accuracies,
                    'val_accuracies': val_accuracies,
                    'models': models_dict
                }
                
                # Find best degree
                best_idx = np.argmax(val_accuracies)
                best_degree = DEGREES_TO_TEST[best_idx]
                best_val_acc = val_accuracies[best_idx]
                
                st.markdown(f"""
                <div class="success-box">
                <strong>Best Degree:</strong> {best_degree} (Validation Accuracy: {best_val_acc * 100:.2f}%)
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"❌ Error training models: {str(e)}")
        
        # Show results if available
        if st.session_state.task1_results:
            # Plot accuracy comparison
            fig = plot_accuracy_comparison(
                st.session_state.task1_results['degrees'],
                st.session_state.task1_results['train_accuracies'],
                st.session_state.task1_results['val_accuracies']
            )
            st.pyplot(fig)
            plt.close()
            
            # Show decision boundary for selected degree
            st.markdown("---")
            st.markdown(f"### Decision Boundary for Degree {selected_degree}")
            
            model = st.session_state.task1_results['models'][selected_degree]
            fig = plot_decision_boundary(
                model,
                title=f'Decision Boundary (Degree {selected_degree})',
                X_train=X_train,
                y_train=y_train
            )
            st.pyplot(fig)
            plt.close()
            
            # Show accuracies for selected degree
            idx = st.session_state.task1_results['degrees'].index(selected_degree)
            train_acc = st.session_state.task1_results['train_accuracies'][idx]
            val_acc = st.session_state.task1_results['val_accuracies'][idx]
            
            st.markdown(f"""
            <div class="info-box">
            <strong>Training Accuracy:</strong> {train_acc * 100:.2f}%<br>
            <strong>Validation Accuracy:</strong> {val_acc * 100:.2f}%
            </div>
            """, unsafe_allow_html=True)
            
            # Provide interpretation
            if selected_degree <= 4:
                st.warning("⚠️ **Underfitting**: Model is too simple to capture the pattern.")
            elif selected_degree >= 10:
                st.warning("⚠️ **Overfitting**: Model is too complex and memorizes noise.")
            else:
                st.success("✅ **Good Fit**: Model complexity is well-balanced!")
    
    render_navigation_buttons(st.session_state.current_page)


# ==================== TASK 2: REGULARIZATION ====================
elif st.session_state.current_page == "⚖️ Task 2: Regularization":
    st.markdown(TASK_2_CONTENT)
    
    # Ensure data is generated
    X_train, X_val, X_test, y_train, y_val, y_test = ensure_data_generated()
    
    st.markdown('<div class="section-header">Regularization Experiment</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Controls")
        degree = st.slider("Polynomial Degree", min_value=1, max_value=15, value=5, step=1)
        
        # Logarithmic slider for C
        c_log = st.slider(
            "Regularization Strength (C, log scale)",
            min_value=-10,
            max_value=10,
            value=0,
            step=1
        )
        C = 10 ** c_log
        
        train_button = st.button("🚀 Train Model", type="primary")
        
        st.markdown("### Model Info")
        st.markdown(f"""
        **Current Settings:**
        - Polynomial Degree: {degree}
        - Regularization C: {C:.4f}
        """)
        
        st.markdown("### Understanding C")
        st.markdown("""
        - **Large C** (e.g., 1000): Weak regularization → complex model
        - **Small C** (e.g., 0.001): Strong regularization → simple model
        """)
        
        st.info("""
        💡 **Tip**: Try different C values to see how regularization 
        affects the decision boundary!
        """)
    
    with col2:
        if train_button:
            with st.spinner("Training model..."):
                try:
                    model = PolynomialLogisticRegression(degree=degree, C=C)
                    model.fit(X_train, y_train)
                    
                    # Calculate accuracies
                    y_train_pred = model.predict(X_train)
                    train_acc = np.mean(np.equal(y_train_pred, y_train))
                    
                    y_val_pred = model.predict(X_val)
                    val_acc = np.mean(np.equal(y_val_pred, y_val))
                    
                    # Plot decision boundary
                    fig = plot_decision_boundary(
                        model,
                        title=f'Decision Boundary (Degree {degree}, C={C:.4f})',
                        X_train=X_train,
                        y_train=y_train
                    )
                    st.pyplot(fig)
                    plt.close()
                    
                    st.markdown(f"""
                    <div class="info-box">
                    <strong>Training Accuracy:</strong> {train_acc * 100:.2f}%<br>
                    <strong>Validation Accuracy:</strong> {val_acc * 100:.2f}%
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Interpretation
                    if train_acc > 0.9 and val_acc < 0.8:
                        st.warning("⚠️ **Overfitting**: Training accuracy much higher than validation. Try smaller C (stronger regularization).")
                    elif train_acc < 0.7 and val_acc < 0.7:
                        st.warning("⚠️ **Underfitting**: Both accuracies are low. Try larger C (weaker regularization) or higher degree.")
                    else:
                        st.success("✅ **Good Balance**: Training and validation accuracies are well-matched!")
                except Exception as e:
                    st.error(f"❌ Error training model: {str(e)}")
    
    render_navigation_buttons(st.session_state.current_page)


# ==================== TASK 3: MODEL SELECTION ====================
elif st.session_state.current_page == "🔍 Task 3: Model Selection":
    st.markdown(TASK_3_CONTENT)
    
    # Ensure data is generated
    X_train, X_val, X_test, y_train, y_val, y_test = ensure_data_generated()
    
    st.markdown('<div class="section-header">Grid Search for Best Hyperparameters</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Controls")
        grid_search_button = st.button("🔍 Run Grid Search", type="primary")
        
        st.markdown("### Search Space")
        st.markdown(f"""
        **Degrees:** {GRID_SEARCH_DEGREES}
        **C values:** {C_VALUES_TO_TEST}
        
        Total models: {len(GRID_SEARCH_DEGREES)} × {len(C_VALUES_TO_TEST)} = {len(GRID_SEARCH_DEGREES) * len(C_VALUES_TO_TEST)}
        """)
        
        st.info("""
        💡 **Tip**: Grid search tests all combinations to find 
        the best hyperparameters automatically!
        """)
    
    with col2:
        if grid_search_button:
            best_val_accuracy = 0
            best_degree = 0
            best_C = 0
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            results_text = st.empty()
            
            total_models = len(GRID_SEARCH_DEGREES) * len(C_VALUES_TO_TEST)
            count = 0
            
            try:
                for degree in GRID_SEARCH_DEGREES:
                    for c_val in C_VALUES_TO_TEST:
                        count += 1
                        status_text.text(f"Testing degree {degree}, C={c_val}...")
                        
                        model = PolynomialLogisticRegression(degree=degree, C=c_val)
                        model.fit(X_train, y_train)
                        
                        y_val_pred = model.predict(X_val)
                        val_accuracy = np.mean(np.equal(y_val_pred, y_val))
                        
                        if val_accuracy > best_val_accuracy:
                            best_val_accuracy = val_accuracy
                            best_degree = degree
                            best_C = c_val
                        
                        results_text.text(f"Best so far: Degree {best_degree}, C={best_C}, Val Acc: {best_val_accuracy:.4f}")
                        progress_bar.progress(count / total_models)
                
                status_text.text("Grid search complete!")
                
                final_model = PolynomialLogisticRegression(degree=best_degree, C=best_C)
                final_model.fit(X_train, y_train)
                
                # Evaluate on test set
                y_test_pred = final_model.predict(X_test)
                final_test_accuracy = np.mean(np.equal(y_test_pred, y_test))
                
                # Store results
                st.session_state.task3_results = {
                    'best_degree': best_degree,
                    'best_C': best_C,
                    'best_val_accuracy': best_val_accuracy,
                    'final_test_accuracy': final_test_accuracy,
                    'model': final_model
                }
            except Exception as e:
                st.error(f"❌ Error during grid search: {str(e)}")
        
        # Show results if available
        if st.session_state.task3_results:
            st.markdown("---")
            st.markdown("### Grid Search Results")
            
            st.markdown(f"""
            <div class="success-box">
            <strong>Best Hyperparameters Found:</strong><br>
            • Polynomial Degree: {st.session_state.task3_results['best_degree']}<br>
            • Regularization C: {st.session_state.task3_results['best_C']}<br>
            • Best Validation Accuracy: {st.session_state.task3_results['best_val_accuracy'] * 100:.2f}%<br>
            • Final Test Accuracy: {st.session_state.task3_results['final_test_accuracy'] * 100:.2f}%
            </div>
            """, unsafe_allow_html=True)
            
            # Plot final decision boundary
            st.markdown("---")
            st.markdown("### Final Model Decision Boundary")
            
            fig = plot_decision_boundary(
                st.session_state.task3_results['model'],
                title=f'Final Model (Degree {st.session_state.task3_results["best_degree"]}, C={st.session_state.task3_results["best_C"]})',
                X_train=X_train,
                y_train=y_train
            )
            st.pyplot(fig)
            plt.close()
            
            st.success("🎉 Congratulations! You've completed all tasks!")
    
    render_navigation_buttons(st.session_state.current_page)


# ==================== KEY TAKEAWAYS ====================
elif st.session_state.current_page == "🎓 Key Takeaways":
    st.markdown(KEY_TAKEAWAYS)
    
    st.markdown('<div class="section-header">Quick Reference</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### Underfitting
        - Low degree
        - Low train & val accuracy
        - **Solution**: Increase degree or C
        """)
    
    with col2:
        st.markdown("""
        ### Good Fit
        - Optimal degree & C
        - High train & val accuracy
        - **Goal**: Find this balance!
        """)
    
    with col3:
        st.markdown("""
        ### Overfitting
        - High degree, low C
        - High train, low val accuracy
        - **Solution**: Decrease degree or C
        """)
    
    st.markdown("---")
    
    st.markdown("""
    <div class="success-box" style="text-align: center;">
    <h3>🎓 You've Completed SIRE503 Lab 1!</h3>
    <p>You now understand the fundamentals of logistic regression, 
    model complexity, regularization, and model selection!</p>
    </div>
    """, unsafe_allow_html=True)
    
    render_navigation_buttons(st.session_state.current_page)


# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
<p><strong>SIRE503 Lab 1: Basic ML Concepts</strong></p>
<p>Interactive Learning Application | Based on original Colab notebook</p>
</div>
""", unsafe_allow_html=True)
