# -*- coding: utf-8 -*-
"""Model classes for SIRE503 Lab 1"""

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LogisticRegression


class PolynomialLogisticRegression:
    """
    Logistic Regression with polynomial feature transformation.
    
    This class wraps scikit-learn's LogisticRegression with polynomial features,
    allowing the model to learn non-linear decision boundaries.
    
    Args:
        degree: Polynomial degree for feature transformation
        C: Inverse of regularization strength (smaller = stronger regularization)
        solver: Optimization algorithm (default: 'liblinear')
        random_state: Random seed for reproducibility
        max_iter: Maximum number of iterations for optimization
    """
    
    def __init__(self, degree, C=1e10, solver='liblinear', random_state=42, max_iter=1000):
        self.degree = degree
        self.polynomial_features = PolynomialFeatures(degree=self.degree, include_bias=True)
        self.logistic_regression = LogisticRegression(
            C=C,
            solver=solver,
            random_state=random_state,
            max_iter=max_iter,
            penalty='l2'
        )

    def fit(self, X, y):
        """
        Train the model on the given data.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Label vector of shape (n_samples,)
        
        Returns:
            self (for method chaining)
        """
        X_poly = self.polynomial_features.fit_transform(X)
        self.logistic_regression.fit(X_poly, y)
        return self

    def predict(self, X):
        """
        Predict class labels for samples in X.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
        
        Returns:
            Predicted class labels of shape (n_samples,)
        """
        X_poly = self.polynomial_features.transform(X)
        return self.logistic_regression.predict(X_poly)

    def predict_proba(self, X):
        """
        Predict class probabilities for samples in X.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
        
        Returns:
            Probability estimates of shape (n_samples, 2)
        """
        X_poly = self.polynomial_features.transform(X)
        return self.logistic_regression.predict_proba(X_poly)


# Task 0 content
TASK_0_CONTENT = """
# Training the Model: Learning to Distinguish

Now that we have our synthetic data (the scatter plot above), it is time to teach our model how to distinguish between the two groups—Class 0 (red) and Class 1 (blue). You can think of these features as two different biomarker levels, and the classes as a patient's diagnosis (e.g., healthy vs. at-risk).

In this section, we initialize a model—think of it as a medical student reviewing case files. When you start the training process, the model looks at the historical patient data and their known outcomes (the red and blue dots) to discover the patterns that separate Class 0 from Class 1.

The ultimate goal here is to create a simple decision-maker. Once the model has finished learning, we will draw a **Decision Boundary**. This is a visual line representing the model's logic: anything on one side of the line is predicted as Class 0, and anything on the other is Class 1. For our first step, we are using a **Degree of 1**, which forces the model to draw a perfectly straight line to see how well it separates the data without any complex curves.

---

## What is Logistic Regression?

Despite having "regression" in its name, **Logistic Regression** is actually a *classification* algorithm. It is used to predict the probability that a given input belongs to a specific class (like estimating the probability a patient has a specific condition).

To do this, it uses a mathematical tool called the **Sigmoid Function** to transform any raw input value into a clean, readable probability score between 0 and 1 (or 0% and 100%).

### The Sigmoid Function

$$\\sigma(z) = \\frac{1}{1 + e^{-z}}$$

**Where:**
* **$\\sigma(z)$** is the probability (the output, ranging from 0 to 1).
* **$z$** is the linear combination of the patient's input features: $z = w_0 + w_1x_1 + w_2x_2 + ... + w_nx_n$
* **$w_0, w_1, ..., w_n$** are the weights (the parameters the model learns to prioritize certain features).
* **$x_1, x_2, ..., x_n$** are the input features (e.g., Feature 1 and Feature 2 from our chart).

### The Decision Rule

Just like a doctor using a clinical threshold to make a diagnosis, the model makes a final prediction based on a probability threshold. By default, this is 0.5 (or 50%):

**Predict Class 1 if:** $P(y=1|x) = \\sigma(z) \\geq 0.5$

**Predict Class 0 if:** $P(y=1|x) = \\sigma(z) < 0.5$

**Where:**
* **$\\hat{y}$** is the predicted class (0 or 1).
* **$P(y=1|x)$** is the probability that the input $x$ belongs to Class 1.

---

## Understanding the Decision Boundary

The decision boundary is the exact line (or curve) that separates the two classes. Clinically, you can think of it as the "borderline" case where the model is perfectly split at a 50/50 probability:

$$\\sigma(z) = 0.5$$

Because the mathematical nature of the sigmoid function means that $\\sigma(0) = 0.5$, the decision boundary occurs exactly when our input equation equals zero:

$$z = w_0 + w_1x_1 + w_2x_2 + ... + w_nx_n = 0$$

**What this means in practice:**
* If $z > 0$, then $\\sigma(z) > 0.5$ $\\rightarrow$ Predict **Class 1**
* If $z < 0$, then $\\sigma(z) < 0.5$ $\\rightarrow$ Predict **Class 0**
* If $z = 0$, then $\\sigma(z) = 0.5$ $\\rightarrow$ **Decision Boundary**

---

## What is Polynomial Degree?

Looking at our training data points above, you can see the red and blue dots mix together in a wavy, overlapping pattern. A simple straight line isn't going to separate them well.

The **Polynomial Degree** determines how complex and flexible our decision boundary can be. By transforming our original features into polynomial features, we allow the model to learn non-linear (curved) patterns.

### Polynomial Feature Transformation

For a 2D input with two features $(x_1, x_2)$, the math expands based on the degree:

* **Degree 1 (Linear):** $[1, x_1, x_2]$
    * Creates a straight line: $w_0 + w_1x_1 + w_2x_2 = 0$
* **Degree 2 (Quadratic):** $[1, x_1, x_2, x_1^2, x_1x_2, x_2^2]$
    * Creates a curve with one bend.
* **Degree 3 (Cubic):** $[1, x_1, x_2, x_1^2, x_1x_2, x_2^2, x_1^3, x_1^2x_2, x_1x_2^2, x_2^3]$
    * Creates a curve with two bends.
* **Higher degrees:** Allow for highly complex curves with multiple bends.

---

## The Problem of Underfitting

If we use **Degree 1** on our wavy data, the model is simply too basic to capture the true pattern. In machine learning, this is called **Underfitting**. The model fails to learn the underlying reality because it is too rigid and constrained.

### Characteristics of an Underfit Model:
* **Low Training Accuracy:** The model makes poor predictions even on the historical data it is learning from.
* **Low Validation Accuracy:** The model performs poorly on new, unseen patient data.
* **High Bias:** The model makes strong, overly simplistic assumptions (e.g., "the separation must be a perfectly straight line") that don't match reality.

---

## Try It Out!

Time to put on your researcher hat.

1.  Adjust the **Polynomial Degree** slider below.
2.  Click **Train Model**.
3.  Watch the decision boundary update in real-time on the graph.
4.  Observe how the accuracy scores change with different degrees.
5.  *Notice:* See how a Degree of 1 creates a rigid straight line that completely misses the wavy separation between Class 0 and Class 1!
"""


# Task 1 content
TASK_1_CONTENT = """
# Task 1: Model Complexity and Overfitting/Underfitting


In the previous Task 0, we forced the model to use a **Degree 1**, which resulted in a perfectly straight line. If you look at that plot, you can see the problem: a straight line cannot separate our wavy data very well. It's too simple to capture the actual pattern of our red and blue crosses. This is what we call **Underfitting**.

In this section, we are going to give the model more flexibility by increasing the degree. This allows the model to draw curves instead of just straight lines. To find out which setting works best, we use a for loop.

As we run this loop, we will track the accuracy for each degree both training and validating dataset. Our goal is to find the most suitable degree, the one that is complex enough to follow the wavy pattern accurately but not so complex that it starts **overfitting** (getting distracted by random noise).

## Understanding Model Complexity

### The Fundamental Tradeoff

$$\\text{Total Error} = \\text{Bias}^2 + \\text{Variance} + \\text{Irreducible Error}$$

Where:
- **Bias²**: Error from overly simple assumptions (underfitting)
- **Variance**: Error from sensitivity to small fluctuations in training data (overfitting)
- **Irreducible Error**: Noise in the data that cannot be eliminated

### The Three Regimes

#### 1. Underfitting (Low Degree) - High Bias, Low Variance

**Symptoms:**
- Low training accuracy (model can't even learn from training data)
- Low validation accuracy (model performs poorly on new data)
- Both accuracies are close to each other (but both are low!)

**Mathematical Explanation:**
The model is too simple to capture the true underlying function $f(x)$:

$$\\hat{f}(x) \\approx w_0 + w_1x_1 + w_2x_2$$

For our wavy data, this linear approximation is a poor fit.

**Degrees 1-4**: The model can't follow the wavy boundary

#### 2. Good Fit (Optimal Degree) - Low Bias, Low Variance

**Symptoms:**
- High training accuracy (model learns well from training data)
- High validation accuracy (model generalizes to new data)
- Both accuracies are close to each other (no significant gap)

**Mathematical Explanation:**
The model complexity matches the data's true pattern:

$$\\hat{f}(x) \\approx w_0 + \\sum_{i=1}^d w_i \\phi_i(x)$$

Where $\\phi_i(x)$ are polynomial features and $d$ is the optimal degree.

**Degree 5**: The sweet spot for our dataset!

#### 3. Overfitting (High Degree) - Low Bias, High Variance

**Symptoms:**
- Very high training accuracy (model memorizes training data perfectly)
- LOW validation accuracy (model fails on new data)
- Large gap between training and validation accuracy

**Mathematical Explanation:**
The model is too complex and memorizes noise instead of the pattern:

$$\\hat{f}(x) = \\sum_{i=1}^{D} w_i \\phi_i(x) + \\epsilon$$

Where $D$ is too large and $\\epsilon$ represents noise that shouldn't be learned.

**Degrees 7-15**: The model creates wild curves that don't generalize

## Accuracy Formula

$$\\text{Accuracy} = \\frac{\\text{Number of Correct Predictions}}{\\text{Total Number of Predictions}} = \\frac{\\sum_{i=1}^{n} I(y_i = \\hat{y}_i)}{n}$$

Where $I$ is the indicator function (1 if prediction is correct, 0 otherwise).

## Try It Out!

1. Click **Train All Models** to test all degrees
2. Look at the accuracy chart to find the optimal degree
3. Select a specific degree to see its decision boundary
4. Compare underfitting (low degree) vs overfitting (high degree)
5. Notice the gap between training and validation accuracy as degree increases
"""


# Task 2 content
# Task 2 content
TASK_2_CONTENT = """
# Task 2: Regularization

Since we explored different degrees in our PolynomialLogisticRegression model, we discovered that higher degrees can capture complex patterns but often lead to overfitting. The decision boundaries become highly erratic, squiggling wildly to capture single outlier points.

In mathematics, an erratic curve is caused by having very large weights (coefficients) attached to your features. **Regularization** is a technique that penalizes the model for having extremely large weights, forcing it to draw smoother, more generalizable boundaries.

## Understand Loss

During training, the model tries to minimize its Loss (Prediction loss). Regularization changes how this score is calculated:

$$\\text{Total Loss} = \\text{Prediction Error} + \\text{Complexity Penalty}$$

### 1. Prediction Error (Cross-Entropy Loss)
This is simply the **Training Error**. It measures how often the model makes the wrong prediction on the training data compare to ground truth. Without regularization, the model cares *only* about this, which leads to overfitting as it tries to draw wild shapes just to get a perfect score on the training set.

### 2. Complexity Penalty (L2 Regularization)
This term adds a mathematical penalty for every large weight the model uses:

$$\\text{Penalty} = \\lambda \\times (w_1^2 + w_2^2 + ... + w_n^2)$$

By adding the size of the weights to the total error score, the model is forced to balance making accurate predictions with keeping its mathematical formula simple and smooth.

## The C Parameter (Inverse Regularization)

In Scikit-Learn (the Python library we are using), we adjust regularization using a parameter called **C**. **C is the exact inverse of the penalty strength ($\\lambda$).** This can be slightly counter-intuitive at first:
* **Small C (e.g., 0.001):** Strong penalty. The model is forced to keep weights very small. The boundary becomes very simple, smooth, and conservative (risks underfitting).
* **Large C (e.g., 1000):** Weak penalty. The model is allowed to use large weights. The boundary becomes highly flexible and squiggly (risks overfitting).

## Visualizing the Impact

Imagine a model trying to predict an outcome based on a feature ($x$).

**Without Regularization (Overfit, Large C):**
$$y = 0.5x + \\mathbf{500}x^2 - \\mathbf{1000}x^3$$
Because the weights (500, -1000) are so large, a tiny change in the input causes the predicted output to swing wildly. The model is overreacting to noise.

**With Regularization (Good Fit, Small C):**
$$y = 0.5x + \\mathbf{0.001}x^2 - \\mathbf{0.0002}x^3$$
Regularization forced the high-degree terms to have very small weights, effectively "muting" their influence. The resulting curve is smooth, stable, and generalizes well to new data.

## Try It Out!

1. Select a relatively high polynomial degree (we recommend 5 or 8).
2. Adjust the **Regularization Strength (C)** slider.
3. Click **Train Model** and observe the decision boundary.
4. Notice how a very small C value smooths out the boundary completely.
5. Notice how a large C value allows the boundary to wrap tightly around individual outlier dots.
"""


# Task 3 content
TASK_3_CONTENT = """
# Task 3: Model Selection Using Validation Set

With varying of degree and regularization. We want to select pair of degree and regularization that have highest accuracy. Instead of manually testing different values for the polynomial degree and regularization strength one by one, we can use a systematic search to find the most effective model.

**Finding the Best Hyperparameters**

To do this, we perform a grid search (a simple loop) over various combinations of polynomial degrees and regularization strengths ($C$). We follow these steps:

1. **Systematic Search**: We loop through different combinations of degrees and regularization values using the training set.
2. **Validation**: For each combination, we evaluate the model's performance on the validation set to identify which pair yields the highest accuracy.
3. **Final Training**: Once the best hyperparameters are found, we train a final Logistic Regression model using that specific combination on the combined training and validation data.
4. **Test Evaluation**: Finally, we evaluate this optimized model on the unseen **test set** to see how it performs in the real world.

## What are Hyperparameters?

Hyperparameters are settings that we choose **BEFORE** training the model. They are **NOT** learned from the data during training.

### Hyperparameters vs. Parameters

| Type | Description | Example | When Set |
|------|-------------|---------|---------|
| **Hyperparameters** | Settings that control model structure and training | Polynomial Degree, Regularization C | BEFORE training |
| **Parameters** | Values learned from data during training | Weights $w_j$, Bias $w_0$ | DURING training |

### Our Hyperparameters

- **Polynomial Degree ($d$)**: How complex the decision boundary can be
  - Controls the number of polynomial features: $\\binom{d+2}{2}$ for 2D input
  
- **Regularization Strength ($C$)**: How much we penalize complex models
  - Inverse of $\\lambda$: $C = \\frac{1}{\\lambda}$
  - Controls the tradeoff between fitting data and keeping weights small

## The Model Selection Process

### Step 1: Define the Search Space

We test multiple values for each hyperparameter:

$$\\mathcal{D} = \\{1, 2, 3, 4, 5, 8, 10, 15\\}$$
$$\\mathcal{C} = \\{0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000\\}$$

Total combinations: $|\\mathcal{D}| \\times |\\mathcal{C}| = 8 \\times 8 = 64$ models!

### Step 2: Grid Search with Validation

For each combination $(d, c) \\in \\mathcal{D} \\times \\mathcal{C}$:

1. **Train**: $\\text{Model}_{d,c} \\leftarrow \\text{Train}(X_{\\text{train}}, y_{\\text{train}}, d, c)$
2. **Validate**: $\\text{Acc}_{\\text{val}}(d, c) \\leftarrow \\text{Accuracy}(\\text{Model}_{d,c}, X_{\\text{val}}, y_{\\text{val}})$
3. **Track**: Keep track of the best combination

$$\\text{Best }(d^*, c^*) = \\arg\\max_{d,c} \\text{Acc}_{\\text{val}}(d, c)$$

### Step 3: Final Training

Once we find the best hyperparameters $(d^*, c^*)$, we train a final model on the combined training and validation data:

$$X_{\\text{combined}} = X_{\\text{train}} \\cup X_{\\text{val}}$$
$$y_{\\text{combined}} = y_{\\text{train}} \\cup y_{\\text{val}}$$

$$\\text{Model}_{\\text{final}} \\leftarrow \\text{Train}(X_{\\text{combined}}, y_{\\text{combined}}, d^*, c^*)$$

**Why combine training and validation?**
- More training data = better model
- We've already used validation for selection, so it's safe to use for training now

### Step 4: Test Evaluation

Finally, we evaluate the final model on the **unseen test set**:

$$\\text{Acc}_{\\text{test}} = \\text{Accuracy}(\\text{Model}_{\\text{final}}, X_{\\text{test}}, y_{\\text{test}})$$

This gives us the **true** measure of how well our model will perform on new, unseen data.

## Accuracy Formula

$$\\text{Accuracy} = \\frac{\\text{Number of Correct Predictions}}{\\text{Total Number of Predictions}} = \\frac{\\sum_{i=1}^{n} I(y_i = \\hat{y}_i)}{n}$$

Where:
- $I$ is the indicator function: $I(\\text{condition}) = \\begin{cases} 1 & \\text{if condition is true} \\\\ 0 & \\text{otherwise} \\end{cases}$
- $y_i$: True label
- $\\hat{y}_i$: Predicted label
- $n$: Number of samples

## Why Not Use the Test Set for Selection?

This is a critical concept! The test set is only for **final evaluation**.

### The Problem with Using Test Set for Selection

If we use the test set to select hyperparameters, we would be "cheating." By making model decisions based on the final test results, the model indirectly learns the answers to the test. If we do this, we no longer have a reliable way to evaluate how the model will perform on truly unseen data. 

**The Incorrect Workflow:**
1. Train on the Training Set.
2. Evaluate on the Test Set.
3. Pick the best hyperparameters based on those test scores.

### The Correct Approach

To prevent data leakage, we must use an intermediate **Validation Set** to tune our parameters, keeping the Test Set completely locked away until the very end.

**The Correct Workflow:**
1. Train multiple models on the Training Set.
2. Evaluate them on the Validation Set to select the best hyperparameters.
3. Train one final model using the combined Training and Validation data.
4. Evaluate this final model on the Test Set (only once!).

### Data Flow Summary

* **Training Data (60%)**: Used by the model to learn weights and establish boundaries.
* **Validation Data (20%)**: Used by the researcher to select the best hyperparameters (degree and C).
* **Test Data (20%)**: Kept hidden and used strictly for the final evaluation to score the model's real-world accuracy.

## The Complete Machine Learning Workflow

1. **Generate Data** → $(X, y)$
2. **Split Data** → $(X_{\\text{train}}, y_{\\text{train}}), (X_{\\text{val}}, y_{\\text{val}}), (X_{\\text{test}}, y_{\\text{test}})$
3. **Grid Search** → Find best $(d^*, c^*) = \\arg\\max \\text{Acc}_{\\text{val}}(d, c)$
4. **Final Training** → $\\text{Model}_{\\text{final}} = \\text{Train}(X_{\\text{combined}}, y_{\\text{combined}}, d^*, c^*)$
5. **Test Evaluation** → $\\text{Acc}_{\\text{test}} = \\text{Accuracy}(\\text{Model}_{\\text{final}}, X_{\\text{test}}, y_{\\text{test}})$

## Try It Out!

1. Click **Run Grid Search** to find the best hyperparameters
2. See the best degree and C value displayed
3. View the final model's test accuracy
4. Compare with your manual exploration from Tasks 1 and 2
5. Notice how the systematic search finds the optimal combination automatically!
"""