# -*- coding: utf-8 -*-
"""Data generation and helper functions for SIRE503 Lab 1"""

import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Constants
PI = np.pi
ROOT2 = np.sqrt(2)

num_samples = 500
X_MIN_DOMAIN = 0
X_MAX_DOMAIN = 3 * PI
Y_MIN_DOMAIN = 0
Y_MAX_DOMAIN = 2 * PI

BOUNDARY_SHARPNESS = 1


def sigmoid(x, a=1):
    """
    Calculates the sigmoid function for any given input,
    which can be a single number, a NumPy array (vector), or a matrix.
    
    Args:
        x: Input value(s)
        a: Slope parameter (default: 1)
    
    Returns:
        Sigmoid of input: 1 / (1 + exp(-a*x))
    """
    return 1 / (1 + np.exp(-a * x))


def cls1_pdf(x, y):
    """
    Probability Density Function for Class 1.
    Uses a sine wave pattern shifted by PI.
    
    Args:
        x: X coordinate(s)
        y: Y coordinate(s)
    
    Returns:
        PDF value(s) for Class 1
    """
    z = (y - PI) - 2 * np.sin(x)
    z = sigmoid(z, BOUNDARY_SHARPNESS)
    return z / 40


def cls2_pdf(x, y):
    """
    Probability Density Function for Class 2.
    Uses a sine wave pattern shifted by PI.
    
    Args:
        x: X coordinate(s)
        y: Y coordinate(s)
    
    Returns:
        PDF value(s) for Class 2
    """
    z = 2 * np.sin(x) - (y - PI)
    z = sigmoid(z, BOUNDARY_SHARPNESS)
    return z / 50


def sample_2d_pdf(pdf, x_min, x_max, y_min, y_max, num_samples, grid_resolution=100):
    """
    Generate 2D samples from a probability density function using rejection sampling.
    
    Args:
        pdf: Probability density function to sample from
        x_min, x_max: Domain bounds for x-axis
        y_min, y_max: Domain bounds for y-axis
        num_samples: Number of samples to generate
        grid_resolution: Resolution for estimating PDF maximum
    
    Returns:
        NumPy array of shape (num_samples, 2) containing sampled points
    """
    # Estimate the maximum value of the PDF within the domain
    x_grid = np.linspace(x_min, x_max, grid_resolution)
    y_grid = np.linspace(y_min, y_max, grid_resolution)
    X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
    Z_grid = pdf(X_grid, Y_grid)
    pdf_max = np.max(Z_grid)

    # Initialize an empty list to store accepted samples
    samples = []

    # Implement rejection sampling loop
    while len(samples) < num_samples:
        # Generate a random x-coordinate
        x_rand = np.random.uniform(x_min, x_max)
        # Generate a random y-coordinate
        y_rand = np.random.uniform(y_min, y_max)
        # Generate a random value u
        u = np.random.uniform(0, pdf_max)

        # If u is less than the pdf value at (x, y), append the (x, y) pair
        if u < pdf(x_rand, y_rand):
            samples.append([x_rand, y_rand])

    # Convert the samples list into a NumPy array and return it
    return np.array(samples)


def generate_data(num_samples=500, random_state=42):
    """
    Generate synthetic 2D classification data and split into train/val/test sets.
    
    Args:
        num_samples: Number of samples per class
        random_state: Random seed for reproducibility
    
    Returns:
        X_train, X_val, X_test: Feature matrices for train, validation, test
        y_train, y_val, y_test: Label vectors for train, validation, test
    """
    # Generate num_samples 2D data points from cls2_pdf (Class 0)
    samples_cls0 = sample_2d_pdf(cls2_pdf, X_MIN_DOMAIN, X_MAX_DOMAIN, 
                                  Y_MIN_DOMAIN, Y_MAX_DOMAIN, num_samples)
    
    # Create labels for samples_cls0 (label 0)
    labels_cls0 = np.zeros(num_samples)

    # Generate num_samples 2D data points from cls1_pdf (Class 1)
    samples_cls1 = sample_2d_pdf(cls1_pdf, X_MIN_DOMAIN, X_MAX_DOMAIN, 
                                  Y_MIN_DOMAIN, Y_MAX_DOMAIN, num_samples)

    # Create labels for samples_cls1 (label 1)
    labels_cls1 = np.ones(num_samples)

    # Concatenate samples to form the feature matrix X
    X = np.vstack((samples_cls0, samples_cls1))

    # Concatenate labels to form the label vector y
    y = np.hstack((labels_cls0, labels_cls1))

    # Split the data into temporary training (80%) and test (20%) sets
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    # Split the temporary training data into final training (75% of temp, 60% of original) 
    # and validation (25% of temp, 20% of original) sets
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=random_state
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def plot_sine_waves():
    """
    Plot the sine wave equations for both classes.
    
    Class 0 (Red): y = π - 2sin(x)
    Class 1 (Blue): y = π + 2sin(x)
    
    Returns:
        matplotlib Figure object
    """
    # Generate x values
    x = np.linspace(0, 3 * np.pi, 500)
    
    # Calculate y values for both classes
    y_class0 = np.pi - 2 * np.sin(x)  # Red
    y_class1 = np.pi + 2 * np.sin(x)  # Blue
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Plot both waves
    ax.plot(x, y_class1, color='blue', linewidth=2, label='Class 1 (Blue): y = π + 2sin(x)')
    ax.plot(x, y_class0, color='red', linewidth=2, label='Class 0 (Red): y = π - 2sin(x)')
    
    # Set labels and title
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Mathematical Equations: Sine Wave Patterns')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Set axis limits to match the data domain
    ax.set_xlim(0, 3 * np.pi)
    ax.set_ylim(0, 2 * np.pi)
    
    return fig


def plot_wave_with_samples():
    """
    Plot the sine wave equations with scattered sample points in two columns
    to visualize how smooth curves become scattered data.
    
    Left column: Blue wave with blue scatter points
    Right column: Red wave with red scatter points
    
    Returns:
        matplotlib Figure object
    """
    # Generate x values for the smooth curves
    x = np.linspace(0, 3 * np.pi, 500)
    
    # Calculate y values for both classes (the smooth curves)
    y_class0_curve = np.pi - 2 * np.sin(x)  # Red curve
    y_class1_curve = np.pi + 2 * np.sin(x)  # Blue curve
    
    # Generate sample points using the PDF functions
    samples_cls0 = sample_2d_pdf(cls2_pdf, X_MIN_DOMAIN, X_MAX_DOMAIN,
                                  Y_MIN_DOMAIN, Y_MAX_DOMAIN, 100)
    samples_cls1 = sample_2d_pdf(cls1_pdf, X_MIN_DOMAIN, X_MAX_DOMAIN,
                                  Y_MIN_DOMAIN, Y_MAX_DOMAIN, 100)
    
    # Create the plot with two subplots (2 columns)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left subplot: Blue wave and blue scatter points
    ax1.plot(x, y_class1_curve, color='blue', linewidth=3,
             label='Wave: y = π + 2sin(x)', alpha=0.8)
    ax1.scatter(samples_cls1[:, 0], samples_cls1[:, 1],
                color='blue', s=30, alpha=0.6, label='Sample Points',
                edgecolors='darkblue', linewidth=0.5)
    ax1.set_xlabel('x', fontsize=11)
    ax1.set_ylabel('y', fontsize=11)
    ax1.set_title('Class 1 (Blue)', fontsize=13, fontweight='bold', color='darkblue')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 3 * np.pi)
    ax1.set_ylim(0, 2 * np.pi)
    ax1.set_xticks([0, np.pi, 2*np.pi, 3*np.pi])
    ax1.set_xticklabels(['0', 'π', '2π', '3π'])
    ax1.set_yticks([0, np.pi, 2*np.pi])
    ax1.set_yticklabels(['0', 'π', '2π'])
    
    # Right subplot: Red wave and red scatter points
    ax2.plot(x, y_class0_curve, color='red', linewidth=3,
             label='Wave: y = π - 2sin(x)', alpha=0.8)
    ax2.scatter(samples_cls0[:, 0], samples_cls0[:, 1],
                color='red', s=30, alpha=0.6, label='Sample Points',
                edgecolors='darkred', linewidth=0.5)
    ax2.set_xlabel('x', fontsize=11)
    ax2.set_ylabel('y', fontsize=11)
    ax2.set_title('Class 0 (Red)', fontsize=13, fontweight='bold', color='darkred')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 3 * np.pi)
    ax2.set_ylim(0, 2 * np.pi)
    ax2.set_xticks([0, np.pi, 2*np.pi, 3*np.pi])
    ax2.set_xticklabels(['0', 'π', '2π', '3π'])
    ax2.set_yticks([0, np.pi, 2*np.pi])
    ax2.set_yticklabels(['0', 'π', '2π'])
    
    plt.tight_layout()
    
    return fig


# Data Visualization content - Part 1 (before the plot)
DATA_VISUALIZATION_PART_1 = """
# Understand Our Data

Before we can learn about logistic regression, we need data for the model to train on. Think of it this way: a machine learning model is like a student, and the data is like practice problems. Without practice problems, the student can't learn!

In real-world situations, we would collect data from experiments, surveys, or measurements. But in this lab, we don't have real data available. So, we'll create our own!

## What is Synthetic Data?

**Synthetic data** means we generate data points ourselves using mathematical functions. We're not measuring anything in the real world—we're creating fake data that follows specific patterns.

## How Do We Generate Data?

We use something called **PDFs** (Probability Density Functions). You might have heard about PDFs in your statistics class during freshman year!

A PDF is a mathematical function that tells us where data points are likely to appear. Think of it like a map that shows where data points want to be. Some areas have high probability (lots of data points appear there), and other areas have low probability (fewer data points appear there).

Here's the simple process we follow:

1. **Define the PDFs**: We set up mathematical functions that describe the shape of our data
2. **Generate points**: We create data points based on these functions
3. **Assign labels**: Each point gets a label (Class 0 or Class 1) based on which pattern it follows

## The Mathematical Equations

For our two classes, we use sine wave patterns:

**Class 0 (Red):**
$$y = \pi - 2\sin(x)$$

**Class 1 (Blue):**
$$y = \pi + 2\sin(x)$$

These two equations create complementary waves—one goes up while the other goes down—creating the overlapping wavy pattern you see in the visualization!
"""

# Data Visualization content - Part 2 (after the plot)
DATA_VISUALIZATION_PART_2 = """
Our data follows a **wavy pattern**:
- **Class 0 (Red)**: Points follow one curve
- **Class 1 (Blue)**: Points follow the opposite curve

The two classes overlap in some areas, which makes it challenging for a model to separate them perfectly—just like real-world data!

## Data Splits

We split our data into three sets:

| Set | Purpose | Percentage |
|-----|---------|------------|
| **Training Set** | For model learning | 60% |
| **Validation Set** | For testing different settings | 20% |
| **Test Set** | For final evaluation | 20% |

This separation helps us evaluate how well our model works on new, unseen data.

## Try It Out!

Click the **Generate New Data** button to create a new random dataset. Each time you click, you'll see a different set of points from the same underlying pattern!
"""

# For backward compatibility, keep the full content as well
DATA_VISUALIZATION_CONTENT = DATA_VISUALIZATION_PART_1 + DATA_VISUALIZATION_PART_2
