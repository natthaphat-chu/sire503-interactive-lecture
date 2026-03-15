# -*- coding: utf-8 -*-
"""Visualization functions for SIRE503 Lab 1"""

import numpy as np
import matplotlib.pyplot as plt
from modules.data_generation import X_MIN_DOMAIN, X_MAX_DOMAIN, Y_MIN_DOMAIN, Y_MAX_DOMAIN


def plot_decision_boundary(classifier, title='', X_train=None, y_train=None):
    """
    Plots the decision boundary of a trained classifier.

    Args:
        classifier: The trained model with a .predict() or .predict_proba() method.
        title (str, optional): A string for the plot title.
        X_train (np.ndarray, optional): Training data features to plot as scatter points.
        y_train (np.ndarray, optional): Training data labels corresponding to X_train.
    
    Returns:
        matplotlib figure object
    """
    x_min = X_MIN_DOMAIN
    x_max = X_MAX_DOMAIN
    y_min = Y_MIN_DOMAIN
    y_max = Y_MAX_DOMAIN
    
    # Create a meshgrid
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                           np.linspace(y_min, y_max, 500))

    # Predict class labels for each point in the meshgrid
    if hasattr(classifier, "predict_proba"):
        Z = classifier.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1]
    else:
        Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])

    # Reshape predictions to match meshgrid dimensions
    Z = Z.reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8, 8))
    # Create a contour plot to visualize the decision boundary
    ax.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdBu)

    # Plot training data points if provided
    if X_train is not None and y_train is not None:
        ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='RdBu', marker='x', s=20)

    # Add title, x-label, and y-label
    ax.set_title(title)
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')

    # Set x and y axis limits
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    # Ensure equal aspect ratio
    ax.set_aspect('equal', adjustable='box')
    
    return fig


def plot_data_points(X, y, title='Data Points'):
    """
    Plot 2D data points colored by their labels.
    
    Args:
        X: Feature matrix of shape (n_samples, 2)
        y: Label vector of shape (n_samples,)
        title: Plot title
    
    Returns:
        matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot samples for Class 0 (Red)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], color='tab:red', label='Class 0', 
               alpha=0.7, edgecolors='w')
    
    # Plot samples for Class 1 (Blue)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], color='tab:blue', label='Class 1', 
               alpha=0.7, edgecolors='w')
    
    ax.set_title(title)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    
    return fig


def plot_accuracy_comparison(degrees, train_accs, val_accs):
    """
    Plot training and validation accuracies vs polynomial degree.
    
    Args:
        degrees: List of polynomial degrees
        train_accs: List of training accuracies
        val_accs: List of validation accuracies
    
    Returns:
        matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(degrees, train_accs, marker='o', label='Training Accuracy')
    ax.plot(degrees, val_accs, marker='o', label='Validation Accuracy')
    ax.set_title('Training and Validation Accuracies vs. Polynomial Degree')
    ax.set_xlabel('Polynomial Degree')
    ax.set_ylabel('Accuracy')
    ax.set_xticks(degrees)
    ax.grid(True)
    ax.legend()
    
    return fig
