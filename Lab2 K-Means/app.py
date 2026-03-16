"""
K-Means Clustering Explorer
An interactive Streamlit application to explore K-Means clustering algorithm
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
import seaborn as sns

# Set page configuration
st.set_page_config(
    page_title="SIRE503 Lab 2: K-Means Clustering Explorer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# K-MEANS ALGORITHM IMPLEMENTATION
# ============================================================================

def euclidean_distance(point1, point2):
    """
    Calculate the Euclidean distance between two points.
    
    Formula: sqrt(sum((x2-x1)^2))
    """
    return np.sqrt(np.sum((point2 - point1) ** 2))


def initialize_centroids(data, k, method='k-means++', random_state=None):
    """
    Initialize centroids using the specified method.
    
    Parameters:
    -----------
    data : array-like
        The input data
    k : int
        Number of clusters
    method : str
        'k-means++' or 'random'
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    centroids : array-like
        Initial centroid positions
    """
    np.random.seed(random_state)
    
    # Validate k value
    n_samples = len(data)
    if k > n_samples:
        raise ValueError(f"Number of clusters (k={k}) cannot exceed number of data points (n={n_samples}).")
    
    if k <= 0:
        raise ValueError(f"Number of clusters (k={k}) must be positive.")
    
    if method == 'random':
        # Pick k random data points as centroids
        indices = np.random.choice(n_samples, k, replace=False)
        return data[indices].copy()
    
    elif method == 'k-means++':
        # K-Means++ initialization
        centroids = []
        
        # First centroid: choose randomly
        first_idx = np.random.randint(n_samples)
        centroids.append(data[first_idx])
        
        # Choose remaining centroids
        for i in range(1, k):
            # Calculate distances to nearest centroid
            distances = []
            for point in data:
                min_dist = min(euclidean_distance(point, c) for c in centroids)
                distances.append(min_dist ** 2)
            
            distances = np.array(distances)
            
            # Choose next centroid with probability proportional to distance^2
            probabilities = distances / np.sum(distances)
            next_idx = np.random.choice(n_samples, p=probabilities)
            centroids.append(data[next_idx])
        
        return np.array(centroids)
    
    else:
        raise ValueError(f"Unknown initialization method: {method}")


def assign_clusters(data, centroids):
    """
    Assign each data point to the nearest centroid.
    
    Returns:
    --------
    assignments : array-like
        Cluster assignment for each point
    distances : array-like
        Distance to assigned centroid for each point
    """
    assignments = np.zeros(len(data), dtype=int)
    distances = np.zeros(len(data))
    
    for i, point in enumerate(data):
        # Calculate distance to each centroid
        dists = [euclidean_distance(point, centroid) for centroid in centroids]
        assignments[i] = np.argmin(dists)
        distances[i] = np.min(dists)
    
    return assignments, distances


def update_centroids(data, assignments, k):
    """
    Update centroids to the mean of assigned points.
    
    Returns:
    --------
    new_centroids : array-like
        Updated centroid positions
    """
    new_centroids = []
    
    for cluster_id in range(k):
        # Get all points assigned to this cluster
        cluster_points = data[assignments == cluster_id]
        
        if len(cluster_points) > 0:
            # Calculate mean of points
            new_centroid = np.mean(cluster_points, axis=0)
        else:
            # If cluster is empty, keep old centroid (or reinitialize)
            # For simplicity, we'll handle this in the main algorithm
            new_centroid = None
        
        new_centroids.append(new_centroid)
    
    return np.array(new_centroids)


def calculate_wcss(data, centroids, assignments):
    """
    Calculate Within-Cluster Sum of Squares (WCSS).
    
    WCSS = sum of squared distances from each point to its centroid
    Also known as 'inertia' in scikit-learn.
    """
    wcss = 0.0
    
    for cluster_id, centroid in enumerate(centroids):
        cluster_points = data[assignments == cluster_id]
        
        for point in cluster_points:
            wcss += euclidean_distance(point, centroid) ** 2
    
    return wcss


def kmeans(data, k=3, max_iter=300, init_method='k-means++', random_state=None, tol=1e-4):
    """
    Complete K-Means clustering algorithm.
    
    Parameters:
    -----------
    data : array-like
        Input data
    k : int
        Number of clusters
    max_iter : int
        Maximum number of iterations
    init_method : str
        'k-means++' or 'random'
    random_state : int
        Random seed
    tol : float
        Convergence tolerance (minimum centroid movement)
    
    Returns:
    --------
    dict with:
        - centroids: Final centroid positions
        - assignments: Final cluster assignments
        - wcss: Final WCSS value
        - iterations: Number of iterations run
        - converged: Whether algorithm converged
        - centroids_history: List of centroids at each iteration
        - wcss_history: List of WCSS values at each iteration
        - movement_history: List of centroid movement distances
    """
    # Initialize centroids
    centroids = initialize_centroids(data, k, init_method, random_state)
    
    # History tracking
    centroids_history = [centroids.copy()]
    wcss_history = []
    movement_history = []
    
    # Initial assignment
    assignments, _ = assign_clusters(data, centroids)
    wcss = calculate_wcss(data, centroids, assignments)
    wcss_history.append(wcss)
    
    # Main loop
    converged = False
    for iteration in range(max_iter):
        # Update centroids
        new_centroids = update_centroids(data, assignments, k)
        
        # Handle empty clusters
        for i in range(k):
            if new_centroids[i] is None:
                # Reinitialize empty cluster to a random point
                new_centroids[i] = data[np.random.randint(len(data))]
        
        # Check for convergence
        movement = np.sum([euclidean_distance(centroids[i], new_centroids[i]) for i in range(k)])
        movement_history.append(movement)
        
        if movement < tol:
            converged = True
            break
        
        # Update centroids
        centroids = new_centroids
        centroids_history.append(centroids.copy())
        
        # Reassign points
        assignments, _ = assign_clusters(data, centroids)
        
        # Calculate new WCSS
        wcss = calculate_wcss(data, centroids, assignments)
        wcss_history.append(wcss)
    
    # Final update
    centroids_history.append(centroids.copy())
    
    return {
        'centroids': centroids,
        'assignments': assignments,
        'wcss': wcss,
        'iterations': iteration + 1,
        'converged': converged,
        'centroids_history': centroids_history,
        'wcss_history': wcss_history,
        'movement_history': movement_history
    }


# ============================================================================
# CACHED DATA GENERATION FUNCTIONS
# ============================================================================

@st.cache_data
def generate_synthetic_data(n_samples, n_features, n_clusters, random_state):
    """
    Generate synthetic data using make_blobs.
    """
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        random_state=random_state,
        cluster_std=2.0
    )
    
    # Create DataFrame
    feature_names = [f'Feature_{i+1}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    
    return df, y


@st.cache_data
def run_elbow_method(data, k_range, max_iter, init_method, random_state):
    """
    Run K-Means for multiple k values to find the optimal number of clusters.
    """
    wcss_values = []
    
    for k in k_range:
        result = kmeans(
            data.values,
            k=k,
            max_iter=max_iter,
            init_method=init_method,
            random_state=random_state
        )
        wcss_values.append(result['wcss'])
    
    return wcss_values


def find_elbow_point(k_range, wcss_values):
    """
    Find the elbow point using the second derivative method.
    """
    if len(wcss_values) < 3:
        return k_range[0]
    
    # Calculate second derivative (rate of change of rate of change)
    second_derivative = np.diff(np.diff(wcss_values))
    
    # Find the point with maximum negative second derivative
    elbow_idx = np.argmin(second_derivative) + 1
    
    if elbow_idx < len(k_range):
        return k_range[elbow_idx]
    else:
        return k_range[-1]


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_feature_distributions(data):
    """
    Plot distribution of each feature.
    """
    fig, axes = plt.subplots(1, min(len(data.columns), 4), figsize=(12, 3))
    
    if len(data.columns) == 1:
        axes = [axes]
    
    for i, col in enumerate(data.columns[:4]):
        axes[i].hist(data[col], bins=30, alpha=0.7, edgecolor='black')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')
        axes[i].set_title(f'{col} Distribution')
    
    plt.tight_layout()
    return fig


def plot_initial_centroids(data, centroids):
    """
    Plot data with initial centroid positions.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(centroids)))
    
    # Plot data points
    if data.shape[1] >= 2:
        ax.scatter(data.iloc[:, 0], data.iloc[:, 1], alpha=0.4, s=50, c='gray', label='Data Points')
        
        # Plot centroids
        for i, centroid in enumerate(centroids):
            ax.scatter(centroid[0], centroid[1], s=300, c=[colors[i]], 
                      edgecolor='black', linewidth=2, marker='X', zorder=10,
                      label=f'Centroid {i+1}')
        
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
    else:
        ax.scatter(data.iloc[:, 0], np.zeros(len(data)), alpha=0.4, s=50, c='gray', label='Data Points')
        
        for i, centroid in enumerate(centroids):
            ax.scatter(centroid[0], 0, s=300, c=[colors[i]], 
                      edgecolor='black', linewidth=2, marker='X', zorder=10,
                      label=f'Centroid {i+1}')
        
        ax.set_xlabel('Feature 1')
        ax.set_yticks([])
    
    ax.set_title('Initial Centroid Positions')
    ax.legend()
    plt.tight_layout()
    return fig


def plot_assignments(data, centroids, assignments):
    """
    Plot data colored by cluster assignments.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(centroids)))
    
    if data.shape[1] >= 2:
        # Plot data points colored by cluster
        for i in range(len(centroids)):
            cluster_points = data[assignments == i]
            if len(cluster_points) > 0:
                ax.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], 
                          alpha=0.6, s=50, c=[colors[i]], label=f'Cluster {i+1}')
        
        # Plot centroids
        for i, centroid in enumerate(centroids):
            ax.scatter(centroid[0], centroid[1], s=300, c=[colors[i]], 
                      edgecolor='black', linewidth=2, marker='X', zorder=10)
        
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
    else:
        for i in range(len(centroids)):
            cluster_points = data[assignments == i]
            if len(cluster_points) > 0:
                ax.scatter(cluster_points.iloc[:, 0], np.zeros(len(cluster_points)), 
                          alpha=0.6, s=50, c=[colors[i]], label=f'Cluster {i+1}')
        
        for i, centroid in enumerate(centroids):
            ax.scatter(centroid[0], 0, s=300, c=[colors[i]], 
                      edgecolor='black', linewidth=2, marker='X', zorder=10)
        
        ax.set_xlabel('Feature 1')
        ax.set_yticks([])
    
    ax.set_title('Cluster Assignments')
    ax.legend()
    plt.tight_layout()
    return fig


def plot_centroid_updates(data, centroids_history):
    """
    Plot the path of centroid movement.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(centroids_history[0])))
    
    if data.shape[1] >= 2:
        ax.scatter(data.iloc[:, 0], data.iloc[:, 1], alpha=0.2, s=30, c='gray')
        
        # Plot centroid paths
        for cluster_idx in range(len(centroids_history[0])):
            path = [centroids[cluster_idx] for centroids in centroids_history]
            path = np.array(path)
            
            ax.plot(path[:, 0], path[:, 1], 'o-', c=colors[cluster_idx], 
                   linewidth=2, markersize=8, alpha=0.7, label=f'Centroid {cluster_idx+1}')
        
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
    else:
        ax.scatter(data.iloc[:, 0], np.zeros(len(data)), alpha=0.2, s=30, c='gray')
        
        for cluster_idx in range(len(centroids_history[0])):
            path = [centroids[cluster_idx] for centroids in centroids_history]
            path = np.array(path)
            
            ax.plot(path[:, 0], np.zeros(len(path)), 'o-', c=colors[cluster_idx], 
                   linewidth=2, markersize=8, alpha=0.7, label=f'Centroid {cluster_idx+1}')
        
        ax.set_xlabel('Feature 1')
        ax.set_yticks([])
    
    ax.set_title('Centroid Movement During Iterations')
    ax.legend()
    plt.tight_layout()
    return fig


def plot_iteration(data, centroids, assignments, show_path=True):
    """
    Plot a single iteration's state.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(centroids)))
    
    if data.shape[1] >= 2:
        # Plot data points
        for i in range(len(centroids)):
            cluster_points = data[assignments == i]
            if len(cluster_points) > 0:
                ax.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], 
                          alpha=0.5, s=50, c=[colors[i]])
        
        # Plot centroids
        for i, centroid in enumerate(centroids):
            ax.scatter(centroid[0], centroid[1], s=300, c=[colors[i]], 
                      edgecolor='black', linewidth=2, marker='X', zorder=10)
        
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
    else:
        for i in range(len(centroids)):
            cluster_points = data[assignments == i]
            if len(cluster_points) > 0:
                ax.scatter(cluster_points.iloc[:, 0], np.zeros(len(cluster_points)), 
                          alpha=0.5, s=50, c=[colors[i]])
        
        for i, centroid in enumerate(centroids):
            ax.scatter(centroid[0], 0, s=300, c=[colors[i]], 
                      edgecolor='black', linewidth=2, marker='X', zorder=10)
        
        ax.set_xlabel('Feature 1')
        ax.set_yticks([])
    
    ax.set_title('Current Iteration')
    plt.tight_layout()
    return fig


def plot_convergence(wcss_history, movement_history):
    """
    Plot WCSS and centroid movement over iterations.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # WCSS plot
    ax1.plot(range(len(wcss_history)), wcss_history, 'b-o', linewidth=2, markersize=6)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('WCSS (Inertia)')
    ax1.set_title('WCSS Reduction Over Iterations')
    ax1.grid(True, alpha=0.3)
    
    # Movement plot
    ax2.plot(range(len(movement_history)), movement_history, 'r-o', linewidth=2, markersize=6)
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Total Centroid Movement')
    ax2.set_title('Centroid Movement Over Iterations')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_elbow_method(k_range, wcss_values, elbow_k=None):
    """
    Plot WCSS vs k to find the elbow point.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(k_range, wcss_values, 'b-o', linewidth=2, markersize=8, label='WCSS')
    
    if elbow_k is not None:
        idx = list(k_range).index(elbow_k)
        ax.axvline(x=elbow_k, color='r', linestyle='--', linewidth=2, label=f'Elbow at k={elbow_k}')
        ax.scatter([elbow_k], [wcss_values[idx]], s=200, c='red', zorder=10)
    
    ax.set_xlabel('Number of Clusters (k)')
    ax.set_ylabel('WCSS (Within-Cluster Sum of Squares)')
    ax.set_title('Elbow Method: Finding Optimal k')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    return fig


def plot_final_clusters(data, centroids, assignments, show_centroid_path=False, centroids_history=None):
    """
    Plot the final clustering result.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(centroids)))
    
    if data.shape[1] >= 2:
        # Plot data points
        for i in range(len(centroids)):
            cluster_points = data[assignments == i]
            if len(cluster_points) > 0:
                ax.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], 
                          alpha=0.6, s=60, c=[colors[i]], label=f'Cluster {i+1}', edgecolors='white', linewidth=0.5)
        
        # Plot centroids
        for i, centroid in enumerate(centroids):
            ax.scatter(centroid[0], centroid[1], s=400, c=[colors[i]], 
                      edgecolor='black', linewidth=3, marker='X', zorder=10,
                      label=f'Centroid {i+1}')
        
        # Plot centroid paths if enabled
        if show_centroid_path and centroids_history is not None:
            for cluster_idx in range(len(centroids)):
                path = [centroids[cluster_idx] for centroids in centroids_history]
                path = np.array(path)
                ax.plot(path[:, 0], path[:, 1], '--', c=colors[cluster_idx], 
                       linewidth=1.5, alpha=0.6)
        
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
    else:
        for i in range(len(centroids)):
            cluster_points = data[assignments == i]
            if len(cluster_points) > 0:
                ax.scatter(cluster_points.iloc[:, 0], np.zeros(len(cluster_points)), 
                          alpha=0.6, s=60, c=[colors[i]], label=f'Cluster {i+1}', edgecolors='white', linewidth=0.5)
        
        for i, centroid in enumerate(centroids):
            ax.scatter(centroid[0], 0, s=400, c=[colors[i]], 
                      edgecolor='black', linewidth=3, marker='X', zorder=10,
                      label=f'Centroid {i+1}')
        
        ax.set_xlabel('Feature 1')
        ax.set_yticks([])
    
    ax.set_title('Final Clustering Result')
    ax.legend()
    plt.tight_layout()
    return fig


def plot_cluster_sizes(assignments):
    """
    Plot the distribution of cluster sizes.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    unique_clusters, counts = np.unique(assignments, return_counts=True)
    
    bars = ax.bar(unique_clusters + 1, counts, alpha=0.7, edgecolor='black')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}',
               ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Cluster Number')
    ax.set_ylabel('Number of Points')
    ax.set_title('Cluster Size Distribution')
    ax.set_xticks(unique_clusters + 1)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    return fig


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    # Initialize session state
    tab_options = ["Data & Config", "Step-by-Step", "Elbow Method", "Results"]
    if 'active_tab' not in st.session_state or st.session_state.active_tab not in tab_options:
        st.session_state.active_tab = "Data & Config"
    if 'iteration_slider' not in st.session_state:
        st.session_state.iteration_slider = 0
    if 'max_iter_shown_prev' not in st.session_state:
        st.session_state.max_iter_shown_prev = -1
    if 'results' not in st.session_state:
        st.session_state.results = None
    
    # Title and description
    st.title("🎯 SIRE503 Lab 2: K-Means Clustering Explorer")
    st.markdown("""
    Explore the K-Means clustering algorithm interactively. Upload your data or generate synthetic data, 
    adjust parameters, and watch the algorithm learn cluster patterns in real-time.
    """)
    
    st.info("""
    💡 **Quick Start:** 
    1. Use synthetic data or upload your CSV
    2. Set number of clusters (k) and other parameters
    3. Click "Run K-Means Clustering"
    4. Explore results across tabs!
    """)
    
    # ============================================================================
    # SIDEBAR CONTROLS
    # ============================================================================
    
    # Random state (needed for both data generation and algorithm)
    random_state = st.sidebar.number_input(
        "Random State",
        min_value=0,
        max_value=9999,
        value=42,
        step=1,
        help="Seed for reproducibility. Same value = same results"
    )
    
    st.sidebar.markdown("---")
    
    # ========================================================================
    # Data Source Selection
    # ========================================================================
    
    st.sidebar.header("📊 Data Source")
    
    data_source = st.sidebar.radio(
        "Choose Data Source",
        options=["Synthetic Data", "Upload CSV"],
        index=0
    )
    
    data = None
    true_labels = None
    
    if data_source == "Synthetic Data":
        st.sidebar.subheader("Synthetic Data Parameters")
        
        n_samples = st.sidebar.slider(
            "Number of Samples",
            min_value=100,
            max_value=1000,
            value=300,
            step=50,
            help="Total number of data points to generate"
        )
        
        n_features = st.sidebar.number_input(
            "Number of Features",
            min_value=2,
            max_value=2,
            value=2,
            step=1,
            disabled=True,
            help="Fixed at 2 for 2D visualization"
        )
        
        n_clusters_synthetic = st.sidebar.slider(
            "True Number of Clusters (for generation)",
            min_value=2,
            max_value=10,
            value=3,
            step=1,
            help="Actual clusters in synthetic data (may differ from k)"
        )
        
        # Generate synthetic data
        data, true_labels = generate_synthetic_data(n_samples, n_features, n_clusters_synthetic, random_state)
        
    else:  # Upload CSV
        st.sidebar.subheader("Upload Your Data")
        
        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV file",
            type=["csv"],
            help="CSV with numeric features"
        )
        
        if uploaded_file:
            try:
                data = pd.read_csv(uploaded_file)
                st.sidebar.success("File uploaded successfully!")
                st.sidebar.info("Data should have numeric columns")
            except Exception as e:
                st.sidebar.error(f"Error loading file: {e}")
    
    # ========================================================================
    # Algorithm Parameters
    # ========================================================================
    
    st.sidebar.header("🎛️ Algorithm Parameters")
    
    # Number of clusters (k)
    k = st.sidebar.slider(
        "Number of Clusters (k)",
        min_value=2,
        max_value=10,
        value=3,
        step=1,
        help="How many groups to divide your data into"
    )
    
    # Maximum iterations
    max_iter = st.sidebar.number_input(
        "Maximum Iterations",
        min_value=1,
        max_value=1000,
        value=300,
        step=10,
        help="How many times to repeat the algorithm. Most converge in 10-100."
    )
    
    # Initialization method
    init_method = st.sidebar.selectbox(
        "Initialization Method",
        options=["k-means++", "random"],
        index=0,
        help="How to place initial centroids. K-Means++ is recommended"
    )
    
    # ========================================================================
    # Visualization Options
    # ========================================================================
    
    st.sidebar.header("🎨 Visualization Options")
    
    show_convergence = st.sidebar.checkbox(
        "Show Convergence Plot",
        value=True,
        help="Display WCSS reduction over iterations"
    )
    
    show_step_by_step = st.sidebar.checkbox(
        "Enable Step-by-Step Visualization",
        value=False,
        help="Slow down algorithm to see each iteration"
    )
    
    show_centroid_path = st.sidebar.checkbox(
        "Show Centroid Movement Trail",
        value=True,
        help="Draw lines showing how centroids moved during iterations"
    )
    
    # ========================================================================
    # Actions
    # ========================================================================
    
    st.sidebar.header("🚀 Actions")
    
    run_button = st.sidebar.button(
        "Run K-Means Clustering",
        type="primary",
        help="Execute the algorithm with current parameters"
    )
    
    # ========================================================================
    # RUN K-MEANS ALGORITHM
    # ========================================================================
    
    if run_button and data is not None:
        with st.spinner("Running K-Means algorithm..."):
            st.session_state.results = kmeans(
                data.values,
                k=k,
                max_iter=max_iter,
                init_method=init_method,
                random_state=random_state
            )
        
        # Reset iteration slider when new results are generated
        st.session_state.iteration_slider = 0
        st.session_state.max_iter_shown_prev = -1
        
        if st.session_state.results['converged']:
            st.toast(f"K-Means converged in {st.session_state.results['iterations']} iterations!", icon="✅")
        else:
            st.warning(f"Algorithm stopped after {max_iter} iterations (did not converge)", icon="⚠️")
    
    # ========================================================================
    # MAIN CONTENT TABS
    # ========================================================================
    
    if data is not None:
        # Custom tabs with session state tracking
        active_tab = st.radio(
            "Select Tab",
            tab_options,
            index=tab_options.index(st.session_state.active_tab),
            horizontal=True,
            label_visibility="collapsed"
        )
        st.session_state.active_tab = active_tab
        
        st.markdown("---")
        
        # ====================================================================
        # TAB 1: Data & Configuration
        # ====================================================================
        if active_tab == "Data & Config":
            st.header("📊 Data & Configuration")
            
            # Data preview
            st.subheader("Data Preview")
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.dataframe(data, use_container_width=True, height=300)
            
            with col2:
                st.metric("Total Samples", len(data))
                st.metric("Features", data.shape[1])
                if data_source == "Synthetic Data":
                    st.metric("True Clusters", n_clusters_synthetic)
            
            # Feature distribution
            st.subheader("Feature Distribution")
            fig_dist = plot_feature_distributions(data)
            st.pyplot(fig_dist)
            plt.close()
            
            # Raw data scatter plot
            if data.shape[1] >= 2:
                st.subheader("Raw Data Visualization")
                fig_raw, ax = plt.subplots(figsize=(10, 8))
                ax.scatter(data.iloc[:, 0], data.iloc[:, 1], alpha=0.6, s=50)
                ax.set_xlabel("Feature 1")
                ax.set_ylabel("Feature 2")
                ax.set_title("Unclustered Data")
                plt.tight_layout()
                st.pyplot(fig_raw)
                plt.close()
            
            # Parameter summary
            with st.expander("📝 Current Parameters Summary"):
                st.json({
                    "k": k,
                    "max_iterations": max_iter,
                    "random_state": random_state,
                    "initialization": init_method,
                    "data_source": data_source,
                    "show_convergence": show_convergence,
                    "show_step_by_step": show_step_by_step
                })
        
        # ====================================================================
        # TAB 2: Step-by-Step Visualization
        # ====================================================================
        elif active_tab == "Step-by-Step":
            st.header("🎬 Step-by-Step Algorithm Visualization")
            st.info("Watch the K-Means algorithm learn cluster assignments iteratively")
            
            if st.session_state.results is None:
                st.warning("Please run the K-Means algorithm first!")
            else:
                if not show_step_by_step:
                    # Show all steps at once
                    st.subheader("Algorithm Progress")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Step 1: Initial Centroids**")
                        initial_centroids = st.session_state.results['centroids_history'][0]
                        fig_init = plot_initial_centroids(data, initial_centroids)
                        st.pyplot(fig_init)
                        plt.close()
                    
                    with col2:
                        st.write("**Step 2: First Assignment**")
                        first_assignments, _ = assign_clusters(data.values, initial_centroids)
                        fig_assign = plot_assignments(data, initial_centroids, first_assignments)
                        st.pyplot(fig_assign)
                        plt.close()
                    
                    # Centroid updates
                    st.write("**Step 3: Centroid Updates**")
                    fig_update = plot_centroid_updates(data, st.session_state.results['centroids_history'])
                    st.pyplot(fig_update)
                    plt.close()
                    
                else:
                    # Animated step-by-step
                    st.subheader("Iterative Progress")
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    max_iter_shown = len(st.session_state.results['centroids_history']) - 1
                    max_wcss_index = len(st.session_state.results['wcss_history']) - 1
                    
                    # Reset slider if results changed
                    if 'max_iter_shown_prev' not in st.session_state or st.session_state.max_iter_shown_prev != max_iter_shown:
                        st.session_state.iteration_slider = 0
                        st.session_state.max_iter_shown_prev = max_iter_shown
                    
                    iteration_slider = st.slider(
                        "Navigate Iterations",
                        min_value=0,
                        max_value=max_iter_shown,
                        value=st.session_state.iteration_slider,
                        step=1,
                        key="iteration_slider_key"
                    )
                    
                    # Update session state
                    st.session_state.iteration_slider = iteration_slider
                    
                    status_text.write(f"Iteration {iteration_slider + 1} / {max_iter_shown + 1}")
                    progress_bar.progress((iteration_slider + 1) / (max_iter_shown + 1))
                    
                    # Get assignments for current iteration
                    current_centroids = st.session_state.results['centroids_history'][iteration_slider]
                    current_assignments, _ = assign_clusters(data.values, current_centroids)
                    
                    fig_iter = plot_iteration(data, current_centroids, current_assignments, show_centroid_path)
                    st.pyplot(fig_iter)
                    plt.close()
                    
                    # Metrics
                    wcss_index = min(iteration_slider, max_wcss_index)
                    if iteration_slider > 0 and iteration_slider - 1 < len(st.session_state.results['movement_history']):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("WCSS", f"{st.session_state.results['wcss_history'][wcss_index]:.2f}")
                        with col2:
                            st.metric("Centroid Movement", f"{st.session_state.results['movement_history'][iteration_slider-1]:.4f}")
                    else:
                        st.metric("WCSS", f"{st.session_state.results['wcss_history'][wcss_index]:.2f}")
                
                # Convergence plot
                if show_convergence:
                    st.subheader("📈 Convergence Analysis")
                    fig_conv = plot_convergence(st.session_state.results['wcss_history'], st.session_state.results['movement_history'])
                    st.pyplot(fig_conv)
                    plt.close()
                    
                    with st.expander("📖 How K-Means Moves Centroids"):
                        st.write("""
                        **The K-Means algorithm iteratively improves centroids in three steps:**
                        
                        **1. Assignment Step:**
                        - Each data point is assigned to the nearest centroid
                        - Distance is measured using Euclidean distance
                        - Points form clusters around their closest centroid
                        
                        **2. Update Step:**
                        - For each cluster, calculate the mean position of all assigned points
                        - Move the centroid to this new mean position
                        - This is done for all clusters simultaneously
                        
                        **3. Convergence Check:**
                        - Check if centroids stopped moving much
                        - If they barely moved, we're done!
                        - If they're still moving, repeat from step 1
                        
                        **Why this works:**
                        - Moving centroids to the mean minimizes the sum of squared distances
                        - This reduces WCSS (Within-Cluster Sum of Squares)
                        - The algorithm converges to a local optimum
                        """)
                    
                    with st.expander("Understanding Convergence"):
                        st.write("""
                        - **WCSS** decreases as clusters become tighter
                        - **Centroid Movement** shows how far centers moved each iteration
                        - Algorithm converges when both stabilize
                        """)
        
        # ====================================================================
        # TAB 3: Elbow Method
        # ====================================================================
        elif active_tab == "Elbow Method":
            st.header("🦾 Elbow Method - Finding Optimal k")
            st.write("Test different values of k to find the optimal number of clusters")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                k_range = st.slider(
                    "Range of k to test",
                    min_value=1,
                    max_value=15,
                    value=(1, 10),
                    step=1,
                    help="Test k from this range to find the elbow point"
                )
                
                run_elbow = st.button("Run Elbow Analysis", type="primary")
            
            with col2:
                st.info("""
                💡 **How to use:**
                
                1. Set the range of k to test
                2. Click "Run Elbow Analysis"
                3. Look for the "elbow" in the plot
                4. The elbow point = optimal k
                """)
            
            if run_elbow:
                with st.spinner("Running K-Means for multiple k values..."):
                    k_values = list(range(k_range[0], k_range[1] + 1))
                    wcss_values = run_elbow_method(data, k_values, max_iter, init_method, random_state)
                
                # Elbow plot
                st.subheader("WCSS vs Number of Clusters")
                elbow_k = find_elbow_point(k_values, wcss_values)
                fig_elbow = plot_elbow_method(k_values, wcss_values, elbow_k)
                st.pyplot(fig_elbow)
                plt.close()
                
                st.success(f"🎯 Detected elbow at k = {elbow_k}")
                
                # WCSS table
                st.subheader("WCSS Values")
                wcss_df = pd.DataFrame({
                    "k": k_values,
                    "WCSS": [f"{v:.2f}" for v in wcss_values],
                    "Δ WCSS": ["0.00"] + [f"{wcss_values[i] - wcss_values[i-1]:.2f}" for i in range(1, len(wcss_values))]
                })
                st.dataframe(wcss_df, use_container_width=True)
                
                with st.expander("📖 What is the Elbow Method?"):
                    st.markdown("""
The Elbow Method is a visual trick used in machine learning to figure out the perfect number of groups (or "clusters") to divide your data into.

---

### The Setup

To use this method, you create a line graph that compares two things:

- **The number of clusters (k):** Placed on the bottom (x-axis)
- **The Error Rate (WCSS):** Placed on the side (y-axis)

> **WCSS** stands for *Within-Cluster Sum of Squares*. Think of it as a measurement of how tightly packed your clusters are. A lower number means the data points are closer together (which is good).

---

### How to Read the Graph

1. **The Drop:** As you increase the number of clusters (k), the error rate (WCSS) will always go down

2. **The Bend:** At first, the graph will drop steeply. Eventually, the rate of improvement slows down dramatically, and the line starts to flatten out

3. **The "Elbow":** This makes the graph look like a bent arm. The exact point of that sharp bend—the **elbow**—is your optimal number of clusters

---

### The Takeaway

The elbow represents the **sweet spot.** Adding more clusters past this point will technically keep lowering the error rate, but the improvements will be so tiny that it's no longer worth the extra complexity.
                    """)
        
        # ====================================================================
        # TAB 4: Final Results
        # ====================================================================
        elif active_tab == "Results":
            st.header("🎯 Final Clustering Results")
            
            if st.session_state.results is None:
                st.warning("Please run the K-Means algorithm first!")
            else:
                st.success(f"K-Means completed successfully with {k} clusters in {st.session_state.results['iterations']} iterations!")
                
                # Main result columns
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("Clustered Data")
                    fig_final = plot_final_clusters(
                        data,
                        st.session_state.results['centroids'],
                        st.session_state.results['assignments'],
                        show_centroid_path=show_centroid_path,
                        centroids_history=st.session_state.results['centroids_history']
                    )
                    st.pyplot(fig_final)
                    plt.close()
                
                with col2:
                    st.subheader("Cluster Statistics")
                    
                    for i in range(k):
                        cluster_size = np.sum(st.session_state.results['assignments'] == i)
                        cluster_wcss = calculate_wcss(
                            data.values,
                            np.array([st.session_state.results['centroids'][i]]),
                            st.session_state.results['assignments']
                        )
                        
                        with st.expander(f"Cluster {i + 1}"):
                            st.metric("Size", cluster_size)
                            st.metric("WCSS", f"{cluster_wcss:.2f}")
                            if data.shape[1] >= 2:
                                st.metric("Centroid",
                                         f"({st.session_state.results['centroids'][i][0]:.2f}, {st.session_state.results['centroids'][i][1]:.2f})")
                    
                    # Overall metrics
                    st.subheader("Overall Metrics")
                    st.metric("Total WCSS (Inertia)", f"{st.session_state.results['wcss']:.2f}")
                    st.metric("Iterations to Converge", st.session_state.results['iterations'])
                    st.metric("Converged", "Yes" if st.session_state.results['converged'] else "No")
                    
                    # Silhouette score
                    st.subheader("Silhouette Score")
                    if k > 1:
                        try:
                            silhouette_avg = silhouette_score(data.values, st.session_state.results['assignments'])
                            st.metric("Average Silhouette Score", f"{silhouette_avg:.3f}")
                            st.info("""
                            Range: -1 to 1
                            - Close to 1: Well-separated clusters
                            - Close to 0: Overlapping clusters
                            - Negative: Wrong cluster assignments
                            """)
                        except Exception as e:
                            st.warning(f"Could not calculate silhouette score: {e}")
                
                # Clustered data table
                st.subheader("Clustered Data Preview")
                clustered_data = data.copy()
                clustered_data['Cluster'] = st.session_state.results['assignments'] + 1
                st.dataframe(clustered_data, use_container_width=True, height=300)
                
                # Detailed analysis
                with st.expander("📊 Detailed Analysis"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Cluster Sizes Distribution**")
                        fig_sizes = plot_cluster_sizes(st.session_state.results['assignments'])
                        st.pyplot(fig_sizes)
                        plt.close()
    
    else:
        st.warning("Please generate synthetic data or upload a CSV file to get started!")


if __name__ == "__main__":
    main()
