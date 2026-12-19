import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

sns.set_style('whitegrid')


def _read_wine_csv(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep=None, engine="python")
    if df.shape[1] == 1:
        df = pd.read_csv(file_path, sep=";")
    df.columns = [col.strip().strip('"').lower() for col in df.columns]
    
    return df
    

def load_data(red_path: str, white_path: str) -> pd.DataFrame:
    """
    Loading and merging red and white wine datasets.

    Note: Don't forget to add the 'type' attribute.
    """
    red_df = _read_wine_csv(red_path)
    white_df = _read_wine_csv(white_path)
    
    red_cols = set(red_df.columns)
    white_cols = set(white_df.columns)
    if red_cols != white_cols:
        missing_in_white = sorted(red_cols - white_cols)
        missing_in_red = sorted(white_cols - red_cols)
        raise ValueError(
            "Incompatible dataset schemas: "
            f"missing in white={missing_in_white}, "
            f"missing in red={missing_in_red}"
        )
        
    white_df = white_df[red_df.columns]
    
    red_df["type"] = "red"
    white_df["type"] = "white"
    
    data = pd.concat([red_df, white_df], axis=0, ignore_index=True)
    
    numeric_cols = [col for col in data.columns if col != "type"]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        
    data = data.dropna().drop_duplicates().reset_index(drop=True)
    
    return data


def remove_outliers(df: pd.DataFrame, features: pd.Index) -> pd.DataFrame:
    """Removing outliers from a dataset using the IQR method."""
    df_clean = df.copy()

    mask = pd.Series(True, index=df_clean.index)
    for col in features:
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        mask &= (df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)
        
    df_clean = df_clean.loc[mask].reset_index(drop=True) 

    return df_clean


def encode_categorical_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Encoding of categorical variables."""
    data_encoded = data.copy()

    if "type" in data_encoded.columns:
        data_encoded = pd.get_dummies(
            data_encoded, columns=["type"], drop_first=False, dtype=int
        )

    return data_encoded


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Standartization (scaling) of features"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled


def apply_pca(X: pd.DataFrame) -> np.ndarray:
    """
    Application of the principal component analysis (PCA) method.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    return X_pca


def perform_clustering(X_pca: np.ndarray) -> dict[str, float | np.ndarray]:
    """Performing clustering based on PCA results."""
    X_arr = np.asarray(X_pca)
    n_samples = X_arr.shape[0]
    
    if n_samples < 3:
        return {
            'labels': np.zeros(n_samples, dtype=int), 
            'silhouette_score': float("nan")
        }
    
    max_k = min(10, n_samples - 1)
    best_score = -1.0
    best_labels = None
    
    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = kmeans.fit_predict(X_arr)
        
        if len(np.unique(labels)) < 2:
            continue
        
        score = float(silhouette_score(X_arr, labels))
        if best_labels is None or score > best_score:
            best_score = score
            best_labels = labels
        
    if best_labels is None:
        return {
            'labels': np.zeros(n_samples, dtype=int), 
            'silhouette_score': float("nan")
        }

    return {
        'labels': best_labels, 
        'silhouette_score': best_score
    }


def main():
    # Loading data
    data = load_data('winequality-red.csv', 'winequality-white.csv')

    # Removing outliers
    features = data.columns[:-2]  # Without 'quality' and 'type'
    data = remove_outliers(data, features)

    # Encoding categorical variables
    data = encode_categorical_variables(data)

    # Unsupervised learning task
    X_features = data.drop(['quality'], axis=1)
    X_pca = apply_pca(X_features)
    clustering_results = perform_clustering(X_pca)
    print("\nClustering Results:")
    print(f"Silhouette coefficient: {clustering_results['silhouette_score']:.4f}")

    # Visualization of clusters
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=X_pca[:, 0],
                    y=X_pca[:, 1],
                    hue=clustering_results['labels'],
                    palette='viridis')
    plt.title('K-means Clustering')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.show()


if __name__ == "__main__":
    main()
