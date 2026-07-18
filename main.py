import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

# 1. Load the dataset
df = pd.read_csv("archive/data.csv")

# Remove irrelevant trailing columns if they exist
irrelevant_cols = [col for col in df.columns if col.startswith("Unnamed")]
df = df.drop(columns=irrelevant_cols, errors="ignore")

# 2. Deal with missing values immediately (as requested in Step 2: "delete the missing values entries")
df = df.dropna()

# 3. Drop Unnecessary Columns & Select Features (Step 3)
# We exclude 'id' and 'diagnosis' from features
feature_cols = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave points_mean",
    "symmetry_mean",
    "fractal_dimension_mean",
]

X = df[feature_cols]
y = df["diagnosis"]

# 4. Preprocessing (Step 4)
# Scale the feature values (Standardization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Normalize the values to 0-1 range (MinMax Scaling)
normalizer = MinMaxScaler()
X_normalized = pd.DataFrame(
    normalizer.fit_transform(X_scaled), columns=feature_cols, index=df.index
)

# Encode the target label (M/B -> 1/0)
label_encoder = LabelEncoder()
y_encoded = pd.Series(
    label_encoder.fit_transform(y), index=df.index, name="diagnosis_encoded"
)

# Combine processed features and encoded target
processed_df = pd.concat([X_normalized, y_encoded], axis=1)

# Save to the exact requested filename
processed_df.to_csv("data_refined.csv", index=False)
print("Saved refined dataset to data_refined.csv")

# 5. Visualizations (Step 5 & Step 6)
plt.style.use("seaborn-v0_8-darkgrid")

# Pair plot
pair_plot = sns.pairplot(
    processed_df, hue="diagnosis_encoded", diag_kind="kde", height=1.4
)
pair_plot.fig.suptitle("Pair Plot of Selected Features", y=1.02)
plt.savefig("pair_plot.png", dpi=150, bbox_inches="tight")
plt.close()

# Correlation matrix heatmap
corr = processed_df[feature_cols].corr()
plt.figure(figsize=(12, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

# Box plots
plt.figure(figsize=(14, 8))
sns.boxplot(data=processed_df[feature_cols], orient="h", palette="Set2")
plt.title("Box Plots of Selected Features")
plt.xlabel("Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("boxplots.png", dpi=150, bbox_inches="tight")
plt.close()

# Violin plots (Challenge Step 6)
plt.figure(figsize=(14, 8))
sns.violinplot(data=processed_df[feature_cols], orient="h", palette="viridis")
plt.title("Violin Plots of Selected Features")
plt.xlabel("Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("violin_plots.png", dpi=150, bbox_inches="tight")
plt.close()

print("Execution completed successfully!")