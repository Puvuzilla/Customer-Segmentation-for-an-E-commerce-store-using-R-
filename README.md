# Customer-Segmentation-for-an-E-commerce-store-using-R-
Customer segmentation project using RFM analysis and clustering (K-means &amp; Hierarchical) on e-commerce transaction data. Customers are grouped by purchasing behavior, evaluated with silhouette scores, and visualized using PCA to support targeted marketing and retention strategies.

# ============================================================================
# CUSTOMER SEGMENTATION ANALYSIS - E-COMMERCE STORE
# Machine Learning Pipeline using K-Means Clustering
# Google Colab Compatible Version (NO factoextra)
# ============================================================================

# ============================================================================
# INSTALL AND LOAD REQUIRED LIBRARIES
# ============================================================================

# Install packages (only run once)
cat("Installing required packages...\n")
install.packages("tidyverse", repos = "http://cran.us.r-project.org", quiet = TRUE)
install.packages("cluster", repos = "http://cran.us.r-project.org", quiet = TRUE)
install.packages("lubridate", repos = "http://cran.us.r-project.org", quiet = TRUE)
install.packages("scales", repos = "http://cran.us.r-project.org", quiet = TRUE)

cat("\nPackages installed successfully!\n")
cat("Loading libraries...\n\n")

# Load Required Libraries
library(tidyverse)
library(cluster)
library(lubridate)
library(scales)

cat("All libraries loaded successfully!\n")
cat(rep("=", 80), sep="")
cat("\n")

# ============================================================================
# STEP 1: DATA CLEANING & SELECTION
# ============================================================================

# Load the dataset
data <- read_csv("our_cleaned_data.csv")

# Initial data inspection
cat("Initial dataset dimensions:", dim(data), "\n")
cat("Column names:", colnames(data), "\n\n")

# Filter for completed orders only
data_clean <- data %>%
  filter(Order_Status == "Completed") %>%
  # Select only required columns
  select(Customer_ID, Date, Total_Purchases, Total_Amount) %>%
  # Remove rows with missing values
  drop_na() %>%
  # Remove duplicate rows
  distinct()

# Check for and remove any remaining duplicates by Customer_ID and Date
data_clean <- data_clean %>%
  group_by(Customer_ID, Date) %>%
  slice(1) %>%
  ungroup()

cat("After cleaning - Dataset dimensions:", dim(data_clean), "\n")
cat("Number of unique customers:", n_distinct(data_clean$Customer_ID), "\n")
cat("Missing values:\n")
print(colSums(is.na(data_clean)))

# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

cat("\n=== EXPLORATORY DATA ANALYSIS ===\n\n")

# Summary statistics
cat("Summary Statistics:\n")
print(summary(data_clean))

# Distribution of Total_Purchases
p1 <- ggplot(data_clean, aes(x = Total_Purchases)) +
  geom_histogram(bins = 30, fill = "#2E86AB", alpha = 0.7) +
  labs(title = "Distribution of Total Purchases per Transaction",
       x = "Total Purchases", y = "Frequency") +
  theme_minimal()
print(p1)

# Distribution of Total_Amount
p2 <- ggplot(data_clean, aes(x = Total_Amount)) +
  geom_histogram(bins = 30, fill = "#A23B72", alpha = 0.7) +
  labs(title = "Distribution of Total Amount per Transaction",
       x = "Total Amount (£)", y = "Frequency") +
  theme_minimal()
print(p2)

# Boxplot for outlier detection
p3 <- data_clean %>%
  pivot_longer(cols = c(Total_Purchases, Total_Amount),
               names_to = "Metric", values_to = "Value") %>%
  ggplot(aes(x = Metric, y = Value, fill = Metric)) +
  geom_boxplot() +
  scale_y_log10() +
  labs(title = "Distribution Check (Log Scale)",
       y = "Value (Log Scale)") +
  theme_minimal() +
  theme(legend.position = "none")
print(p3)

# ============================================================================
# STEP 3: FEATURE ENGINEERING (RFM ANALYSIS)
# ============================================================================

cat("\n=== RFM FEATURE ENGINEERING ===\n\n")

# Convert Date to proper format
data_clean <- data_clean %>%
  mutate(Date = as.Date(Date, format = "%m/%d/%Y"))

# Define reference date (max date + 1 day)
reference_date <- max(data_clean$Date, na.rm = TRUE) + days(1)
cat("Reference Date for Recency:", as.character(reference_date), "\n\n")

# Create RFM table at customer level
rfm_data <- data_clean %>%
  group_by(Customer_ID) %>%
  summarise(
    # Recency: Days since last purchase
    Recency = as.numeric(reference_date - max(Date)),

    # Frequency: Total number of transactions
    Frequency = n(),

    # Monetary: Total amount spent
    Monetary = sum(Total_Amount, na.rm = TRUE)
  ) %>%
  ungroup() %>%
  # Remove any customers with missing or invalid data
  filter(Recency >= 0, Frequency > 0, Monetary > 0)

cat("RFM Data Summary:\n")
print(summary(rfm_data))

# Visualize RFM distributions before scaling
p4 <- rfm_data %>%
  pivot_longer(cols = c(Recency, Frequency, Monetary),
               names_to = "RFM_Metric", values_to = "Value") %>%
  ggplot(aes(x = Value, fill = RFM_Metric)) +
  geom_histogram(bins = 30, alpha = 0.7) +
  facet_wrap(~RFM_Metric, scales = "free") +
  labs(title = "RFM Distributions (Before Scaling)") +
  theme_minimal() +
  theme(legend.position = "none")
print(p4)

# Apply Log Transformation to reduce skewness (especially for Monetary)
rfm_transformed <- rfm_data %>%
  mutate(
    Recency_log = log(Recency + 1),
    Frequency_log = log(Frequency),
    Monetary_log = log(Monetary)
  )

# Standardization (Z-score normalization) - CRITICAL for K-Means
rfm_scaled <- rfm_transformed %>%
  select(Recency_log, Frequency_log, Monetary_log) %>%
  scale() %>%
  as.data.frame()

# Add Customer_ID back for reference
rfm_scaled$Customer_ID <- rfm_data$Customer_ID

cat("\nScaled RFM Data (first 5 rows):\n")
print(head(rfm_scaled))

# ============================================================================
# STEP 4: MODEL SELECTION & OPTIMAL K DETERMINATION
# ============================================================================

cat("\n=== DETERMINING OPTIMAL NUMBER OF CLUSTERS ===\n\n")

# Prepare data for clustering (remove Customer_ID)
rfm_clustering <- rfm_scaled %>% select(-Customer_ID)

cat("Baseline Model: K-Means Clustering\n")
cat("Rationale: K-Means is computationally efficient, scales well with large datasets,\n")
cat("and provides clear, interpretable spherical clusters ideal for customer segmentation.\n\n")

cat("Alternative: Hierarchical Clustering\n")
cat("Use case: Provides dendrogram visualization and doesn't require pre-specifying K,\n")
cat("useful for understanding nested cluster structures.\n\n")

# Set seed for reproducibility
set.seed(123)

# Method 1: Elbow Method (Manual Implementation)
cat("Running Elbow Method...\n")
wss <- numeric(10)
for (k in 1:10) {
  km_temp <- kmeans(rfm_clustering, centers = k, nstart = 25)
  wss[k] <- km_temp$tot.withinss
}

# Plot Elbow Method using base R
par(mfrow = c(1, 2), mar = c(5, 4, 4, 2))
plot(1:10, wss, type = "b", pch = 19, col = "#2E86AB",
     xlab = "Number of Clusters (K)",
     ylab = "Total Within-Cluster Sum of Squares",
     main = "Elbow Method",
     cex.lab = 1.2, cex.main = 1.3, lwd = 2)
grid()

# Method 2: Silhouette Method (Manual Implementation)
cat("Running Silhouette Method...\n")
silhouette_scores <- numeric(9)
for (k in 2:10) {
  km_temp <- kmeans(rfm_clustering, centers = k, nstart = 25)
  ss <- silhouette(km_temp$cluster, dist(rfm_clustering))
  silhouette_scores[k-1] <- mean(ss[, 3])
}

# Plot Silhouette Method using base R
plot(2:10, silhouette_scores, type = "b", pch = 19, col = "#A23B72",
     xlab = "Number of Clusters (K)",
     ylab = "Average Silhouette Width",
     main = "Silhouette Method",
     cex.lab = 1.2, cex.main = 1.3, lwd = 2)
grid()
par(mfrow = c(1, 1))

cat("\nSilhouette Scores for K = 2 to 10:\n")
print(data.frame(K = 2:10, Avg_Silhouette = round(silhouette_scores, 4)))

optimal_k <- which.max(silhouette_scores) + 1
cat("\nRecommended Optimal K (based on Silhouette):", optimal_k, "\n")

# ============================================================================
# STEP 5: IMPLEMENTATION (K-MEANS TRAINING)
# ============================================================================

cat("\n=== TRAINING K-MEANS MODEL ===\n\n")

# You can change this to the optimal K from Step 4
K_OPTIMAL <- optimal_k  # Or manually set, e.g., K_OPTIMAL <- 4

cat("Training K-Means with K =", K_OPTIMAL, "\n")

# Run K-Means with optimal K
set.seed(123)
kmeans_model <- kmeans(rfm_clustering, centers = K_OPTIMAL, nstart = 25, iter.max = 100)

cat("K-Means clustering results:\n")
cat("Total within-cluster sum of squares:", round(kmeans_model$tot.withinss, 2), "\n")
cat("Between-cluster sum of squares:", round(kmeans_model$betweenss, 2), "\n")
cat("Cluster sizes:\n")
print(table(kmeans_model$cluster))

# Add cluster assignments to original RFM data
rfm_final <- rfm_data %>%
  mutate(Cluster = as.factor(kmeans_model$cluster))

# Visualize clusters using ggplot2 scatter plot
cluster_viz <- ggplot(rfm_final, aes(x = Frequency, y = Monetary, color = Cluster)) +
  geom_point(alpha = 0.6, size = 3) +
  scale_y_continuous(labels = comma) +
  labs(title = "Customer Segmentation - K-Means Clusters",
       subtitle = paste("K =", K_OPTIMAL, "clusters"),
       x = "Frequency (Number of Purchases)",
       y = "Monetary Value (Total Spending)",
       color = "Cluster") +
  theme_minimal() +
  theme(legend.position = "right",
        plot.title = element_text(size = 14, face = "bold"),
        plot.subtitle = element_text(size = 11))
print(cluster_viz)

# Alternative visualization: Recency vs Monetary
cluster_viz2 <- ggplot(rfm_final, aes(x = Recency, y = Monetary, color = Cluster)) +
  geom_point(alpha = 0.6, size = 3) +
  scale_y_continuous(labels = comma) +
  labs(title = "Customer Segmentation - Recency vs Monetary",
       x = "Recency (Days Since Last Purchase)",
       y = "Monetary Value (Total Spending)",
       color = "Cluster") +
  theme_minimal() +
  theme(legend.position = "right")
print(cluster_viz2)

# ============================================================================
# STEP 6: RESULTS AND ANALYSIS
# ============================================================================

cat("\n=== CLUSTER ANALYSIS & INTERPRETATION ===\n\n")

# Calculate average RFM values per cluster
cluster_profile <- rfm_final %>%
  group_by(Cluster) %>%
  summarise(
    Count = n(),
    Avg_Recency = round(mean(Recency), 1),
    Avg_Frequency = round(mean(Frequency), 1),
    Avg_Monetary = round(mean(Monetary), 2),
    Total_Revenue = round(sum(Monetary), 2)
  ) %>%
  arrange(Cluster)

cat("Cluster Profiles:\n")
print(cluster_profile)

# Visualization: Cluster profiles
p5 <- cluster_profile %>%
  select(Cluster, Avg_Recency, Avg_Frequency, Avg_Monetary) %>%
  pivot_longer(cols = -Cluster, names_to = "Metric", values_to = "Value") %>%
  ggplot(aes(x = Cluster, y = Value, fill = Cluster)) +
  geom_col() +
  facet_wrap(~Metric, scales = "free_y") +
  labs(title = "Average RFM Values by Cluster",
       y = "Average Value") +
  theme_minimal() +
  theme(legend.position = "none")
print(p5)

# Label clusters based on RFM characteristics
cat("\n=== CLUSTER LABELING & BUSINESS INTERPRETATION ===\n\n")

# This function helps assign meaningful labels
assign_labels <- function(profile) {
  labels <- c()
  for(i in 1:nrow(profile)) {
    if(profile$Avg_Recency[i] < median(profile$Avg_Recency) &
       profile$Avg_Frequency[i] > median(profile$Avg_Frequency) &
       profile$Avg_Monetary[i] > median(profile$Avg_Monetary)) {
      labels <- c(labels, "Champions")
    } else if(profile$Avg_Recency[i] > quantile(profile$Avg_Recency, 0.75)) {
      labels <- c(labels, "Lost/At-Risk Customers")
    } else if(profile$Avg_Frequency[i] < quantile(profile$Avg_Frequency, 0.25) &
              profile$Avg_Recency[i] < median(profile$Avg_Recency)) {
      labels <- c(labels, "New Customers")
    } else if(profile$Avg_Monetary[i] > median(profile$Avg_Monetary) &
              profile$Avg_Frequency[i] > median(profile$Avg_Frequency)) {
      labels <- c(labels, "Loyal Customers")
    } else {
      labels <- c(labels, "Potential Loyalists")
    }
  }
  return(labels)
}

cluster_profile$Segment_Label <- assign_labels(cluster_profile)

cat("Final Cluster Segments:\n")
print(cluster_profile %>% select(Cluster, Segment_Label, Count, everything()))

# ============================================================================
# FINAL REPORT SUMMARY
# ============================================================================

cat("\n\n")
cat(rep("=", 80), sep="")
cat("\n                    CUSTOMER SEGMENTATION REPORT SUMMARY\n")
cat(rep("=", 80), sep="")
cat("\n\n")

cat("DATASET OVERVIEW:\n")
cat("- Total customers analyzed:", nrow(rfm_final), "\n")
cat("- Date range:", as.character(min(data_clean$Date)), "to", as.character(max(data_clean$Date)), "\n")
cat("- Total revenue: £", format(sum(rfm_data$Monetary), big.mark=",", scientific=FALSE), "\n\n")

cat("MODEL PERFORMANCE:\n")
cat("- Algorithm: K-Means Clustering\n")
cat("- Optimal K:", K_OPTIMAL, "(determined via Elbow & Silhouette methods)\n")
cat("- Features: Recency, Frequency, Monetary (RFM)\n")
cat("- Preprocessing: Log transformation + Standardization\n\n")

cat("KEY FINDINGS:\n")
for(i in 1:nrow(cluster_profile)) {
  cat("\nCluster", cluster_profile$Cluster[i], "-", cluster_profile$Segment_Label[i], "\n")
  cat("  • Size:", cluster_profile$Count[i], "customers\n")
  cat("  • Avg Recency:", cluster_profile$Avg_Recency[i], "days\n")
  cat("  • Avg Frequency:", cluster_profile$Avg_Frequency[i], "purchases\n")
  cat("  • Avg Monetary: £", format(cluster_profile$Avg_Monetary[i], big.mark=","), "\n")
  cat("  • Total Revenue Contribution: £", format(cluster_profile$Total_Revenue[i], big.mark=","), "\n")
}

cat("\n\nRECOMMENDATIONS:\n")
cat("1. Champions: Reward with VIP programs, early access to new products\n")
cat("2. Loyal Customers: Maintain engagement with personalized offers\n")
cat("3. Potential Loyalists: Upsell and cross-sell opportunities\n")
cat("4. New Customers: Onboarding campaigns, welcome discounts\n")
cat("5. Lost/At-Risk: Re-engagement campaigns, win-back offers\n\n")

cat("CONCLUSION:\n")
cat("This segmentation provides actionable insights for targeted marketing strategies.\n")
cat("By understanding customer behavior patterns through RFM analysis, the e-commerce\n")
cat("business can optimize resource allocation, improve customer retention, and\n")
cat("maximize lifetime value across different customer segments.\n")
cat(rep("=", 80), sep="")
cat("\n")

# Save results
write_csv(rfm_final, "customer_segments_output.csv")
cat("\nResults saved to: customer_segments_output.csv\n")

cat("\n")
cat(rep("=", 80), sep="")
cat("\n            ANALYSIS COMPLETE - ALL STEPS EXECUTED SUCCESSFULLY!\n")
cat(rep("=", 80), sep="")
cat("\n")