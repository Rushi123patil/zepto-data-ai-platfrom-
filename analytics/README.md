## Module 2 — Analytics Pipeline Written Interpretations

### 1. Missing-Value Strategy (Task 2)
- **`embarked` (0.22% missing, 2/891 rows) & `embark_town` (0.22% missing, 2/891 rows):** Because both columns fall strictly under the **5% threshold**, the 2 incomplete rows were dropped (`889` rows retained) without distorting the dataset distribution.
- **`age` (19.87% missing, 177/891 rows):** Because `age` falls inside the **5%–30% threshold**, missing values were imputed using the column median (`28.0`), which is less sensitive to extreme age outliers than the mean.
- **`deck` (77.22% missing, 688/891 rows):** Because over three-quarters of `deck` entries are missing, statistical imputation would introduce severe fabrication bias. Instead, missing entries were explicitly encoded as a distinct `"Missing"` category so the absence of cabin assignment remains informative.

### 2. Univariate Outliers & Skewness (Task 3)
- **Outliers:** Using the `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` rule, `age` contains **65** outliers (due to median imputation tightening the IQR around 28) and `fare` contains **114** outliers on the upper tail.
- **Skewness of `fare`:** For `fare`, **Mean (~32.10) > Median (~14.45) > Mode (~8.05)**. Because the mean is pulled substantially above the median and mode by expensive first-class tickets, `fare` is strongly **right-skewed (positively skewed)**.

### 3. Bivariate Survival & Top Correlations (Task 4)
- **Two Strongest Off-Diagonal Correlations (in the 6×6 numeric matrix):**
  1. **`pclass` vs. `fare` ($r \approx -0.55$):** A strong negative correlation exists because lower class numbers (`1` = First Class) correspond to substantially higher ticket fares than Third Class (`3`).
  2. **`survived` vs. `pclass` ($r \approx -0.34$):** A moderate negative correlation indicates that passengers in higher socioeconomic classes (`1` and `2`) had significantly higher survival probabilities than passengers in Third Class (`3`).

### 4. Multivariate Data Story Interpretations (Task 5)
- **Chart 1 (Survival Rate by Class and Sex):** Across all three passenger classes, women survived at dramatically higher rates than men, reflecting the "women and children first" evacuation protocol. However, class heavily moderated this advantage: First- and Second-Class women exceeded 90% survival, whereas Third-Class female survival dropped to roughly 50%.
- **Chart 2 (Age Distribution by Survival and Sex):** Male survivors skew noticeably younger than male non-survivors, showing that young boys were prioritized alongside women during boarding of lifeboats. Among females, survival remained high across adult age brackets, indicating gender and class outweighed age for women.
- **Chart 3 (Fare vs. Age by Survival and Class):** Passengers paying higher fares (clustered in First Class) show a much higher concentration of survival across almost all adult ages. Conversely, low-fare Third-Class passengers experienced dense mortality regardless of age.
- **Chart 4 (Survival Rate by Embarkation Port and Class):** Passengers embarking at Cherbourg (`C`) exhibited the highest overall survival rate, largely because a high proportion of Cherbourg passengers booked First-Class cabins. Within each individual class tier, class remains the primary driver of survival differences.

### 5. Stratification & Imbalance Conclusions (Tasks 7 & 11)
- **Why Stratification Matters:** The Titanic target is imbalanced (~61.8% did not survive vs. ~38.2% survived). Using `stratify=y` guarantees that both the 80% training set and 20% test set preserve the exact ~38.2% positive survival ratio, preventing evaluation bias.
- **Imbalance Handling Conclusion:** While the baseline model achieves higher precision by predicting the majority class (`0`) more conservatively, both `class_weight='balanced'` and `SMOTE` substantially increase **recall** on the minority `survived` class. Between the two, `class_weight='balanced'` achieves comparable F1/recall gains without synthesizing artificial passenger records in one-hot encoded feature space.

### 6. Regression Heteroscedasticity & Final Deployment Recommendation (Tasks 13 & 14)
- **Heteroscedasticity Conclusion:** The residual plot for predicting `fare` displays a clear fan-shaped spread where residual variance grows much larger at higher predicted fares, confirming **heteroscedasticity** caused by the extreme right skew of First-Class luxury tickets.
- **Final Classifier Recommendation:** I recommend deploying the **Tuned Random Forest Pipeline** (`best_titanic_pipeline.joblib`), which achieves the strongest overall balance across **ROC AUC (~0.85+)**, **Accuracy (~81%–83%)**, and **F1 Score (~0.75+)** while capturing non-linear interactions between `sex`, `pclass`, `age`, and `fare` that linear decision boundaries miss. Unlike Decision Trees, which tend to overfit individual splits, the tuned Random Forest generalizes reliably (confirmed by its out-of-bag score) and wraps all imputation, encoding, and scaling steps inside a single artifact ready for raw production inference.

