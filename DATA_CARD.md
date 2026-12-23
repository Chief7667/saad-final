# Data Card: Bank Marketing Dataset

## Dataset Overview

This project uses the UCI Bank Marketing dataset, which contains records of a Portuguese bank's direct marketing campaigns from May 2008 to November 2010.

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing)

## Data Contents

- **Original records:** 41,188
- **Records after cleaning:** 41,172
- **Target:** Whether a customer subscribed to a term deposit.
- **Features:** Customer demographics, campaign history, contact information, and economic indicators.

## Processing

- Removed 12 duplicate records and 4 zero-duration records.
- Reconstructed dates to support chronological analysis.
- Split data into training, validation, and test periods in chronological order.
- Fitted preprocessing steps using training data only.
- Excluded call duration from primary models because it is only known after a call.

## Intended Use

The dataset is used for educational research into customer ranking, economic changes, and machine learning performance over time.

It should not be treated as current banking data or used to make real customer decisions.

## Limitations and Ethics

- The data is historical and comes from a single Portuguese bank.
- Demographic and employment information may introduce bias.
- Differences in model selection rates across groups do not automatically prove discrimination.
- Results show associations, not causal relationships.

## Source

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) (DOI: `10.24432/C5K306`)  
**Authors:** Sergio Moro, Paulo Cortez, and Paulo Rita (2014), *Decision Support Systems* 62, 22-31  
**Data Owner:** Anonymized records from a Portuguese banking institution  
**License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)