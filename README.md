# Palmer Penguins: Data Analysis

An exploratory data analysis of the **Palmer Penguins** dataset, written in Python with pandas, seaborn and scikit-learn.

The dataset has body measurements for 344 penguins of three species (Adelie, Chinstrap and Gentoo). Dr. Kristen Gorman collected them on three islands in the Palmer Archipelago, Antarctica, between 2007 and 2009.

## Questions

1. Which species live on which islands?
2. How do the species differ in size and shape?
3. How much heavier are males than females?
4. Which measurements are related to each other?
5. Can a model tell the species apart from its measurements alone?

## Key findings

**Data cleaning:** 11 rows had missing values, mostly a missing `sex`. They were dropped, which left **333 penguins**.

### 1. Where the penguins live

| Species   | Biscoe | Dream | Torgersen |
|-----------|-------:|------:|----------:|
| Adelie    | 44     | 55    | 47        |
| Chinstrap | 0      | 68    | 0         |
| Gentoo    | 119    | 0     | 0         |

Adelie penguins were found on all three islands. Gentoo were found only on Biscoe and Chinstrap only on Dream.

![Species by island](figures/01_species_by_island.png)

### 2. Size and shape

| Species   | Bill length (mm) | Bill depth (mm) | Flipper (mm) | Body mass (g) |
|-----------|-----------------:|----------------:|-------------:|--------------:|
| Adelie    | 38.8 | 18.3 | 190.1 | 3,706 |
| Chinstrap | 48.8 | 18.4 | 195.8 | 3,733 |
| Gentoo    | 47.6 | 15.0 | 217.2 | 5,092 |

- **Gentoo** are the largest. They are about 1.4 kg heavier on average and have the longest flippers, with shallow bills.
- **Adelie** have short, deep bills.
- **Chinstrap** are similar in weight to Adelie but have much longer bills.

Plotting bill length against bill depth separates the three species into clear groups:

![Bill length vs depth](figures/02_bill_length_vs_depth.png)

### 3. Males vs females

| Species   | Female (g) | Male (g) | Difference |
|-----------|-----------:|---------:|-----------:|
| Adelie    | 3,369 | 4,043 | +674 |
| Chinstrap | 3,527 | 3,939 | +412 |
| Gentoo    | 4,680 | 5,485 | +805 |

Males are heavier than females in every species. The gap is largest in Gentoo.

![Body mass by sex](figures/03_body_mass_by_sex.png)

### 4. Correlations

- Flipper length and body mass are strongly correlated (**r = 0.87**).
- Across all penguins combined, bill depth is *negatively* correlated with body mass (r = −0.47). This is mostly because Gentoo are heavy but have shallow bills. Within each species, deeper bills go with heavier birds. This reversal is an example of **Simpson's paradox**.

![Correlation heatmap](figures/04_correlation_heatmap.png)

### 5. Predicting the species

A random forest classifier was trained on the four measurements, using 75% of the data for training and 25% for testing. It predicted the species with **97.6% accuracy** on the test set.

| Feature           | Importance |
|-------------------|-----------:|
| Bill length       | 0.42 |
| Flipper length    | 0.32 |
| Bill depth        | 0.18 |
| Body mass         | 0.08 |

Bill length is the most useful feature for identifying the species.

![Confusion matrix](figures/05_confusion_matrix.png)

## Project structure

```
penguins-data-analysis/
├── data/penguins.csv       # raw dataset
├── src/analysis.py         # full analysis script
├── figures/                # generated charts
├── results/                # generated summary tables (CSV)
├── .github/workflows/      # reruns the analysis on GitHub on every update
├── requirements.txt
└── README.md
```

## How to run it

```bash
git clone https://github.com/Paul-Yeboah/penguins-data-analysis.git
cd penguins-data-analysis
pip install -r requirements.txt
python src/analysis.py
```

The script prints the summaries to the terminal and regenerates everything in `figures/` and `results/`.

You don't have to run it yourself. A GitHub Actions workflow reruns the analysis whenever the code changes and commits the updated charts and tables.

## Data source

Horst AM, Hill AP, Gorman KB (2020). *palmerpenguins: Palmer Archipelago (Antarctica) penguin data.* The data were collected by Dr. Kristen Gorman and the Palmer Station LTER, and are released under the CC0 licence.
