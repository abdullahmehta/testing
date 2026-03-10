# Objectives

This study seeks to utilize data from the World Value Survey and Pew Research Center to
investigate:

1. The effect of individual religiosity on trust.
1. The heterogeniety in this effect on the following types of trust:
   - trusting most people
   - trusting strangers
   - trusting people you personally know.
1. Which predictors are most important in determining trust levels.

# How to Run the Project

## Downloading the data

This project utilizes data from the seventh wave of the World Value Survey, as well as
data from the Pew Research Center. The steps to retrieve the data are as follows:

1. Go to the
   [WVS website for wave 7](https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp)

1. Under the heading of 'Statistical Data Files', download the file that reads "WVS
   Cross-National Wave 7 stata v6 0.zip"

1. Place it in the `src/religiosity_and_trust/data` folder as a .dta file titled
   `wvs_data.dta`, **not a zip file.**

1. Go to this
   [website](https://www.pewresearch.org/religion/feature/religious-composition-by-country-2010-2020/)
   belonging to Pew Research and download the data from the link provided
   (alternatively, directly retrieve it from this
   [download link](https://www.pewresearch.org/wp-content/uploads/sites/20/2025/06/Religious-Composition-2010-2020-dataset.zip))

1. Place the file that reads 'Religious Composition 2010-2020 (rounded counts).csv' in
   the `src/religiosity_and_trust/data` folder as a .csv file titled `pew_data.csv`,
   **not a zip file**

## Preparing your machine

This project requires the following programs:

1. The [pixi](https://pixi.prefix.dev/latest/#installation) package manager.
1. A modern LateX distribution (such as [Tex Live](https://tug.org/texlive/),
   [MikTex](https://miktex.org/), or [MacTex](https://tug.org/mactex/)).
1. [Git](https://git-scm.com/install/).

## Cloning the repository

Owing to the large file of the WVS dataset, Git LFS must be installed before cloning
this project. First download and install the extension by going to https://git-lfs.com/.
Then, run the following:

```
$ git lfs install
```

Then clone the
[repository](https://github.com/iame-uni-bonn/final-project-abdullahmehta) by running:
```
$ git clone <repo-url>
 ```
 After cloning, run the following command:

```
$ git lfs pull
```
This will ensure that the large .dta files are pulled to your local machine.

## Building the projecet

The `src/religiosity_and_trust` folder contains all the files necessary to produce the
cleaned data files, estimation models, tables and graphs that result from this project.
The python scripts that handle these tasks are all prefixed by `task_`, and are executed
by running the following code:

```
$ pixi run pytask
```

Furthermore, this project contains test scripts to check for the functionality of the
functions used for cleaning, estimation, plotting, and making tables. These are found in
the `tests` folder, and are identified by their `test_` prefix. To run these tests,
execute:

```
$ pixi run pytest
```

## Project Structure

Within the `src/religiosity_and_trust` folder, there are 3 main folders that contain the
relevant python scripts. The order of execution is as follows:

```
src/
├── data_management/
│   ├── cleaning_wvs.py
│   ├── cleaning_pew.py
│   └── merge.py
├── analysis/
│   ├── regression_models.py
│   └── random_forest_model.py
└── final/
    ├── make_tables.py
    └── plot_figures.py
```

The estimation results and models are produced in a `/bld` folder, which is not apart of
the remote repository. The graphs and tables are produced in the `/Documents` folder.
but are not contained in the remote repository. The graphs and tables are utilized to
make the final pdf paper of this project through the `task_documents.py` script found
within the aforementioned `/Documents` folder.

## Details of Cleaning Process

The cleaning process consists of 3 python scripts:

1. `cleaning_wvs.py`:
   - Only retains the relevant variables from the WVS dataset.
   - Renames columns.
   - Creates a variable for the square of one's age.
   - Handles those responses that are not valid for analysis.
   - Adds labels to categorical variables.
   - Creates 2 binary variables for religiosity based on responses: `actively_religious`
     and `currently_religious`.
   - Creates numerical versions for all variables for machine learning.
   - Saves data in .pkl format.
1. `cleaning_pew.py`
   - Only retains the relevant variables from the Pew dataset.
   - Renames columns.
   - Cleans country names for better mapping onto the WVS data.
   - Converts string count data to integer values.
   - Adds a column that denotes the majority religion in each country.
1. `merge.py`
   - Merges the WVS with the Pew dataset using the countries in the WVS as the main.
     reference. -All those countries in the Pew dataset that are not found in the WVS
     are dropped.

## Details of analysis

The analysis consists of 2 python scripts:

1. `regression_models.py`
   - Fits a logit model using only a subset of columns given by a list
   - Fits an OLS model using only a subset of columns given by a list
   - Drops missing or invalid responses from both regression functions
   - Returns the estimation results in .pkl files.
1. `random_forest_model.py`
   - Fits a random forest model using data, an outcome variable, and a list of
     predictors.
   - Returns the model in a .pkl file.
   - Returns the feature importance of each of the predictors in a .csv file.

## Details of outputs

1. `make_tables.py`
   - Format tables from the estimation esults.
   - Only shows the relevant columns.
   - Renames the columns for the table output.
1. `plot_figures.py`
   - Creates a bar plot of the feature importance computed by the random forest model.
   - Plots the coefficients and confidence interval of the two measures of religiosity
     (`actively_religious` and `currently_religious`) across the OLS regressions for
     three different independent variables (`trust_most`, `trust_strangers`, and
     `trust_first_time`) .

## Libraries

This project utilizes the following libraries:

1. `statsmodel` - for estimating regressions
1. `scikit-learn` - for machine learning
1. `matplotlib` - for creating figures
1. `seaborn` - for stylized plots
1. `stargazer` - for formatting tables
1. `pandas`- for data handling and manipulation
1. `numpy` - for mathematical operations

# Credits

The template for this project is from
[econ-project-templates](https://github.com/OpenSourceEconomics/econ-project-templates).
cases.

# Contributors

@AbdullahMehta
