#  Objectives

This study seeks to utilize data from the World Value Survey and Pew Research Center to investigate:
1. The effect of individual religiosity on trust
2. The heterogeniety in this effect between different types of trust:
    - trusting most people
    - trusting strangers
    - trusting people you personally kno.
3. Which predictors are most important in determining trust levels.


# How to Run the Project
## Downloading the data
This project utilizes data from the seventh wave of the World Value Survey. However, owing to the size limit for data files on Git, it truncates the dataset to only include those individuals who reside in Europe and the Americas. Data from the Pew Research Center is also used. The steps to retrieve the data are as follows:
1. For the WVS dataset, go to https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp
2. Under the heading of 'Statistical Data Files', download the file that reads "WVS Cross-National Wave 7 stata v6 0.zip"
3. Filter only those countries out that exist in Europe or the Americas. I did so using a STATA script, which can be found in ```src\religiosity_and_trust\truncate_wvs_outside_workflow.do```. Stata was preferred here for ease of maintaining value labels.
4. Place it in the ```src\religiosity_and_trustdata``` folder as a dta file, **not a zip file.**
5. Go to https://www.pewresearch.org/religion/feature/religious-composition-by-country-2010-2020/ and download the data from the link provided (alternatively: directly retrieve it from this download link: https://www.pewresearch.org/wp-content/uploads/sites/20/2025/06/Religious-Composition-2010-2020-dataset.zip)
6. Place the  file that reads 'Religious Composition 2010-2020 (rounded counts).csv' in the ```src\religiosity_and_trust\data``` folder as a .csv file, **not a zip file**



## Building the Project
First, clone this repository (). The ```src\religiosity_and_trust``` folder contains all the files necessary to produce the cleaned data files, estimation models, tables and graphs that result from this project. The python scripts that handle these tasks are all prefixed by ```task_```, and are executed by running the following code:

```python
$pytask
```

Furthermore, this project contains test scripts to check for the functionality of the functions used for cleaning, estimation, plotting, and making tables. These are found in the ```tests``` folder, and are identified by their ```test_``` prefix. To run these tests, execute:

```python
$pytest
```
## Project Structure
Within the ```src\religiosity_and_trust``` folder, there are 3 main folders that contain the relevant python scripts. The order of execution is as follows:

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

The output estimation results and models are found in the ```FINAL-PROJECT-ABDULLAHMEHTA\bld``` folder, are not present in the remote repository. The output graphs and tables can be found in the ```FINAL-PROJECT-ABDULLAHMEHTA\Documents``` folder. These are utilized to make the final pdf output of this project, titled ```paper.pdf```.


## Details of Cleaning Process
The cleaning process consists of 3 python scripts:
1. ```cleaning_wvs.py```:
    - Only retains the relevant variables from the WVS dataset.
    - Renames columns.
    - Creates a variable for the square of one'S age.
    - Handles those responses that are not valid for analysis.
    - Adds labels to categorical variables.
    - Creates binary variables for religiosity based on responses.
    - Creates numerical versions for all variables for machine learning.
    - Saves data in .pkl format.
2. ```Cleaning_pew.py```
    - Only retains the relevant variables from the Pew dataset.
    - Renames columns.
    - Cleans country names for better mapping onto the WVS data.
    - Converts string count data to integer values
    - Adds a column that denotes the majority religion in each country.
3. ```Merge.py```
    - Merges the WVS with the Pew dataset using the counries in the WVS as the main reference. All those countries in the Pew dataset that did not belong to the WVS were dropped.

## Details of analysis
The analysis consists of 2 python scripts:
1. ```regression_models.py```
    - Fits a logit model using only a subset of columns given by a list
    - Fits an OLS model using only a subset of columns given by a list
    - Drops missing or invalid responses from both regression functions
    - Returns the estimation results in .pkl files.
2. ```random_forest_model.py```
    - Fits a random forest model using data, an outcome variable, and a list of predictors.
    - Returns the model in a .pkl file.
    - Returns the feature importance of each of the predictors in a .csv file.

## Details of outputs
 1. ```make_tables.py```
    - Format tables from the estimation esults.
    - Only shows the relevant columns.
    - Renames the columns for the table output.
2. ```plot_figures.py```
    - Creates a bar plot of the feature importance computed by the random forest model.
    - Plots the coeffients and cofidence interval of the two measures of religiosity (```actively_religious``` and ```currently_religious```) across the OLS regressions for three different independent variables (```trust_most```, ```trust_strangers```, and ```trust_first_time```) .

## Libraries
This project utilizes the following libraries:
1. ```statsmodel``` - for estimating regressions
2. ```scikit-learn``` - for data visualization
3. ```matplotlib``` - for data visualization
4. ```seaborn``` - for generating figures
5. ```stargazer``` - for generating tables
6. ```pandas```- for data handling and manipulation
7. ```numpy``` - for mathematical operations



# Credits
The template for this project is from
[econ-project-templates](https://github.com/OpenSourceEconomics/econ-project-templates).
cases.

# Contributors
@AbdullahMehta

