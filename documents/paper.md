# RELIGIOSITY AND TRUST

+++ {"part": "abstract"}

This paper studies the effect between religiosity and trust using wave 7 of the World
Values Survey as well as Pew Research. The main estimation employs an OLS model across
three dependent variables: trust towards most people, trust towards strangers, and trust
towards people personally known. A logit model is used for robustness check. To check
which features are most important in predicting general trust, a Random Forest algorithm
is also used. The template is borrowed from {cite}`GaudeckerEconProjectTemplates`.

+++

```{raw} latex
\clearpage
```

The aim of this research is to empirically examine the relationship between religiosity
and individual-level trust. It utilizes data from the
[World Values Survey website](https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp)
as well as the
[Pew Research Center website](https://www.pewresearch.org/religion/feature/religious-composition-by-country-2010-2020/).
Led by a team of international scholars, the WVS questionnaire is designed to gain
insight into prevalent beliefs, values, and attitudes, as well as their changes over
time and across societies. The base dataset consists of 97,220 individual-level
observations spread across 66 countries. The Pew Research dataset is used in addition to
the WVS to obtain metrics on country-level religion demographic for the year 2020. While
the regression utilizes individual-level responses from the WVS to estimate the effect
of religiosity on trust, the random forest algorithm also takes into account
country-level religiosity using the Pew dataset.

My main dependent variable of interest is levels of general trust. I construct this
measure using the following survey question: "Generally speaking, would you say that
most people can be trusted or that you need to be very careful in dealing with people?"
The responses to this answer are binary, as people can either choose "Yes" or "No". We
discard those responses that are ambivalent.

I also wish to analyse different manifestations of trust to deepen our understanding of
the relationship, and hence use answers to the following question as well: "I'd like to
ask you how much you trust people from various groups. Could you tell me for each
whether you trust people from this group completely, somewhat, not very much or not at
all?". The responses I focus on are to the groups "People you know personally" and
"People you meet for the first time". The answers to this question are ordinal, as
people could choose from the following: Do not trust at all, Do not trust very much,
Trust somewhat, and Trust completely.

I capture individual religiosity via 2 variables. `Actively Religious` is a binary
variable that equals 1 when an individual attends religious services at least once a
week, and 0 otherwise. `Currently Religious` is a binary variable that equals 1 when an
individual attends religious services at least once a year, and 0 otherwise. These 2
variables are mutually exclusive by construction. The control variables for the
regression are taken from the WVS dataset, and include `Age`, `Age Square`, `Health`,
`Education`, `Income`, `Gender`. `Age` and `Age Square` are continuous, while the rest
are categorical variables. The Pew Research dataset contains columns representing the
number of people in a country belonging to each of the following religious categories
for the year 2020: Hinduism, Islam, Christianity, Judaism, Buddhism, Other, and None.
Using this, I compute a categorical variable that denotes which religion is dominant in
a given country. While this variable is not used in the regression, I use this for the
random forest algorithm which checks feature importance.

{ref}`fig:actively_religious` compares the coefficients for the `Actively Religious`
variable when running the main OLS estimation on the 3 different dependent variables.
One can see that all the coefficients are negative, as well as their confidence interval
range. Since the dependent variables are designed such that the lower score is assigned
to greater trust, this suggests that being actively religious does indeed have a
positive impact on trust levels. Interestingly, the absolute values of the coefficients
for trusting strangers and trusting personally known people are substantially greater
than that of trusting most people. It is worth noting, however, that the variables are
distinct by design with `Trust Most` being binary, and `Trust Strangers` and
`Trust Personally` having 4 categories each. The figure also suggests that religiosity
is most impactful for one's trust towards strangers.

{ref}`fig:currently_religious` showcases the same comparison, but for the coefficients
for the `Currently Religious` variable. Similar results can be seen here, as all the
coefficients are negative, including their confidence intervals. Furthermore, the
absolute values of the coefficients for trusting strangers and people personally known
are greater than that of trusting most people, and it is greatest for the coefficient
attached to trusting strangers. Hence, for both measures of religiosity, these findings
suggest that religious participation drives greater trust.

```{raw} latex
\clearpage
```

```{figure} public/actively_religious_coef_ci.png
---
width: 85%
label: fig:actively_religious
---
Coefficients reflecting the effect of active religious participation- defined as attending religious services at least once a week- on the 3 different measures of trust.
```

```{figure} public/currently_religious_coef_ci.png
---
width: 85%
label: fig:currently_religious
---
Coefficients reflecting the effect of current religious participation- defined as attending religious services at least once a year- on the 3 different measures of trust.
```

```{raw} latex
\clearpage
```

{ref}`tab:ols` presents the full results of the OLS regression when using three
different dependent variables. Column 1 shows the effects on individual trust towards
most people, column 2 shows the effects on individual trust towards strangers, and
column 3 shows the effects on individual trust towards people personally known.

````{table} Estimation results of the OLS models.
---
label: tab:ols
align: center
---
```{include} tables/ols_results.html
```
````

```{raw} latex
\clearpage
```

{ref}`tab:logit` presents the full results of the Logistic regression when using
`Trust Most`. This serves as a robustness check, and corroborates the findings of the
OLS results.

````{table} Estimation results of the Logit models.
---
label: tab:logit
align: center
---
```{include} tables/logit_result.html
```
````

```{raw} latex
\clearpage
```

As an additional analysis, a random forest algorithm with 100 trees is used to determine
which features from amongst the predictors is most important in determining
`Trust Most`. For this, I also include the dominant country religion as a variable,
titled `majority_rel_numerical`, as well as the religious denomination variable in the
WVS, titled `religious_denomination_numerical`. The results are presented in
{ref}`fig:feature_importance`, and showcase that the country one resides in as well as
their age are most important in determining trust.

```{figure} public/feature_importance_trust_most.png
---
width: 85%
label: fig:feature_importance
---
Horizontal bars reflecting the importance of each feature in determining trust as per the random forest algorithm with 100 trees.
```

```{bibliography}
```
